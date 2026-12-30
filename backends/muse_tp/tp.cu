/* SPDX-License-Identifier: MPL-2.0 */ // tp.cu — tenseries, two-GPU tensor-parallel Muse Glimmer decode (mode A on both cards).
// usage: pe2 MODEL REFDIR       (CUDA devices 0 and 1; P2P required)
//
// Split per layer (GPU d of 2):
//   attn_q / attn_gate : rows of query heads 16d..16d+15      attn_k / attn_v : rows of KV head d
//   attention          : local (16 query heads share the local KV head)
//   attn_output        : columns (K) of the local heads -> partial sum over E
//   ffn_up / ffn_gate  : rows [d*F/2, (d+1)*F/2)            ffn_down : the matching K half -> partial sum over E
//   lm_head            : vocab rows half
// The two partial sums of attn_output and ffn_down are exchanged by the GEMV itself: every output row is written to
// the local buffer and mirrored into the other GPU's inbox over P2P as soon as it is produced, so the transfer
// overlaps the GEMV. Each GPU then waits for the other's GEMV (one cross-device event) and the fused post-norm kernel
// sums own + peer (a0 + a1 == a1 + a0 exactly, so both residual streams stay identical). Inboxes are double-buffered
// by layer parity: neither GPU can get two layers ahead, because each step waits for the other's previous GEMV.
#include "../../common/gguf.hpp"
#include "../../common/qmat.cuh"
#include "../../common/ops.cuh"
#include "../../common/prefill.cuh"
#include "../../common/tiermem.hpp"
#include "../../common/kvstage.hpp"
#include "ggml.h"
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using namespace eng;
static constexpr int NG = 2;
static constexpr int MAXS = 4;     // decode slots (sequences) per step
static constexpr int MAXR = 6;     // rows per step: further ones are guesses, several rows then belong to one slot
static_assert(MAXR <= QMAT_EXACT_COLS && MAXR >= MAXS, "a step may only have as many rows as give the same bits as one row alone");
static constexpr int TOPK = 128;   // candidates per slot and GPU returned for sampling

struct LayerS {
    QMat q, k, v, kv, gate, o, up, fgate, down;     // kv: k and v rows stacked when both have the same type (one launch)
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    __half *kc[MAXS], *vc[MAXS]; int nslots; bool swa;     // KV cache per decode slot
    __half **d_kc, **d_vc;                                  // per decode column: the slot's pointers (views into Shard::kvtab)
    __half *ck_k[MAXS], *ck_v[MAXS];                        // SWA layers: checkpoint copy of the slot's ring (prefix reuse)
};
struct Shard {
    int dev;
    std::vector<LayerS> L;
    void* emb; float* out_norm; QMat out;
    // work
    float *x, *a, *q, *k, *v, *g, *att, *u, *fg, *logits;
    float *o_in[2], *d_in[2];      // [parity] -> [2][E]: slot 0 own partial, slot 1 the peer's (written by the peer)
    ActIn in_e, in_q, in_ff;
    cudaStream_t st, side[3];
    cudaEvent_t fork[8], join[8][3];
    int* tp;                       // {token, pos} per slot
    unsigned* counter;             // for the fused attention kernel's last-block pattern
    float *pm, *pl, *pacc;         // split-attention partials
    float* tk_val; int* tk_idx;    // top-K candidates per slot (this GPU's vocab half)
    // prefill workspace (T <= PT tokens per batch)
    ActIn pin_e, pin_q, pin_ff;
    float *px, *pq, *pg, *pkv, *patt, *pu, *pfg, *po, *pd;   // po/pd: [2][T][E] own + peer partials
    int* ptp;
    PrefillScratch psc;
    cudaEvent_t pev[2];
    // card-to-card copies through RAM (only when the start check turned peer copies off): pinned stage of this card's sends, the stream that
    // receives the other card's sends, and events (sx: staged on this card, rxd: received by this card)
    float* stage = nullptr; size_t stage_bytes = 0; cudaStream_t rx = nullptr; cudaEvent_t sx = nullptr, rxd = nullptr;
    __half** kvtab;                // device [n_layer][2][MAXR]: K then V cache pointer of the slot that decode column c uses
    std::vector<__half*> kvtab_h;  // host copy (identity mapping at load)
};
static Shard* g_peer_of[2];         // the other card's shard, set at start (for xcopy in gemm_send)
#ifndef PT_
#define PT_ 1024
#endif
static constexpr int PT = PT_;    // prefill batch (tokens per GEMM)
// Card-to-card copies are checked at start (p2p_setup): with the IOMMU on, peer copies can report success and deliver wrong bytes on some
// computers. If the check fails, or peer access is missing: no peer access at all, and partial sums go through pinned RAM (xcopy).
static bool g_p2p = true;
// SWA ring size = window + PT: a prefill batch writes all its K/V before attending, so the ring must also keep the window
// of the batch's first token (window 2048 alone let the batch overwrite positions that its early queries still read)
static int swa_ring(int n_swa, int n_ctx) { return std::min(n_swa + PT, n_ctx); }
struct Hp { int n_layer, E, F, H, HK, hd, V, n_swa; float eps, base, lscale, cap; std::vector<double> pat;
            int f0[NG], fn[NG]; };   // FFN columns of device d: [f0[d], f0[d] + fn[d]) (uneven split for unequal GPUs)

static float* up_f32(const gguf::Tensor& t) {
    size_t n = 1; for (int i = 0; i < t.ndim; i++) n *= t.ne[i];
    float* p; CK(cudaMalloc(&p, n * 4)); CK(cudaMemcpy(p, t.data, n * 4, cudaMemcpyHostToDevice)); return p;
}
// rows [r0, r0+nr) of a quantized matrix
static QMat up_rows(const gguf::Tensor& t, int r0, int nr, int nth) {
    const size_t rb = ggml_row_size((ggml_type)t.type, t.ne[0]);
    return qmat_upload(t.type, t.data + (size_t)r0 * rb, (int)t.ne[0], nr, nth);
}
// columns [c0, c0+nc) of every row (c0, nc multiples of the block size)
static QMat up_cols(const gguf::Tensor& t, int c0, int nc, int nth) {
    const size_t rb = ggml_row_size((ggml_type)t.type, t.ne[0]), hb = ggml_row_size((ggml_type)t.type, nc),
                 ob = ggml_row_size((ggml_type)t.type, c0);
    const int N = (int)t.ne[1];
    std::vector<uint8_t> tmp((size_t)N * hb);
    for (int r = 0; r < N; r++) memcpy(&tmp[(size_t)r * hb], t.data + (size_t)r * rb + ob, hb);
    return qmat_upload(t.type, tmp.data(), nc, N, nth);
}

// give concurrently launched GEMVs a share of the GPU proportional to their bytes (opt-in via env SHARE: measured slower)
static void set_shares(std::vector<QMat*> v) {
    if (!getenv("SHARE")) return;      // measured worse: concurrent full-size grids interleave better (opt-in only)
    double tot = 0; for (auto* q : v) tot += q->bytes;
    for (auto* q : v) q->share = (float)std::max(0.05, q->bytes / tot);
}

// Paged KV pool (global layers): each slot owns a contiguous virtual range per global layer and K/V (CUDA VMM), and
// physical pages of g_ptok tokens from a pool shared by all slots are mapped into it on demand. Kernels and captured
// graphs keep plain contiguous addressing. SWA layers keep their small per-slot rings. g_pool_tok = 0: fixed allocation.
static int g_pool_tok = 0, g_ptok = 0, g_layers_ram = 0;   // g_ptok: tokens per page = g_gran / (bytes per token of one layer's K)
static size_t g_gran = 0;          // physical chunk bytes (VMM granularity)
static kvp::Pager g_pg; static kvp::Stage g_stage;
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "CU %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
static void* g_emb_host = nullptr;   // bf16 token embeddings in pinned, mapped host memory (env EMB_GPU=1 keeps them on the GPUs)
static void load_shard(const gguf::File& f, const Hp& h, Shard& s, int n_ctx, int nth) {
    CK(cudaSetDevice(s.dev));
    qmat_init_tables();
    const auto& te = f.tensor("token_embd.weight");
    if (getenv("EMB_GPU")) { CK(cudaMalloc(&s.emb, (size_t)h.V * h.E * 2)); CK(cudaMemcpy(s.emb, te.data, (size_t)h.V * h.E * 2, cudaMemcpyHostToDevice)); }
    else CK(cudaHostGetDevicePointer(&s.emb, g_emb_host, 0));   // the kernel reads one row per token over PCIe
    s.out_norm = up_f32(f.tensor("output_norm.weight"));
    const int d = s.dev, HQl = h.H * h.hd / NG, HKl = h.HK * h.hd / NG, Fl = h.fn[d];
    s.out = up_rows(f.tensor("output.weight"), d * (h.V / NG), h.V / NG, nth);
    for (int il = 0; il < h.n_layer; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        LayerS l; qmat_to_host() = il >= h.n_layer - g_layers_ram;   // PE_LAYERS_RAM: this layer's matrices stay in RAM
        l.q = up_rows(f.tensor(b + "attn_q.weight"), d * HQl, HQl, nth);
        l.gate = up_rows(f.tensor(b + "attn_gate.weight"), d * HQl, HQl, nth);
        {
            const auto& tk = f.tensor(b + "attn_k.weight"); const auto& tv = f.tensor(b + "attn_v.weight");
            if (tk.type == tv.type && !getenv("NO_KV_MERGE")) {
                const size_t rb = ggml_row_size((ggml_type)tk.type, tk.ne[0]);
                std::vector<uint8_t> tmp(2 * HKl * rb);
                memcpy(tmp.data(), tk.data + (size_t)d * HKl * rb, HKl * rb);
                memcpy(tmp.data() + HKl * rb, tv.data + (size_t)d * HKl * rb, HKl * rb);
                l.kv = qmat_upload(tk.type, tmp.data(), (int)tk.ne[0], 2 * HKl, nth);
            } else {
                l.k = up_rows(tk, d * HKl, HKl, nth); l.v = up_rows(tv, d * HKl, HKl, nth);
            }
        }
        l.o = up_cols(f.tensor(b + "attn_output.weight"), d * HQl, HQl, nth);
        l.up = up_rows(f.tensor(b + "ffn_up.weight"), h.f0[d], Fl, nth);
        l.fgate = up_rows(f.tensor(b + "ffn_gate.weight"), h.f0[d], Fl, nth);
        l.down = up_cols(f.tensor(b + "ffn_down.weight"), h.f0[d], Fl, nth);
        qmat_to_host() = false;
        l.attn_norm = up_f32(f.tensor(b + "attn_norm.weight")); l.post_attn_norm = up_f32(f.tensor(b + "post_attention_norm.weight"));
        l.ffn_norm = up_f32(f.tensor(b + "ffn_norm.weight")); l.post_ffn_norm = up_f32(f.tensor(b + "post_ffw_norm.weight"));
        l.q_norm = up_f32(f.tensor(b + "attn_q_norm.weight")); l.k_norm = up_f32(f.tensor(b + "attn_k_norm.weight"));
        l.swa = il < (int)h.pat.size() && h.pat[il] != 0;
        l.nslots = l.swa ? swa_ring(h.n_swa, n_ctx) : n_ctx;
        for (int c = 0; c < MAXS; c++) {
            if (g_pool_tok > 0 && !l.swa) {   // virtual range only; pages are mapped by kv_ensure()
                const size_t vb = ((size_t)n_ctx * HKl * 2 + g_gran - 1) / g_gran * g_gran;
                CUdeviceptr a, b; DK(cuMemAddressReserve(&a, vb, g_gran, 0, 0)); DK(cuMemAddressReserve(&b, vb, g_gran, 0, 0));
                l.kc[c] = (__half*)a; l.vc[c] = (__half*)b;
            } else { CK(cudaMalloc(&l.kc[c], (size_t)l.nslots * HKl * 2)); CK(cudaMalloc(&l.vc[c], (size_t)l.nslots * HKl * 2)); }
            l.ck_k[c] = l.ck_v[c] = nullptr;
            if (l.swa && !getenv("NO_CKPT")) { CK(cudaMalloc(&l.ck_k[c], (size_t)l.nslots * HKl * 2)); CK(cudaMalloc(&l.ck_v[c], (size_t)l.nslots * HKl * 2)); }
        }
        if (l.kv.w) set_shares({&l.q, &l.gate, &l.kv}); else set_shares({&l.q, &l.gate, &l.k, &l.v});
        set_shares({&l.up, &l.fgate});
        s.L.push_back(l);
    }
    CK(cudaMalloc(&s.kvtab, (size_t)h.n_layer * 2 * MAXR * sizeof(void*)));
    s.kvtab_h.resize((size_t)h.n_layer * 2 * MAXR);
    for (int il = 0; il < h.n_layer; il++) {
        LayerS& l = s.L[il];
        for (int c = 0; c < MAXR; c++) { s.kvtab_h[(il * 2) * MAXR + c] = l.kc[c % MAXS]; s.kvtab_h[(il * 2 + 1) * MAXR + c] = l.vc[c % MAXS]; }
        l.d_kc = s.kvtab + (il * 2) * MAXR; l.d_vc = s.kvtab + (il * 2 + 1) * MAXR;
    }
    CK(cudaMemcpy(s.kvtab, s.kvtab_h.data(), s.kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice));
    for (float** p : {&s.x, &s.a}) CK(cudaMalloc(p, MAXR * h.E * 4));
    for (float** p : {&s.q, &s.g, &s.att}) CK(cudaMalloc(p, MAXR * HQl * 4));
    CK(cudaMalloc(&s.k, MAXR * 2 * HKl * 4)); s.v = s.k + HKl;    // per slot: k then v (merged kv GEMV writes both)
    for (float** p : {&s.u, &s.fg}) CK(cudaMalloc(p, MAXR * Fl * 4));
    for (int pr = 0; pr < 2; pr++) { CK(cudaMalloc(&s.o_in[pr], 2 * MAXR * h.E * 4)); CK(cudaMalloc(&s.d_in[pr], 2 * MAXR * h.E * 4)); }
    CK(cudaMalloc(&s.logits, (size_t)MAXR * (h.V / NG) * 4));
    s.in_e = actin_alloc(h.E, MAXR); s.in_q = actin_alloc(HQl, MAXR); s.in_ff = actin_alloc(Fl, MAXR);
    CK(cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking));
    if (!g_p2p) { s.stage_bytes = (size_t)std::max(PT, MAXR) * h.E * 4; CK(cudaHostAlloc((void**)&s.stage, s.stage_bytes, cudaHostAllocPortable)); CK(cudaStreamCreateWithFlags(&s.rx, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&s.sx, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&s.rxd, cudaEventDisableTiming)); }
    for (auto& x : s.side) CK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    for (int i = 0; i < 8; i++) { CK(cudaEventCreateWithFlags(&s.fork[i], cudaEventDisableTiming));
        for (int j = 0; j < 3; j++) CK(cudaEventCreateWithFlags(&s.join[i][j], cudaEventDisableTiming)); }
    CK(cudaMalloc(&s.tp, 8 * MAXR));
    CK(cudaMalloc(&s.counter, 4 * MAXR)); CK(cudaMemset(s.counter, 0, 4 * MAXR));
    CK(cudaMalloc(&s.pm, (size_t)MAXR * 16 * 256 * 4)); CK(cudaMalloc(&s.pl, (size_t)MAXR * 16 * 256 * 4));
    CK(cudaMalloc(&s.pacc, (size_t)MAXR * 16 * 256 * 128 * 4));
    CK(cudaMalloc(&s.tk_val, (size_t)MAXR * TOPK * 4)); CK(cudaMalloc(&s.tk_idx, (size_t)MAXR * TOPK * 4));
    if (!getenv("NO_PREFILL")) {
        s.pin_e = actin_alloc(h.E, PT); s.pin_q = actin_alloc(HQl, PT); s.pin_ff = actin_alloc(Fl, PT);
        for (float** p : {&s.px}) CK(cudaMalloc(p, (size_t)PT * h.E * 4));
        for (float** p : {&s.pq, &s.pg, &s.patt}) CK(cudaMalloc(p, (size_t)PT * HQl * 4));
        CK(cudaMalloc(&s.pkv, (size_t)PT * 2 * HKl * 4));
        for (float** p : {&s.pu, &s.pfg}) CK(cudaMalloc(p, (size_t)PT * Fl * 4));
        for (float** p : {&s.po, &s.pd}) CK(cudaMalloc(p, (size_t)2 * PT * h.E * 4));
        CK(cudaMalloc(&s.ptp, (size_t)PT * 8));
        const size_t maxNK = std::max((size_t)Fl * h.E, (size_t)HQl * h.E);
        const size_t maxP = std::max((size_t)(h.E / 256) * PT * Fl, (size_t)((Fl + 255) / 256) * PT * h.E);
        const size_t kc = std::max(128, getenv("PF_KC") ? atoi(getenv("PF_KC")) : 512), pair = 2 * ((h.E + kc - 1) / kc) * PT * Fl, down = (Fl + kc - 1) / kc * PT * h.E;   // up + gate partials together; same size as before at 512
        s.psc = prefill_scratch_alloc(maxNK, std::max({maxP, (size_t)(h.E / 256) * PT * HQl, pair, down}));
        for (auto& e : s.pev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
}

static int g_fslot[NG];
static int g_pfb = 0;
static int g_split_swa = 1, g_split_glob = 1;    // decode attention position splits (1 = fused single-pass kernel)    // bytes of the next matrix to prefetch into L2 during tails / small kernels (env PF_BYTES)
static void par_gemv(Shard& s, const std::vector<std::tuple<const QMat*, ActIn*, float*>>& v, const QMat* pf = nullptr) {
    const int fi = g_fslot[s.dev]++ % 8;
    CK(cudaEventRecord(s.fork[fi], s.st));
    for (size_t i = 1; i < v.size(); i++) {
        CK(cudaStreamWaitEvent(s.side[i - 1], s.fork[fi], 0));
        qmat_gemv(*std::get<0>(v[i]), *std::get<1>(v[i]), std::get<2>(v[i]), s.side[i - 1]);
        CK(cudaEventRecord(s.join[fi][i - 1], s.side[i - 1]));
    }
    qmat_gemv(*std::get<0>(v[0]), *std::get<1>(v[0]), std::get<2>(v[0]), s.st, nullptr, pf, g_pfb);
    for (size_t i = 1; i < v.size(); i++) CK(cudaStreamWaitEvent(s.st, s.join[fi][i - 1], 0));
}

// optional per-stage profile: events on each device's main stream, summed per label (non-graph run)
static bool g_prof = false;
static std::vector<std::pair<std::string, cudaEvent_t>> g_ev[NG];
static void P(int d, const char* label, cudaStream_t st) {
    if (!g_prof) return;
    cudaEvent_t e; CK(cudaEventCreate(&e)); CK(cudaEventRecord(e, st)); g_ev[d].push_back({label, e});
}
// how partial sums reach the other GPU: 0 = bulk peer copy after the GEMV (default), 1 = GEMV mirrors each row
static int g_xfer = 0;
// copy from this card (s) into the other card's (p) buffer, ordered on stream st of s. Peer copies on: one P2P DMA copy (UVA + peer access).
// Off: D2H into s.stage on st, H2D on the receiver's own stream p.rx, and st waits until it has arrived (so the stage is free again and
// every event recorded on st afterwards also covers the arrival). No copy here ever addresses the other card's memory from this card.
static void xcopy(Shard& s, Shard& p, float* dst_on_peer, const float* src, size_t bytes, cudaStream_t st) {
    if (g_p2p) { CK(cudaMemcpyAsync(dst_on_peer, src, bytes, cudaMemcpyDeviceToDevice, st)); return; }
    if (bytes > s.stage_bytes) { fprintf(stderr, "xcopy: %zu bytes, stage holds %zu\n", bytes, s.stage_bytes); exit(1); }
    CK(cudaMemcpyAsync(s.stage, src, bytes, cudaMemcpyDeviceToHost, st)); CK(cudaEventRecord(s.sx, st));
    CK(cudaSetDevice(p.dev)); CK(cudaStreamWaitEvent(p.rx, s.sx, 0)); CK(cudaMemcpyAsync(dst_on_peer, s.stage, bytes, cudaMemcpyHostToDevice, p.rx)); CK(cudaEventRecord(p.rxd, p.rx));
    CK(cudaSetDevice(s.dev)); CK(cudaStreamWaitEvent(st, p.rxd, 0));
}
static void send_partial(Shard& s, Shard& p, float* src, float* dst_on_peer, int n) {
    if (g_xfer == 0) xcopy(s, p, dst_on_peer, src, (size_t)n * 4, s.st);
}
// Start check: enable peer access both ways, copy a random pattern both ways in several sizes, compare on the CPU, and time 16 MB.
// PE_P2P=0 forces the RAM way; PE_P2P_TEST_CORRUPT=1 flips one received byte (test of the fallback). Returns with g_p2p set.
static void p2p_setup() {
    const auto t_start = std::chrono::steady_clock::now(); auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count(); };
    std::string why; auto ok = [&](cudaError_t e, const char* what) { if (e != cudaSuccess && why.empty()) why = std::string(what) + ": " + cudaGetErrorString(e); cudaGetLastError(); return why.empty(); };
    int a01 = 0, a10 = 0; ok(cudaDeviceCanAccessPeer(&a01, 0, 1), "cudaDeviceCanAccessPeer"); ok(cudaDeviceCanAccessPeer(&a10, 1, 0), "cudaDeviceCanAccessPeer");
    const char* force = getenv("PE_P2P"); float gbs[2] = {0, 0}; int bad = 0, checks = 0;
    if (force && !strcmp(force, "0")) why = "PE_P2P=0";
    else if (why.empty() && (!a01 || !a10)) why = "the cards report no peer access";
    for (int d = 0; d < NG && why.empty(); d++) { CK(cudaSetDevice(d)); const cudaError_t e = cudaDeviceEnablePeerAccess(1 - d, 0); if (e != cudaErrorPeerAccessAlreadyEnabled) ok(e, "cudaDeviceEnablePeerAccess"); cudaGetLastError(); }
    if (why.empty()) {
        const size_t sizes[] = {4, 4096, 65536 + 12, 1 << 20, (16 << 20) + 4, 16 << 20}, big = (16 << 20) + 4;
        void* dbuf[NG] = {}; cudaStream_t cs[NG] = {}; uint8_t *hs = nullptr, *hd = nullptr;
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); ok(cudaMalloc(&dbuf[d], big), "cudaMalloc"); ok(cudaStreamCreateWithFlags(&cs[d], cudaStreamNonBlocking), "cudaStreamCreate"); }
        ok(cudaHostAlloc((void**)&hs, big, cudaHostAllocPortable), "cudaHostAlloc"); ok(cudaHostAlloc((void**)&hd, big, cudaHostAllocPortable), "cudaHostAlloc");
        std::mt19937_64 rng(std::random_device{}()); const bool corrupt = getenv("PE_P2P_TEST_CORRUPT") && atoi(getenv("PE_P2P_TEST_CORRUPT"));
        for (int src = 0; src < NG && why.empty(); src++) for (const size_t n : sizes) { const int dst = 1 - src;
            for (size_t i = 0; i < big; i += 8) { const uint64_t r = rng(); memcpy(hs + i, &r, std::min<size_t>(8, big - i)); }
            memset(hd, 0, n); CK(cudaSetDevice(dst)); ok(cudaMemset(dbuf[dst], 0, big), "cudaMemset"); ok(cudaDeviceSynchronize(), "sync");
            CK(cudaSetDevice(src)); ok(cudaMemcpy(dbuf[src], hs, n, cudaMemcpyHostToDevice), "H2D");
            ok(cudaMemcpyAsync(dbuf[dst], dbuf[src], n, cudaMemcpyDeviceToDevice, cs[src]), "peer copy"); ok(cudaStreamSynchronize(cs[src]), "peer copy");
            CK(cudaSetDevice(dst)); ok(cudaMemcpy(hd, dbuf[dst], n, cudaMemcpyDeviceToHost), "D2H");
            if (corrupt && src == 0 && n == (16u << 20)) hd[n / 2 + 1] ^= 0x10;
            checks++; if (!why.empty()) break; if (memcmp(hs, hd, n)) bad++; }
        if (why.empty() && bad) why = "card-to-card copy delivered wrong bytes in " + std::to_string(bad) + " of " + std::to_string(checks) + " checks";
        for (int src = 0; src < NG && why.empty(); src++) {   // link speed, 16 MB, 5 copies
            cudaEvent_t e0, e1; CK(cudaSetDevice(src)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventRecord(e0, cs[src]));
            for (int r = 0; r < 5; r++) ok(cudaMemcpyAsync(dbuf[1 - src], dbuf[src], 16 << 20, cudaMemcpyDeviceToDevice, cs[src]), "peer copy");
            CK(cudaEventRecord(e1, cs[src])); CK(cudaEventSynchronize(e1)); float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1)); gbs[src] = 5.f * (16 << 20) / (ms * 1e6f); cudaEventDestroy(e0); cudaEventDestroy(e1); }
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); if (dbuf[d]) cudaFree(dbuf[d]); if (cs[d]) cudaStreamDestroy(cs[d]); } if (hs) cudaFreeHost(hs); if (hd) cudaFreeHost(hd); cudaGetLastError();
    }
    g_p2p = why.empty();
    if (g_p2p) fprintf(stderr, "card-to-card copies: checked (%d sizes both ways, all bytes right), %.1f GB/s 0->1, %.1f GB/s 1->0, check took %.0f ms\n", checks / 2, gbs[0], gbs[1], ms());
    else { for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); cudaDeviceDisablePeerAccess(1 - d); cudaGetLastError(); }
        fprintf(stderr, "WARNING card-to-card copies OFF (%s): partial sums go through RAM instead, slower but correct.%s\n", why.c_str(),
                force && !strcmp(force, "0") ? "" : " If the IOMMU is on, booting with iommu=pt (next to intel_iommu=on or amd_iommu=on) usually makes peer copies work again."); g_xfer = 0; }
    CK(cudaSetDevice(0));
}
static bool skip(const char* w) { static const char* e = getenv("SKIP"); return e && strstr(e, w); }

// cross-device events, one per (layer, exchange, device)
static std::vector<cudaEvent_t> g_xev;
static cudaEvent_t xev(int il, int which, int d) { return g_xev[(il * 2 + which) * NG + d]; }

// column view of an ActIn (one decode slot), for kernels that handle one slot at a time
static ActIn col(const ActIn& in, int c) {
    ActIn v = in; const size_t o = (size_t)c * in.K;
    v.xh0 = in.xh0 + o; v.xh14 = in.xh14 + o; v.xs0 = in.xs0 + c; v.xs14 = in.xs14 + c; v.asum = in.asum + o / 8; v.nc = 1;
    return v;
}

// debug: report the first stage where column c of a device buffer is not finite (env NANDBG, non-graph only)
static bool g_nandbg = false; static bool g_nanfound = false;
static void chk(const char* what, int il, const float* p, size_t n, int c, size_t stride) {
    if (!g_nandbg || g_nanfound) return;
    CK(cudaDeviceSynchronize());
    std::vector<float> h(n); CK(cudaMemcpy(h.data(), p + (size_t)c * stride, n * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) if (!std::isfinite(h[i])) { printf("NAN: first at %s layer %d col %d idx %zu\n", what, il, c, i); g_nanfound = true; return; }
}
static void chkh(const char* what, int il, const __half* p, size_t n, int c, size_t stride) {
    if (!g_nandbg || g_nanfound) return;
    CK(cudaDeviceSynchronize());
    std::vector<__half> h(n); CK(cudaMemcpy(h.data(), p + (size_t)c * stride, n * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) if (!std::isfinite(__half2float(h[i]))) { printf("NAN: first at %s layer %d col %d idx %zu\n", what, il, c, i); g_nanfound = true; return; }
}

// one decode step for nc slots (sequences); slot c reads {token, pos} = tp[2c], tp[2c+1]
static void decode(const Hp& h, Shard* S, int nc) {
    const int E = h.E, HQl = h.H * h.hd / NG, HKl = h.HK * h.hd / NG;
    for (int d = 0; d < NG; d++) {
        Shard& s = S[d]; CK(cudaSetDevice(d));
        P(d, "start", s.st); g_stage.begin(d, s.st);
        embed_norm(s.emb, s.tp, E, h.eps, s.x, s.st, nc);
        act_fused(ACT_NORM, E, s.x, 1, nullptr, 0, s.L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, s.in_e, s.st, &s.L[0].q, g_pfb, nc);
        for (int c = 0; c < nc; c++) { chk("embed x", -1, s.x, E, c, E); chkh("embed xh0", -1, s.in_e.xh0, E, c, E); chkh("embed xh14", -1, s.in_e.xh14, E, c, E); chk("embed asum", -1, s.in_e.asum, E / 8, c, E / 8); }
    }
    for (int il = 0; il < h.n_layer; il++) {
        const int par = il & 1;
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; Shard& p = S[1 - d]; LayerS& l = s.L[il]; CK(cudaSetDevice(d));
            P(d, "act (incl. x-wait)", s.st);
            if (!skip("gemv")) {
                if (l.kv.w) par_gemv(s, {{&l.q, &s.in_e, s.q}, {&l.gate, &s.in_e, s.g}, {&l.kv, &s.in_e, s.k}}, &l.o);
                else par_gemv(s, {{&l.q, &s.in_e, s.q}, {&l.gate, &s.in_e, s.g}, {&l.k, &s.in_e, s.k}, {&l.v, &s.in_e, s.v}}, &l.o);
            }
            P(d, "gemv q,gate,k,v", s.st);
            for (int c = 0; c < nc; c++) { chk("q", il, s.q, HQl, c, HQl); chk("g", il, s.g, HQl, c, HQl); chk("kv", il, s.k, 2 * HKl, c, 2 * HKl); }
            const int kvstride = l.kv.w ? 2 * HKl : HKl;     // merged kv output: per slot k then v
            const int nsplit = l.swa ? g_split_swa : g_split_glob;
            g_stage.before(d, il, s.st);
            if (skip("attn")) {}
            else if (nsplit > 1 && l.kv.w)
                attention_split(s.q, s.k, l.q_norm, l.k_norm, HQl / h.hd, 1, h.eps, s.tp, h.base, l.swa, l.d_kc, l.d_vc, l.nslots,
                                l.swa ? h.n_swa : 0, 1.f / sqrtf((float)h.hd), s.att, s.g, s.in_q, nc, nsplit, s.pm, s.pl, s.pacc, s.counter, s.st, g_stage.table<__half>(d, il, 0), g_stage.table<__half>(d, il, 1));
            else
            attention_fused(s.q, s.k, l.kv.w ? s.k + HKl : s.v, l.q_norm, l.k_norm, HQl / h.hd, 1, h.eps, s.tp, h.base, l.swa,
                            l.kc[0], l.vc[0], l.nslots, l.swa ? h.n_swa : 0, 1.f / sqrtf((float)h.hd), s.att, s.g, s.in_q, s.counter, s.st,
                            nc, kvstride, l.d_kc, l.d_vc);
            g_stage.after(d, il, s.st);
            P(d, "attention", s.st);
            for (int c = 0; c < nc; c++) { chk("att", il, s.att, HQl, c, HQl); chkh("in_q xh0", il, s.in_q.xh0, HQl, c, HQl); }
            if (!skip("gemv")) qmat_gemv(l.o, s.in_q, s.o_in[par], s.st, nullptr, nc == 1 ? &l.up : nullptr, g_pfb);
            send_partial(s, p, s.o_in[par], p.o_in[par] + (size_t)nc * E, nc * E);
            P(d, "gemv o", s.st);
            for (int c = 0; c < nc; c++) chk("o", il, s.o_in[par], E, c, E);
            CK(cudaEventRecord(xev(il, 0, d), s.st));
        }
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; Shard& p = S[1 - d]; LayerS& l = s.L[il]; CK(cudaSetDevice(d));
            if (!skip("xsync")) CK(cudaStreamWaitEvent(s.st, xev(il, 0, 1 - d), 0));
            P(d, "x-wait", s.st);
            act_fused(ACT_POSTNORM, E, s.o_in[par], 2, s.x, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, s.x, nullptr, s.in_e, s.st, &l.up, g_pfb, nc);
            P(d, "act", s.st);
            if (!skip("gemv")) par_gemv(s, {{&l.up, &s.in_e, s.u}, {&l.fgate, &s.in_e, s.fg}}, nc == 1 ? &l.down : nullptr);
            P(d, "gemv up,gate", s.st);
            for (int c = 0; c < nc; c++) { chk("x after attn", il, s.x, E, c, E); chk("u", il, s.u, h.fn[d], c, h.fn[d]); chk("fg", il, s.fg, h.fn[d], c, h.fn[d]); }
            act_fused(ACT_SWIGLU, h.fn[d], s.fg, 1, s.u, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, s.in_ff, s.st, &l.down, g_pfb, nc);
            const QMat* nq = il + 1 < h.n_layer ? &s.L[il + 1].q : &s.out;
            P(d, "act", s.st);
            if (!skip("gemv")) qmat_gemv(l.down, s.in_ff, s.d_in[par], s.st, nullptr, nc == 1 ? nq : nullptr, g_pfb);
            send_partial(s, p, s.d_in[par], p.d_in[par] + (size_t)nc * E, nc * E);
            P(d, "gemv down", s.st);
            for (int c = 0; c < nc; c++) { chkh("in_ff xh14", il, s.in_ff.xh14, h.fn[d], c, h.fn[d]); chk("down", il, s.d_in[par], E, c, E); }
            CK(cudaEventRecord(xev(il, 1, d), s.st));
        }
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; LayerS& l = s.L[il]; CK(cudaSetDevice(d));
            if (!skip("xsync")) CK(cudaStreamWaitEvent(s.st, xev(il, 1, 1 - d), 0));
            const float* wn = il + 1 < h.n_layer ? s.L[il + 1].attn_norm : s.out_norm;
            const QMat* nq = il + 1 < h.n_layer ? &s.L[il + 1].q : &s.out;
            act_fused(ACT_POSTNORM, E, s.d_in[par], 2, s.x, 1, wn, h.eps, l.post_ffn_norm, 1e-8f, s.x, nullptr, s.in_e, s.st, nq, g_pfb, nc);
        }
    }
    for (int d = 0; d < NG; d++) {
        Shard& s = S[d]; CK(cudaSetDevice(d));
        P(d, "act (incl. x-wait)", s.st);
        qmat_gemv(s.out, s.in_e, s.logits, s.st);
        P(d, "gemv lm_head", s.st);
        logits_final(s.logits, nc * (h.V / NG), h.lscale, h.cap, s.st);
        topk(s.logits, h.V / NG, nc, TOPK, d * (h.V / NG), s.tk_val, s.tk_idx, s.st);
    }
}

// prompt processing for slot `slot`: tokens toks[0..T) at positions p0.. (T <= PT); leaves the last token's logits in
// the slot's logits and the KV cache filled, so decode continues at p0 + T
// debug (env PFNAN): first prefill GEMM output with a non-finite value
static void pfnan(const char* what, int il, int d, const float* p, size_t n, int p0) {
    static bool on = getenv("PFNAN") != nullptr; static bool found = false;
    if (!on || found) return;
    CK(cudaDeviceSynchronize());
    std::vector<float> h(n); CK(cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; i++) if (!std::isfinite(h[i])) { printf("PFNAN: %s layer %d GPU %d p0 %d first bad idx %zu of %zu\n", what, il, d, p0, i, n); found = true; return; }
}
// tokens [t0, ...) of an ActIn (prefill GEMMs over a token range)
static ActIn cols_from(const ActIn& in, int t0) {
    ActIn v = in; const size_t o = (size_t)t0 * in.K;
    v.xh0 = in.xh0 + o; v.xh14 = in.xh14 + o; v.xs0 = in.xs0 + t0; v.xs14 = in.xs14 + t0; v.asum = in.asum + o / 8;
    return v;
}
// y = W x over T tokens, then y goes to the peer's inbox: in token chunks, so the P2P copy of chunk i (side stream)
// overlaps the GEMM of chunk i+1; the main stream waits for all copies at the end (env PF_XCH: chunks, default 4)
static void gemm_send(Shard& s, const QMat& m, const ActIn& in, int T, float* y, float* peer_y, int N) {
    static const int xch = getenv("PF_XCH") ? atoi(getenv("PF_XCH")) : 4;
    int nch = std::min(xch, T / 256);      // chunks of >= 256 tokens (smaller GEMMs lose more than the overlap gains)
    if (nch < 1) nch = 1;
    // chunk boundaries: equal chunks, except a smaller last one (env PF_XLAST tokens, default 128 when T >= 512) whose
    // copy is the only one not hidden behind a GEMM
    static const int xlast = getenv("PF_XLAST") ? atoi(getenv("PF_XLAST")) : 0;   // measured: 128 -> 420 vs 451 tok/s (small chunk GEMM costs more than the hidden copy)
    std::vector<int> cut;
    if (nch > 1 && xlast > 0 && T >= 512 && T - xlast >= 256) {
        const int body = T - xlast, nb = std::max(1, nch - 1), st = ((body + nb - 1) / nb + 15) / 16 * 16;
        for (int t = 0; t < body; t += st) cut.push_back(t);
        cut.push_back(body);
    } else {
        const int st = ((T + nch - 1) / nch + 15) / 16 * 16;
        for (int t = 0; t < T; t += st) cut.push_back(t);
    }
    cut.push_back(T);
    int fi = 0;
    for (size_t ci = 0; ci + 1 < cut.size(); ci++, fi++) {
        const int t0 = cut[ci], tc = cut[ci + 1] - t0;
        gemm_prefill(m, cols_from(in, t0), tc, y + (size_t)t0 * N, s.psc, s.st, t0 > 0);
        CK(cudaEventRecord(s.fork[fi % 8], s.st));
        CK(cudaStreamWaitEvent(s.side[0], s.fork[fi % 8], 0));
        xcopy(s, *g_peer_of[s.dev], peer_y + (size_t)t0 * N, y + (size_t)t0 * N, (size_t)tc * N * 4, s.side[0]);
    }
    CK(cudaEventRecord(s.join[0][0], s.side[0]));
    CK(cudaStreamWaitEvent(s.st, s.join[0][0], 0));
}

// embd (optional, host, T x E floats) replaces the token embeddings (e.g. image embeddings from the vision encoder)
static void prefill(const Hp& h, Shard* S, const int* toks, int T, int p0, int slot, const float* embd = nullptr) {
    const int E = h.E, HQl = h.H * h.hd / NG, HKl = h.HK * h.hd / NG;
    std::vector<int> tp(2 * T); for (int t = 0; t < T; t++) { tp[2 * t] = toks ? toks[t] : 0; tp[2 * t + 1] = p0 + t; }
    for (int d = 0; d < NG; d++) {
        Shard& s = S[d]; CK(cudaSetDevice(d));
        CK(cudaMemcpyAsync(s.ptp, tp.data(), 8 * T, cudaMemcpyHostToDevice, s.st));
        if (embd) { CK(cudaMemcpyAsync(s.px, embd, (size_t)T * E * 4, cudaMemcpyHostToDevice, s.st)); norm_rows(s.px, E, h.eps, T, s.st); }
        else embed_norm(s.emb, s.ptp, E, h.eps, s.px, s.st, T);
        P(d, "start", s.st);
        act_fused(ACT_NORM, E, s.px, 1, nullptr, 0, s.L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, s.pin_e, s.st, nullptr, 0, T);
    }
    int Tl = T, off = 0;      // rows computed after the attention: all, but only the last token in the last layer (env PF_FULL_LAST=1: all)
    static const bool full_last = getenv("PF_FULL_LAST") != nullptr;
    for (int il = 0; il < h.n_layer; il++) {
        if (il == h.n_layer - 1 && !full_last) { Tl = 1; off = T - 1; }
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; Shard& p = S[1 - d]; LayerS& l = s.L[il]; CK(cudaSetDevice(d));
            if (!l.kv.w) { fprintf(stderr, "prefill needs merged k/v\n"); exit(1); }
            gemm_prefill(l.q, s.pin_e, T, s.pq, s.psc, s.st);
            gemm_prefill(l.gate, s.pin_e, T, s.pg, s.psc, s.st);
            gemm_prefill(l.kv, s.pin_e, T, s.pkv, s.psc, s.st);
            pfnan("q", il, d, s.pq, (size_t)T * HQl, p0); pfnan("gate", il, d, s.pg, (size_t)T * HQl, p0); pfnan("kv", il, d, s.pkv, (size_t)T * 2 * HKl, p0);
            P(d, "gemm q,gate,kv", s.st);
            qk_prefill(s.pq, s.pkv, HQl / h.hd, 1, T, l.q_norm, l.k_norm, h.eps, p0, h.base, l.swa, l.kc[slot], l.vc[slot], l.nslots, s.st);
            {
                // attention: tiled fp32 kernel for short spans, fp16 GEMMs once the span is long (env PF_ATTN_GEMM = min span)
                static const int gemm_from = getenv("PF_ATTN_GEMM") ? atoi(getenv("PF_ATTN_GEMM")) : 1;   // GEMM attention measured faster at every span (T >= 16)
                const int span = l.swa ? std::min(p0 + T, h.n_swa + T) : p0 + T;
                if (getenv("ATTN1")) attn_prefill(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, 1, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), s.patt, s.st);
                else if (span >= gemm_from && gemm_from > 0 && T >= 16) {
                    if (l.swa || getenv("PF_ATTN_OLD")) attn_prefill_gemm(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), s.patt, s.psc, s.st);
                    else attn_prefill_tiled(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, T, p0, 0, l.nslots, 1.f / sqrtf((float)h.hd), s.patt, s.psc, s.st, 1, g_pool_tok > 0 ? g_pg.ram_flags(slot) : nullptr, g_ptok); }
                else attn_prefill2(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, 1, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), s.patt, s.st);
            }
            if (getenv("ATTNCHK") && p0 >= atoi(getenv("ATTNCHK")) && (il == 0 || il == 3) && d == 1) {   // compare the two attention kernels on identical inputs
                if (getenv("ATTNCHK_GEMM")) attn_prefill_gemm(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), s.pg, s.psc, s.st);
                else attn_prefill2(s.pq, l.kc[slot], l.vc[slot], HQl / h.hd, 1, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), s.pg + 0, s.st);
                CK(cudaStreamSynchronize(s.st));
                std::vector<float> a((size_t)T * HQl), b((size_t)T * HQl);
                CK(cudaMemcpy(a.data(), s.patt, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), s.pg, b.size() * 4, cudaMemcpyDeviceToHost));
                double e2 = 0, r2 = 0, em = 0; size_t wi = 0;
                for (size_t i = 0; i < a.size(); i++) { const double dd = a[i] - b[i]; e2 += dd * dd; r2 += (double)b[i] * b[i]; if (fabs(dd) > em) { em = fabs(dd); wi = i; } }
                printf("ATTNCHK layer %d p0 %d: rel %.2e max|d| %.3g at token %zu head %zu\n", il, p0, sqrt(e2 / r2), em, wi / HQl, (wi % HQl) / 128);
                if (il == 3) exit(0);
            }
            P(d, "qk+attention", s.st);
            act_fused(ACT_GATE, HQl, s.patt + (size_t)off * HQl, 1, s.pg + (size_t)off * HQl, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, s.pin_q, s.st, nullptr, 0, Tl);
            P(d, "act gate", s.st);
            gemm_send(s, l.o, s.pin_q, Tl, s.po, p.po + (size_t)Tl * E, E);
            P(d, "gemm o + send", s.st);
            CK(cudaEventRecord(s.pev[0], s.st));
        }
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; Shard& p = S[1 - d]; LayerS& l = s.L[il]; CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(s.st, p.pev[0], 0));
            P(d, "wait peer o", s.st);
            act_fused(ACT_POSTNORM, E, s.po, 2, s.px + (size_t)off * E, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, s.px + (size_t)off * E, nullptr, s.pin_e, s.st, nullptr, 0, Tl);
            P(d, "act postnorm", s.st);
            PrefillPartials pp_up, pp_fg;     // up / gate partials summed inside the SwiGLU kernel (no fp32 round trip)
            const bool fused = gemm_prefill_pair(l.up, l.fgate, s.pin_e, Tl, s.pu, s.pfg, s.psc, s.st, pp_up, pp_fg);
            P(d, "gemm up,gate", s.st);
            pfnan("up", il, d, s.pu, (size_t)T * h.fn[d], p0); pfnan("fgate", il, d, s.pfg, (size_t)T * h.fn[d], p0); pfnan("x", il, d, s.px, (size_t)T * E, p0);
            if (fused) act_swiglu_partials(h.fn[d], pp_fg.P, pp_fg.nb, pp_fg.xs, pp_up.P, pp_up.nb, pp_up.xs, s.pin_ff, s.st, Tl);
            else act_fused(ACT_SWIGLU, h.fn[d], s.pfg, 1, s.pu, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, s.pin_ff, s.st, nullptr, 0, Tl);
            P(d, "act swiglu", s.st);
            gemm_send(s, l.down, s.pin_ff, Tl, s.pd, p.pd + (size_t)Tl * E, E);
            P(d, "gemm down + send", s.st);
            if (getenv("PFNAN") && il == atoi(getenv("PFNAN")) && d == 1 && p0 == 248) {   // inspect the down-projection input
                CK(cudaDeviceSynchronize());
                const int F = h.fn[d], t = 1;
                std::vector<float> fg(F), u(F); std::vector<__half> x0(F), x14(F); float xs0, xs14; std::vector<float> as(F / 8), yd(E);
                CK(cudaMemcpy(fg.data(), s.pfg + (size_t)t * F, F * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(u.data(), s.pu + (size_t)t * F, F * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(x0.data(), s.pin_ff.xh0 + (size_t)t * F, F * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(x14.data(), s.pin_ff.xh14 + (size_t)t * F, F * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&xs0, s.pin_ff.xs0 + t, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&xs14, s.pin_ff.xs14 + t, 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(as.data(), s.pin_ff.asum + (size_t)t * (F / 8), F / 8 * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(yd.data(), s.pd + (size_t)t * E, E * 4, cudaMemcpyDeviceToHost));
                double mv = 0, m0 = 0, m14 = 0, mas = 0; int nbad = 0, imv = 0;
                for (int i = 0; i < F; i++) { const double v = fg[i] / (1 + exp(-fg[i])) * u[i]; if (fabs(v) > mv) { mv = fabs(v); imv = i; }
                    m0 = std::max(m0, (double)fabsf(__half2float(x0[i]))); m14 = std::max(m14, (double)fabsf(__half2float(x14[i]))); if (!std::isfinite(__half2float(x14[i]))) nbad++; }
                for (float a : as) mas = std::max(mas, (double)fabsf(a));
                int ynan = 0; for (float y : yd) ynan += !std::isfinite(y);
                printf("INSPECT: max|swiglu| %.4g at %d (fg %.4g u %.4g), max|xh0| %.4g xs0 %.4g, max|xh14| %.4g xs14 %.4g bad %d, max|asum| %.4g, y nonfinite %d\n",
                       mv, imv, fg[imv], u[imv], m0, xs0, m14, xs14, nbad, mas, ynan);
            }
            pfnan("down", il, d, s.pd, (size_t)T * E, p0); pfnan("o", il, d, s.po, (size_t)T * E, p0); pfnan("att", il, d, s.patt, (size_t)T * HQl, p0);
            CK(cudaEventRecord(s.pev[1], s.st));
        }
        for (int d = 0; d < NG; d++) {
            Shard& s = S[d]; Shard& p = S[1 - d]; CK(cudaSetDevice(d));
            CK(cudaStreamWaitEvent(s.st, p.pev[1], 0));
            P(d, "wait peer down", s.st);
            const float* wn = il + 1 < h.n_layer ? s.L[il + 1].attn_norm : s.out_norm;
            act_fused(ACT_POSTNORM, E, s.pd, 2, s.px + (size_t)off * E, 1, wn, h.eps, s.L[il].post_ffn_norm, 1e-8f, s.px + (size_t)off * E, nullptr, s.pin_e, s.st, nullptr, 0, Tl);
            P(d, "act postnorm", s.st);
        }
    }
    for (int d = 0; d < NG; d++) {
        Shard& s = S[d]; CK(cudaSetDevice(d));
        ActIn last = col(s.pin_e, Tl - 1);
        qmat_gemv(s.out, last, s.logits + (size_t)slot * (h.V / NG), s.st);
        logits_final(s.logits + (size_t)slot * (h.V / NG), h.V / NG, h.lscale, h.cap, s.st);
    }
}

static std::vector<float> readf(const std::string& fn) {
    FILE* f = fopen(fn.c_str(), "rb"); if (!f) return {};
    fseek(f, 0, SEEK_END); const long n = ftell(f) / 4; fseek(f, 0, SEEK_SET);
    std::vector<float> v(n); if (fread(v.data(), 4, n, f) != (size_t)n) v.clear(); fclose(f); return v;
}


// ======================= host API (engine_api.h) =======================
#include "../../common/engine_api.h"
#define MH_LAYOUT 0
#include "../../common/mhead.cuh"
namespace pe {
static gguf::File* g_f = nullptr;
static Hp g_h;
static Shard g_S[NG];
static int g_nctx = 0;
static int* g_htp = nullptr;
static std::map<int, cudaGraphExec_t> g_graphs;
static int g_sp_swa = 8, g_sp_glob = 32, g_long_from = 0;   // 0: also the first tokens use the split attention, whose values do not depend on the other rows of the step
static float* g_hlog = nullptr;    // pinned host logits [MAXR][V]

static void capture_graph(cudaGraphExec_t& ge, int nc) {
    CK(cudaSetDevice(0));
    CK(cudaStreamBeginCapture(g_S[0].st, cudaStreamCaptureModeThreadLocal));   // thread-local: another thread may use the cards meanwhile (images)
    cudaEvent_t fk, jn; CK(cudaEventCreateWithFlags(&fk, cudaEventDisableTiming));
    CK(cudaEventRecord(fk, g_S[0].st));
    CK(cudaSetDevice(1)); CK(cudaStreamWaitEvent(g_S[1].st, fk, 0)); CK(cudaEventCreateWithFlags(&jn, cudaEventDisableTiming));
    decode(g_h, g_S, nc);
    CK(cudaSetDevice(1)); CK(cudaEventRecord(jn, g_S[1].st));
    CK(cudaSetDevice(0)); CK(cudaStreamWaitEvent(g_S[0].st, jn, 0));
    cudaGraph_t g; CK(cudaStreamEndCapture(g_S[0].st, &g)); CK(cudaEventDestroy(fk)); CK(cudaEventDestroy(jn));
    ge = g_stage.build(g);
}
static bool g_built = false; bool step_built() { return g_built; }
static void launch(cudaGraphExec_t ge, int nc) { if (!ge) { decode(g_h, g_S, nc); return; } CK(cudaSetDevice(0)); CK(cudaGraphLaunch(ge, g_S[0].st)); }   // null: no memory for the graph, the step is started kernel by kernel
static cudaGraphExec_t graph(int nc, int maxpos) {
    // bucket 0 uses the fused kernel, which holds at most FUSED_MAX_POS (4096) positions per query
    const int bucket = maxpos < std::min(g_long_from, 4096) ? 0 : maxpos < 8192 ? 1 : maxpos < 65536 ? 2 : 3;
    const int key = nc * 8 + bucket;
    g_built = false; if (g_stage.active) { if (auto e = g_stage.find(key)) return e; } else if (auto it = g_graphs.find(key); it != g_graphs.end()) return it->second;
    g_split_swa = bucket ? g_sp_swa : 1;
    g_split_glob = bucket == 0 ? 1 : bucket == 1 ? g_sp_glob : bucket == 2 ? 128 : 256;
    cudaGraphExec_t ge; capture_graph(ge, nc);
    g_built = true; if (!ge) return ge; if (g_stage.active) g_stage.keep(key, ge); else g_graphs[key] = ge; return ge;
}

bool init(const char* model_path, int n_ctx, int pool_tokens) {
    g_f = new gguf::File(model_path);
    gguf::File& f = *g_f;
    const std::string a = "muse-glimmer.";
    Hp& h = g_h;
    h.n_layer = (int)f.num(a + "block_count"); h.E = (int)f.num(a + "embedding_length"); h.F = (int)f.num(a + "feed_forward_length");
    h.H = (int)f.num(a + "attention.head_count"); h.HK = (int)f.num(a + "attention.head_count_kv"); h.hd = (int)f.num(a + "attention.key_length");
    h.eps = (float)f.num(a + "attention.layer_norm_rms_epsilon"); h.base = (float)f.num(a + "rope.freq_base");
    h.lscale = (float)f.num(a + "logit_scale"); h.cap = (float)f.num(a + "final_logit_softcapping", 0.0);
    h.n_swa = (int)f.num(a + "attention.sliding_window"); h.pat = f.val(a + "attention.sliding_window_pattern").arr;
    h.V = (int)f.tensor("token_embd.weight").ne[1];
    if (h.HK != NG) return false;
    const int units = h.F / 256, u0 = getenv("FSPLIT") ? atoi(getenv("FSPLIT")) : units / 2;   // even split: best for prefill (40/38 was +0.4-1% decode)
    h.f0[0] = 0; h.fn[0] = u0 * 256; h.f0[1] = u0 * 256; h.fn[1] = h.F - u0 * 256;
    g_nctx = n_ctx;
    if (pool_tokens > 0) {
        CK(cudaSetDevice(0)); CK(cudaFree(0));
        int vmm = 0; CUdevice cd; DK(cuDeviceGet(&cd, 0)); DK(cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cd));
        if (!vmm) { fprintf(stderr, "KV pool: no VMM support, using fixed per-slot KV\n"); pool_tokens = 0; }
        else {
            g_gran = kvp::granularity(0); g_ptok = (int)(g_gran / (h.hd * 2));   // one KV head per GPU: hd fp16 per token and layer
            pool_tokens = (pool_tokens + g_ptok - 1) / g_ptok * g_ptok;
        }
    }
    g_pool_tok = pool_tokens; g_layers_ram = std::max(0, std::min(h.n_layer, tier::envi("PE_LAYERS_RAM", 0)));   // two 16 GB cards hold all layers: never automatic here
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); tier::card_limit(); }
    const int nth = std::max(4u, std::thread::hardware_concurrency() / 2 - 2);
    for (int d = 0; d < NG; d++) g_S[d].dev = d;
    p2p_setup(); for (int d = 0; d < NG; d++) g_peer_of[d] = &g_S[1 - d];
    {
        const auto& te = f.tensor("token_embd.weight");
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc(&g_emb_host, (size_t)h.V * h.E * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        memcpy(g_emb_host, te.data, (size_t)h.V * h.E * 2);
    }
    { std::thread t1([&] { load_shard(f, h, g_S[1], n_ctx, nth); }); load_shard(f, h, g_S[0], n_ctx, nth); t1.join(); }
    f.release();
    if (g_pool_tok > 0) {   // shared KV pool of the global layers: card memory first, the rest in RAM. The image encoder lies on the second card
        std::vector<kvp::Pager::Arr> arr; for (int d = 0; d < NG; d++) for (auto& l : g_S[d].L) if (!l.swa) for (int kv = 0; kv < 2; kv++) { kvp::Pager::Arr a{d, {}}; for (int c = 0; c < MAXS; c++) a.va.push_back((CUdeviceptr)(kv ? l.vc : l.kc)[c]); arr.push_back(a); }
        int pages = 0; const size_t k0 = ((size_t)tier::envi("PE_VRAM_FREE_MB", 350) + tier::row_graphs_mb(MAXS, MAXR)) << 20; CK(cudaSetDevice(0)); if (!tier::make_pager(g_pg, g_gran, g_ptok, MAXS, n_ctx, arr, g_pool_tok, {0, 1}, {k0, k0 + ((size_t)tier::envi("PE_VISION_MB", 0) << 20)}, &pages)) return false;
        g_pool_tok = g_pg.pool_tokens(); std::vector<bool> gl; for (auto& l : g_S[0].L) gl.push_back(!l.swa); g_stage.init(g_pg, pages, gl, MAXR); }
    g_xev.resize(h.n_layer * 2 * NG);
    for (int i = 0; i < (int)g_xev.size(); i++) { CK(cudaSetDevice(i % NG)); CK(cudaEventCreateWithFlags(&g_xev[i], cudaEventDisableTiming)); }
    CK(cudaSetDevice(0));
    CK(cudaMallocHost(&g_htp, 8 * MAXR));
    CK(cudaMallocHost(&g_hlog, (size_t)MAXR * h.V * 4));
    for (int c = 0; c < MAXR; c++) { g_htp[2 * c] = 0; g_htp[2 * c + 1] = 0; }
    if (!getenv("PE_NO_WARMUP")) {   // tune the prefill GEMM algorithms for every batch-size bucket now, not on first use
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> tk(PT, 0);
        if (g_pool_tok > 0 && (kv_use(0, 1), !kv_ensure(0, PT))) { fprintf(stderr, "KV pool too small\n"); return false; }
        for (int T : {16, 32, 64, 128, 256, 512, 1024}) ::prefill(g_h, g_S, tk.data(), std::min(T, n_ctx - 1), 0, 0);
        if (g_pool_tok > 0) { kv_trim(0, 0); kv_use(0, 0); }
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        fprintf(stderr, "prefill warmup/autotune: %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return true;
}
// a page = one chunk of every global layer's keys and values on both cards (common/kvpager.hpp); g_pool_tok = 0: fixed memory per slot
bool kv_ensure(int s, int n) { return g_pool_tok > 0 ? g_pg.ensure(s, n) : n <= g_nctx; }
int kv_trim(int s, int n) { if (g_pool_tok <= 0) return n; g_pg.trim(s, n); return std::min(n, (int)g_pg.sp[s].size() * g_ptok); }
int kv_free_tokens() { return g_pool_tok > 0 ? g_pg.free_tokens() : MAXS * g_nctx; }
int kv_page_tokens() { return g_pool_tok > 0 ? g_ptok : g_nctx; }
int kv_pool_tokens() { return g_pool_tok > 0 ? g_pool_tok : MAXS * g_nctx; }
void kv_use(int s, int r) { if (g_pool_tok > 0) g_pg.use(s, r); }
void kv_balance() { if (g_pool_tok > 0) g_pg.balance(); }
void residency(Residency* r) { const long long pb = g_pool_tok > 0 ? g_pg.page_bytes() : 0; *r = {g_h.n_layer, g_layers_ram, g_pool_tok > 0 ? g_pg.vram_tokens() : MAXS * g_nctx, g_pg.ram_max * g_ptok, g_pg.ram_live * pb, g_pg.in_pages * pb, g_pg.out_pages * pb, g_pg.swap_us, kv_page_tokens()}; }
void kv_slot_pages(int s, int* v, int* r) { *v = *r = 0; if (g_pool_tok > 0) { *v = g_pg.n_v[s]; *r = g_pg.n_r[s]; } }
int n_vocab() { return g_h.V; }
int max_slots() { return MAXS; }
int n_ctx() { return g_nctx; }
int prefill_batch() { return PT; }

void prefill(int slot, const int* toks, int n, int p0, float* logits_out) {
    ::prefill(g_h, g_S, toks, n, p0, slot);
    // the engine streams are non-blocking: a plain cudaMemcpy would not wait for the lm_head (stale logits)
    const size_t hv = g_h.V / NG;
    for (int d = 0; d < NG; d++) {
        CK(cudaSetDevice(d));
        CK(cudaMemcpyAsync(g_hlog + d * hv, g_S[d].logits + (size_t)slot * hv, hv * 4, cudaMemcpyDeviceToHost, g_S[d].st));
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
    memcpy(logits_out, g_hlog, (size_t)g_h.V * 4);
}
// prefill without reading the logits (all but the last batch of a prompt)
void prefill_nolog(int slot, const int* toks, int n, int p0) {
    ::prefill(g_h, g_S, toks, n, p0, slot);
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
// decode column c uses the KV cache of slots[c] (slots == nullptr: identity); the table lives in device memory and is
// read by the attention kernels at run time, so the captured graphs stay valid
static int g_map[MAXR] = {0, 1, 2, 3, 0, 1};
static void set_map(int nc, const int* slots) {
    bool ch = false;
    for (int c = 0; c < nc; c++) { const int sl = slots ? slots[c] : c; if (g_map[c] != sl) { g_map[c] = sl; ch = true; } }
    if (!ch) return;
    for (int d = 0; d < NG; d++) {
        Shard& s = g_S[d]; CK(cudaSetDevice(d));
        for (int il = 0; il < g_h.n_layer; il++) for (int c = 0; c < MAXR; c++) {
            s.kvtab_h[(il * 2) * MAXR + c] = s.L[il].kc[g_map[c]]; s.kvtab_h[(il * 2 + 1) * MAXR + c] = s.L[il].vc[g_map[c]]; }
        CK(cudaMemcpyAsync(s.kvtab, s.kvtab_h.data(), s.kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice, s.st));
        CK(cudaStreamSynchronize(s.st));
    }
}
int swa_window() { return g_h.n_swa; }
const double* row_cost() { static const double c[MAXR] = {1, 1.28, 1.55, 1.88, 2.12, 2.37}; return c; }   // 20.9-22.8 / 27.2-29.0 / 33.1-35.0 / 40.4-42.5 / 45.4-47.7 / 50.7-53.1 ms (GP100 + P100, warm, 300-2,500 tokens)
int max_rows() { return tier::step_rows(MAXS, MAXR); }
int swa_ring() { return ::swa_ring(g_h.n_swa, g_nctx); }
bool has_checkpoints() { return g_S[0].L.size() && (g_S[0].L[0].ck_k[0] || !g_S[0].L[0].swa) && !getenv("NO_CKPT"); }
// copy the SWA rings of `slot` to its checkpoint (save) or back (restore); global-layer KV needs no copy (never overwritten)
void checkpoint(int slot, bool save) {
    for (int d = 0; d < NG; d++) {
        Shard& s = g_S[d]; CK(cudaSetDevice(d));
        const size_t HKl = (size_t)g_h.HK * g_h.hd / NG;
        for (auto& l : s.L) if (l.swa && l.ck_k[slot]) {
            const size_t nb = (size_t)l.nslots * HKl * 2;
            CK(cudaMemcpyAsync(save ? l.ck_k[slot] : l.kc[slot], save ? l.kc[slot] : l.ck_k[slot], nb, cudaMemcpyDeviceToDevice, s.st));
            CK(cudaMemcpyAsync(save ? l.ck_v[slot] : l.vc[slot], save ? l.vc[slot] : l.ck_v[slot], nb, cudaMemcpyDeviceToDevice, s.st));
        }
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
// restore points (engine_api.h): per GPU, SWA layer and K / V: swa_window() rows, row i = position max(0, pos - window) + i
size_t snap_bytes() { size_t b = 0; for (int d = 0; d < NG; d++) for (auto& l : g_S[d].L) if (l.swa) b += (size_t)std::min(g_h.n_swa, l.nslots) * ((size_t)g_h.HK * g_h.hd / NG) * 2 * 2; return b; }
void* snap_alloc() { void* p = nullptr; if (cudaMallocHost(&p, snap_bytes()) != cudaSuccess) { cudaGetLastError(); return nullptr; } return p; }
void snap_free(void* p) { if (p) cudaFreeHost(p); }
void snap_copy(int slot, int pos, void* host, bool save) {
    char* o = (char*)host;
    for (int d = 0; d < NG; d++) {
        Shard& s = g_S[d]; CK(cudaSetDevice(d));
        const size_t row = (size_t)g_h.HK * g_h.hd / NG * 2;
        for (auto& l : s.L) if (l.swa) {
            const int W = std::min(g_h.n_swa, l.nslots), lo = std::max(0, pos - W);
            for (__half* ring : {l.kc[slot], l.vc[slot]}) {
                for (int q = lo; q < pos;) { const int r = q % l.nslots, n = std::min(pos - q, l.nslots - r); char *h = o + (size_t)(q - lo) * row, *c = (char*)ring + (size_t)r * row;
                    CK(cudaMemcpyAsync(save ? h : c, save ? c : h, (size_t)n * row, save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, s.st)); q += n; }
                o += (size_t)W * row;
            }
        }
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
// copy the cached prefix of slot `src` (positions [0, ntok)) into slot `dst`: global-layer K/V rows, and the SWA rings
// (from src's checkpoint when from_ckpt). dst must already hold ntok positions in the pool (kv_ensure).
void kv_copy(int dst, int src, int ntok, bool from_ckpt) {
    if (g_pool_tok > 0) g_pg.copy(dst, src, ntok);
    for (int d = 0; d < NG; d++) {
        Shard& s = g_S[d]; CK(cudaSetDevice(d));
        const size_t HKl = (size_t)g_h.HK * g_h.hd / NG;
        for (auto& l : s.L) {
            if (!l.swa) { if (g_pool_tok > 0) continue;   // copied page by page below
                CK(cudaMemcpyAsync(l.kc[dst], l.kc[src], (size_t)ntok * HKl * 2, cudaMemcpyDeviceToDevice, s.st));
                CK(cudaMemcpyAsync(l.vc[dst], l.vc[src], (size_t)ntok * HKl * 2, cudaMemcpyDeviceToDevice, s.st));
            } else {
                const size_t nb = (size_t)l.nslots * HKl * 2;
                const __half* sk = from_ckpt ? l.ck_k[src] : l.kc[src]; const __half* sv = from_ckpt ? l.ck_v[src] : l.vc[src];
                CK(cudaMemcpyAsync(l.kc[dst], sk, nb, cudaMemcpyDeviceToDevice, s.st));
                CK(cudaMemcpyAsync(l.vc[dst], sv, nb, cudaMemcpyDeviceToDevice, s.st));
            }
        }
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
void decode(int nc, const int* toks, const int* pos, float* logits_out) { g_stage.active = false;
    set_map(nc, nullptr);
    int maxpos = 0;
    for (int c = 0; c < MAXR; c++) { g_htp[2 * c] = c < nc ? toks[c] : 0; g_htp[2 * c + 1] = c < nc ? pos[c] : 0; if (c < nc) maxpos = std::max(maxpos, pos[c]); }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(g_S[d].tp, g_htp, 8 * MAXR, cudaMemcpyHostToDevice)); }
    launch(graph(nc, maxpos), nc); CK(cudaStreamSynchronize(g_S[0].st));
    const size_t hv = g_h.V / NG;
    for (int d = 0; d < NG; d++) {
        CK(cudaSetDevice(d));
        for (int c = 0; c < nc; c++) CK(cudaMemcpyAsync(g_hlog + (size_t)c * g_h.V + d * hv, g_S[d].logits + (size_t)c * hv, hv * 4, cudaMemcpyDeviceToHost, g_S[d].st));
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
    memcpy(logits_out, g_hlog, (size_t)nc * g_h.V * 4);
}
int topk_count() { return NG * TOPK; }
// full logits of row `row` of the last step (decode: the column; prefill_topk: the slot), e.g. when a grammar rejects
// every top-K candidate
void fetch_logits(int row, float* out) {
    const size_t hv = g_h.V / NG;
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpyAsync(g_hlog + d * hv, g_S[d].logits + (size_t)row * hv, hv * 4, cudaMemcpyDeviceToHost, g_S[d].st)); }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
    memcpy(out, g_hlog, (size_t)g_h.V * 4);
}
// ---- trained draft head: h = residual stream after the last layer, which every card has complete
static std::unique_ptr<mhead::Drafter> g_dh; static int g_hpre = 0;   // > 0: the last run was a prompt batch of this many tokens
bool draft_init(const char* dir) try { std::vector<mhead::Card> c; for (int d = 0; d < NG; d++) { if (g_S[d].out.type != 23) throw std::runtime_error("output.weight is not IQ4_XS"); c.push_back({d, g_S[d].st, g_S[d].out.w, d * (g_h.V / NG), g_h.V / NG, g_S[d].out_norm}); } g_dh.reset(new mhead::Drafter(dir, g_h.E, g_h.V, (const uint16_t*)g_emb_host, c)); fprintf(stderr, "draft head: rank %d, %zu table entries\n", g_dh->H.r, g_dh->H.ent.size() / 2); return true; } catch (const std::exception& e) { fprintf(stderr, "draft head: off, %s\n", e.what()); return false; }
bool draft_head() { return (bool)g_dh; }
int draft_next(int row, int x1, float* margin, const int* more, int n_more) { const float* h[NG]; for (int d = 0; d < NG; d++) h[d] = g_hpre ? g_S[d].px + (size_t)(g_hpre - 1) * g_h.E : g_S[d].x + (size_t)row * g_h.E; return g_dh->draft(h, x1, margin, more, n_more); }
void draft_hidden(int row, float* h) { CK(cudaSetDevice(0)); CK(cudaMemcpy(h, g_hpre ? g_S[0].px + (size_t)(g_hpre - 1) * g_h.E : g_S[0].x + (size_t)row * g_h.E, (size_t)g_h.E * 4, cudaMemcpyDeviceToHost)); }
int draft_scores(const int** c, const float** s) { *c = g_dh->c.data(); *s = g_dh->score.data(); return (int)g_dh->c.size(); }
void decode_topk(int nc, const int* slots, const int* toks, const int* pos, float* vals_out, int* toks_out) {
    g_hpre = 0;
    set_map(nc, slots);
    int maxpos = 0;
    for (int c = 0; c < MAXR; c++) { g_htp[2 * c] = c < nc ? toks[c] : 0; g_htp[2 * c + 1] = c < nc ? pos[c] : 0; if (c < nc) maxpos = std::max(maxpos, pos[c]); }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(g_S[d].tp, g_htp, 8 * MAXR, cudaMemcpyHostToDevice)); }
    if (maxpos >= g_long_from) g_stage.prepare(nc, g_map, pos); else g_stage.active = false;
    launch(graph(nc, maxpos), nc);
    // per GPU: [nc][TOPK] candidates -> output [slot][gpu][TOPK]
    std::vector<float> v((size_t)NG * nc * TOPK); std::vector<int> ix((size_t)NG * nc * TOPK);
    for (int d = 0; d < NG; d++) {
        CK(cudaSetDevice(d));
        CK(cudaMemcpyAsync(v.data() + (size_t)d * nc * TOPK, g_S[d].tk_val, (size_t)nc * TOPK * 4, cudaMemcpyDeviceToHost, g_S[d].st));
        CK(cudaMemcpyAsync(ix.data() + (size_t)d * nc * TOPK, g_S[d].tk_idx, (size_t)nc * TOPK * 4, cudaMemcpyDeviceToHost, g_S[d].st));
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
    for (int c = 0; c < nc; c++) for (int d = 0; d < NG; d++) {
        memcpy(vals_out + ((size_t)c * NG + d) * TOPK, v.data() + ((size_t)d * nc + c) * TOPK, TOPK * 4);
        memcpy(toks_out + ((size_t)c * NG + d) * TOPK, ix.data() + ((size_t)d * nc + c) * TOPK, TOPK * 4);
    }
}
int n_embd() { return g_h.E; }
void prefill_embd(int slot, const float* embd, int n, int p0) {
    ::prefill(g_h, g_S, nullptr, n, p0, slot, embd);
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
void prefill_topk(int slot, const int* toks, int n, int p0, float* vals_out, int* toks_out) {
    g_hpre = n;
    ::prefill(g_h, g_S, toks, n, p0, slot);
    for (int d = 0; d < NG; d++) {
        CK(cudaSetDevice(d));
        topk(g_S[d].logits + (size_t)slot * (g_h.V / NG), g_h.V / NG, 1, TOPK, d * (g_h.V / NG), g_S[d].tk_val, g_S[d].tk_idx, g_S[d].st);
        CK(cudaMemcpyAsync(vals_out + d * TOPK, g_S[d].tk_val, TOPK * 4, cudaMemcpyDeviceToHost, g_S[d].st));
        CK(cudaMemcpyAsync(toks_out + d * TOPK, g_S[d].tk_idx, TOPK * 4, cudaMemcpyDeviceToHost, g_S[d].st));
    }
    for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaStreamSynchronize(g_S[d].st)); }
}
} // namespace pe

#ifndef PE_NO_MAIN
#include "../../common/muse_kvtest.hpp"
int main(int argc, char** argv) {
    if (getenv("KVTEST")) return kvtest(argc, argv, g_pg);
    if (argc < 3) { fprintf(stderr, "usage: pe2 MODEL REFDIR\n"); return 1; }
    const std::string ref = argv[2];
    auto t0 = std::chrono::steady_clock::now();
    gguf::File f(argv[1]);
    const std::string a = "muse-glimmer.";
    Hp h;
    h.n_layer = (int)f.num(a + "block_count"); h.E = (int)f.num(a + "embedding_length"); h.F = (int)f.num(a + "feed_forward_length");
    h.H = (int)f.num(a + "attention.head_count"); h.HK = (int)f.num(a + "attention.head_count_kv"); h.hd = (int)f.num(a + "attention.key_length");
    h.eps = (float)f.num(a + "attention.layer_norm_rms_epsilon"); h.base = (float)f.num(a + "rope.freq_base");
    h.lscale = (float)f.num(a + "logit_scale"); h.cap = (float)f.num(a + "final_logit_softcapping", 0.0);
    h.n_swa = (int)f.num(a + "attention.sliding_window"); h.pat = f.val(a + "attention.sliding_window_pattern").arr;
    h.V = (int)f.tensor("token_embd.weight").ne[1];
    if (h.HK != NG) { fprintf(stderr, "expects %d KV heads\n", NG); return 1; }
    {   // FFN split in units of 256 columns; FSPLIT = units for GPU 0 (default: half)
        const int units = h.F / 256, u0 = getenv("FSPLIT") ? atoi(getenv("FSPLIT")) : units / 2;   // even split: best for prefill (40/38 was +0.4-1% decode)   // default 40/38 of 78: the GP100 clocks ~8% higher
        h.f0[0] = 0; h.fn[0] = u0 * 256; h.f0[1] = u0 * 256; h.fn[1] = h.F - u0 * 256;
        fprintf(stderr, "FFN split: GPU0 %d, GPU1 %d columns\n", h.fn[0], h.fn[1]);
    }
    g_pfb = getenv("PF_BYTES") ? atoi(getenv("PF_BYTES")) : 0;
    g_xfer = getenv("XFER") ? atoi(getenv("XFER")) : 0;
    g_split_swa = getenv("SPLIT_SWA") ? atoi(getenv("SPLIT_SWA")) : 8;
    g_split_glob = getenv("SPLIT_GLOB") ? atoi(getenv("SPLIT_GLOB")) : 32;
    const int n_ctx = getenv("CTX") ? atoi(getenv("CTX")) : 4096, nth = std::max(4u, std::thread::hardware_concurrency() / 2 - 2);
    Shard S[NG];
    for (int d = 0; d < NG; d++) {
        S[d].dev = d;
    }
    p2p_setup(); for (int d = 0; d < NG; d++) g_peer_of[d] = &S[1 - d];
    if (!getenv("EMB_GPU")) {
        const auto& te = f.tensor("token_embd.weight");
        CK(cudaSetDevice(0));
        CK(cudaHostAlloc(&g_emb_host, (size_t)h.V * h.E * 2, cudaHostAllocMapped | cudaHostAllocPortable));
        memcpy(g_emb_host, te.data, (size_t)h.V * h.E * 2);
    }
    { std::thread t1([&] { load_shard(f, h, S[1], n_ctx, nth); }); load_shard(f, h, S[0], n_ctx, nth); t1.join(); }
    for (int d = 0; d < NG; d++) { size_t fr, tot; CK(cudaSetDevice(d)); CK(cudaMemGetInfo(&fr, &tot)); fprintf(stderr, "GPU%d: %.2f GB free of %.2f after load (ctx %d x %d slots)\n", d, fr / 1e9, tot / 1e9, n_ctx, MAXS); }
    g_xev.resize(h.n_layer * 2 * NG);
    for (int i = 0; i < (int)g_xev.size(); i++) { CK(cudaSetDevice(i % NG)); CK(cudaEventCreateWithFlags(&g_xev[i], cudaEventDisableTiming)); }
    fprintf(stderr, "load %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    std::vector<int> toks;
    { FILE* tf = fopen((ref + "/tokens.bin").c_str(), "rb"); int n = 0; if (!tf || fread(&n, 4, 1, tf) != 1) { fprintf(stderr, "no tokens.bin\n"); return 1; }
      toks.resize(n); if (fread(toks.data(), 4, n, tf) != (size_t)n) return 1; fclose(tf); }
    int* h_tp; CK(cudaMallocHost(&h_tp, 8 * MAXS));
    auto set_tp = [&](int nc, int tok, int pos) {           // all slots: same token sequence (correctness check)
        for (int c = 0; c < nc; c++) { h_tp[2 * c] = tok; h_tp[2 * c + 1] = pos; }
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(S[d].tp, h_tp, 8 * MAXS, cudaMemcpyHostToDevice)); }
    };
    // capture one decode step spanning both GPUs: GPU 0's stream is the origin, GPU 1's stream joins via an event
    auto capture = [&](cudaGraphExec_t& ge, int nc) {
        CK(cudaSetDevice(0));
        CK(cudaStreamBeginCapture(S[0].st, cudaStreamCaptureModeGlobal));
        cudaEvent_t fk, jn; CK(cudaEventCreateWithFlags(&fk, cudaEventDisableTiming));
        CK(cudaEventRecord(fk, S[0].st));
        CK(cudaSetDevice(1)); CK(cudaStreamWaitEvent(S[1].st, fk, 0)); CK(cudaEventCreateWithFlags(&jn, cudaEventDisableTiming));
        decode(h, S, nc);
        CK(cudaSetDevice(1)); CK(cudaEventRecord(jn, S[1].st));
        CK(cudaSetDevice(0)); CK(cudaStreamWaitEvent(S[0].st, jn, 0));
        cudaGraph_t g; CK(cudaStreamEndCapture(S[0].st, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    };
    // decode graphs per (slots, attention mode): short positions use the fused single-pass attention, long ones the
    // split (flash-decoding) path; the host knows the positions and picks the graph per step
    const int split_swa = g_split_swa, split_glob = g_split_glob;
    const int long_from = getenv("LONG_FROM") ? atoi(getenv("LONG_FROM")) : 256;   // fused faster only below ~a few hundred positions
    std::map<int, cudaGraphExec_t> graphs;
    // position buckets: < long_from fused; then the global layers' split count grows with the context
    auto graph_for = [&](int nc, int maxpos) {
        const int bucket = maxpos < long_from ? 0 : maxpos < 8192 ? 1 : maxpos < 65536 ? 2 : 3;
        static const int glob_splits[4] = {1, 0, 128, 256};
        const int key = nc * 8 + bucket;
        auto it = graphs.find(key);
        if (it != graphs.end()) return it->second;
        g_split_swa = bucket ? split_swa : 1;
        g_split_glob = bucket == 0 ? 1 : bucket == 1 ? split_glob : glob_splits[bucket];
        cudaGraphExec_t ge; capture(ge, nc);
        graphs[key] = ge; return ge;
    };
    auto rl = readf(ref + "/logits.bin");
    auto compare = [&](const std::vector<float>& lg) {
        double dot = 0, na = 0, nb = 0, e2 = 0;
        for (size_t i = 0; i < lg.size(); i++) { dot += (double)lg[i] * rl[i]; na += (double)lg[i] * lg[i]; nb += (double)rl[i] * rl[i]; e2 += ((double)lg[i] - rl[i]) * ((double)lg[i] - rl[i]); }
        int best = 0; for (size_t i = 1; i < lg.size(); i++) if (lg[i] > lg[best]) best = (int)i;
        printf("cos %.6f rel.err %.2e argmax %d", dot / sqrt(na * nb), sqrt(e2 / nb), best);
    };
    cudaEvent_t e0, e1; CK(cudaSetDevice(0)); cudaEventCreate(&e0); cudaEventCreate(&e1);
    if (getenv("NANDBG")) {
        g_nandbg = true;
        for (size_t i = 0; i < toks.size() && !g_nanfound; i++) {
            set_tp(2, toks[i], (int)i); decode(h, S, 2);
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); for (int c = 0; c < 2; c++) chk("logits", 99, S[d].logits, h.V / NG, c, h.V / NG); }
            printf("token %zu ok=%d\n", i, !g_nanfound);
        }
        if (!g_nanfound) printf("NAN: none found\n");
        return 0;
    }
    if (getenv("POSTEST")) {   // decode speed at large positions (timing only; KV content is whatever is in memory)
        for (int nc : {1, 4}) for (int pos : {256, 4096, 32768, 131072, 262143}) {
            if (pos >= n_ctx) continue;
            for (int c = 0; c < nc; c++) { h_tp[2 * c] = toks[0]; h_tp[2 * c + 1] = pos; }
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(S[d].tp, h_tp, 8 * MAXS, cudaMemcpyHostToDevice)); }
            cudaGraphExec_t ge = graph_for(nc, pos);
            CK(cudaSetDevice(0)); CK(cudaGraphLaunch(ge, S[0].st)); CK(cudaStreamSynchronize(S[0].st));
            cudaEventRecord(e0, S[0].st);
            for (int r = 0; r < 10; r++) CK(cudaGraphLaunch(ge, S[0].st));
            cudaEventRecord(e1, S[0].st); CK(cudaStreamSynchronize(S[0].st));
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            printf("slots %d at pos %6d: %.2f ms/step = %.1f tok/s total\n", nc, pos, ms / 10, nc * 10000.f / ms);
            if (getenv("PROFILE") && nc == 1) {
                const int bucket = pos < long_from ? 0 : pos < 8192 ? 1 : pos < 65536 ? 2 : 3;
                g_split_swa = bucket ? split_swa : 1; g_split_glob = bucket == 0 ? 1 : bucket == 1 ? split_glob : (bucket == 2 ? 128 : 256);
                g_prof = true; decode(h, S, nc);
                for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
                std::map<std::string, double> tot;
                for (size_t i = 1; i < g_ev[1].size(); i++) { float m2; cudaEventElapsedTime(&m2, g_ev[1][i - 1].second, g_ev[1][i].second); tot[g_ev[1][i].first] += m2; }
                printf("   profile GPU1:"); for (auto& kv : tot) printf("  %s %.2f", kv.first.c_str(), kv.second); printf("\n");
                g_ev[0].clear(); g_ev[1].clear(); g_prof = false; CK(cudaSetDevice(0));
            }
        }
        return 0;
    }
    if (getenv("PD")) {   // prefill tokens [0, n-1), then decode the last token with the decode graph (slot 0) and compare
        const int n = (int)toks.size();
        for (int b = 0; b < n - 1; b += PT) prefill(h, S, toks.data() + b, std::min(PT, n - 1 - b), b, 0);
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
        set_tp(1, toks[n - 1], n - 1); cudaGraphExec_t ge = graph_for(1, n - 1);
        set_tp(1, toks[n - 1], n - 1);
        CK(cudaSetDevice(0)); CK(cudaGraphLaunch(ge, S[0].st)); CK(cudaStreamSynchronize(S[0].st));
        std::vector<float> lg(h.V);
        for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(lg.data() + (size_t)d * (h.V / NG), S[d].logits, (size_t)(h.V / NG) * 4, cudaMemcpyDeviceToHost)); }
        if (getenv("DUMPLOG")) { FILE* df = fopen(getenv("DUMPLOG"), "wb"); fwrite(lg.data(), 4, lg.size(), df); fclose(df); }
        printf("prefill %d + decode 1 at pos %d: ", n - 1, n - 1); if (rl.size() == lg.size()) compare(lg); printf("\n");
        CK(cudaSetDevice(0)); cudaEventRecord(e0, S[0].st);
        for (int r = 0; r < 20; r++) CK(cudaGraphLaunch(ge, S[0].st));
        cudaEventRecord(e1, S[0].st); CK(cudaStreamSynchronize(S[0].st));
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("decode at pos %d: %.2f ms/token\n", n - 1, ms / 20);
        return 0;
    }
    if (getenv("PFSWEEP")) {   // prefill speed per batch size T (tokens of the reference prompt, repeated), at position P0
        const int p0 = getenv("P0") ? atoi(getenv("P0")) : 0;
        std::vector<int> tk(PT); for (int i = 0; i < PT; i++) tk[i] = toks[i % toks.size()];
        for (int T : (getenv("PFT") ? std::vector<int>{atoi(getenv("PFT")), getenv("PFT2") ? atoi(getenv("PFT2")) : 1, getenv("PFT3") ? atoi(getenv("PFT3")) : 4} : std::vector<int>{16, 32, 64, 128, 256, 512, 1024})) {
            double best = 1e9;
            for (int rep = 0; rep < 3; rep++) {
                for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
                auto t0 = std::chrono::steady_clock::now();
                prefill(h, S, tk.data(), T, p0, 0);
                for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
                best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                if (rep < 2) prefill_timer_report_clear(); 
            }
            printf("T=%4d p0=%d: %.1f ms = %.1f tok/s\n", T, p0, best * 1e3, T / best);
            if (getenv("PROFILE")) {
                g_prof = true; prefill(h, S, tk.data(), T, p0, 0);
                for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
                for (int d = 0; d < NG; d++) {
                    std::map<std::string, double> tot; double all = 0;
                    for (size_t i = 1; i < g_ev[d].size(); i++) { float m2; cudaEventElapsedTime(&m2, g_ev[d][i - 1].second, g_ev[d][i].second); tot[g_ev[d][i].first] += m2; all += m2; }
                    printf("  GPU%d (%.1f ms):", d, all); for (auto& kv : tot) printf("  %s %.1f", kv.first.c_str(), kv.second); printf("\n");
                    g_ev[d].clear();
                }
                g_prof = false;
            }
            prefill_timer_report();
        }
        return 0;
    }
    if (getenv("PREFILL")) {   // prefill the whole reference prompt in batches of PT, compare last-token logits, time it
        const int n = (int)toks.size();
        for (int rep = 0; rep < 3; rep++) {
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
            auto t0 = std::chrono::steady_clock::now();
            const int PB = getenv("PFBATCH") ? atoi(getenv("PFBATCH")) : PT;
            for (int b = 0; b < n; b += PB) prefill(h, S, toks.data() + b, std::min(PB, n - b), b, 0);
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::vector<float> lg(h.V);
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(lg.data() + (size_t)d * (h.V / NG), S[d].logits, (size_t)(h.V / NG) * 4, cudaMemcpyDeviceToHost)); }
            if (getenv("DUMPLOG")) { FILE* df = fopen(getenv("DUMPLOG"), "wb"); fwrite(lg.data(), 4, lg.size(), df); fclose(df); }
            printf("prefill %d tokens: %.1f ms = %.1f tok/s  ", n, sec * 1e3, n / sec);
            if (rl.size() == lg.size()) compare(lg);
            printf("\n");
            prefill_timer_report();
        }
        return 0;
    }
    if (getenv("NANGRAPH")) {
        const int nc = 2; cudaGraphExec_t ge; set_tp(nc, toks[0], 0); capture(ge, nc);
        g_nandbg = true;
        for (size_t i = 0; i < toks.size(); i++) {
            set_tp(nc, toks[i], (int)i); CK(cudaSetDevice(0)); CK(cudaGraphLaunch(ge, S[0].st)); CK(cudaStreamSynchronize(S[0].st));
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); for (int c = 0; c < nc; c++) {
                char w[64]; snprintf(w, sizeof w, "graph tok %zu dev %d x", i, d); chk(w, 0, S[d].x, h.E, c, h.E);
                snprintf(w, sizeof w, "graph tok %zu dev %d logits", i, d); chk(w, 0, S[d].logits, h.V / NG, c, h.V / NG); } }
        }
        if (!g_nanfound) printf("NAN: none in graph run\n");
        {   // magnitudes of the layer-51 GEMV outputs per column (device 0)
            CK(cudaSetDevice(0)); const int HQl = h.H * h.hd / NG;
            auto mx = [&](const float* p, size_t n) { std::vector<float> v(n); CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost)); float m = 0; for (float x : v) m = fmaxf(m, fabsf(x)); return m; };
            for (int c = 0; c < nc; c++) printf("col %d: |q| %.3g |g| %.3g |kv| %.3g |att| %.3g |o own| %.3g |o peer| %.3g |u| %.3g |down own| %.3g\n", c,
                mx(S[0].q + (size_t)c * HQl, HQl), mx(S[0].g + (size_t)c * HQl, HQl), mx(S[0].k + (size_t)c * 256, 256), mx(S[0].att + (size_t)c * HQl, HQl),
                mx(S[0].o_in[1] + (size_t)c * h.E, h.E), mx(S[0].o_in[1] + (size_t)(nc + c) * h.E, h.E), mx(S[0].u + (size_t)c * h.fn[0], h.fn[0]),
                mx(S[0].d_in[1] + (size_t)c * h.E, h.E));
        }
        for (int c = 0; c < nc; c++) for (int d = 0; d < NG; d++) {
            CK(cudaSetDevice(d)); std::vector<float> l(h.V / NG);
            CK(cudaMemcpy(l.data(), S[d].logits + (size_t)c * (h.V / NG), l.size() * 4, cudaMemcpyDeviceToHost));
            float m = 0; int am = 0; for (size_t i = 0; i < l.size(); i++) if (fabsf(l[i]) > m) { m = fabsf(l[i]); am = (int)i; }
            printf("slot %d dev %d: max|logit| %.3f at %d", c, d, m, am + d * (h.V / NG));
            std::vector<float> x(h.E); CK(cudaMemcpy(x.data(), S[d].x + (size_t)c * h.E, h.E * 4, cudaMemcpyDeviceToHost));
            float mx = 0; for (float v : x) mx = fmaxf(mx, fabsf(v));
            std::vector<__half> xh(h.E); CK(cudaMemcpy(xh.data(), S[d].in_e.xh0 + (size_t)c * h.E, h.E * 2, cudaMemcpyDeviceToHost));
            float mh = 0; for (auto v : xh) mh = fmaxf(mh, fabsf(__half2float(v)));
            float xs; CK(cudaMemcpy(&xs, S[d].in_e.xs0 + c, 4, cudaMemcpyDeviceToHost));
            printf("   max|x| %.3f  max|xh0| %.3f  xs0 %.4g\n", mx, mh, xs);
        }
        return 0;
    }
    std::vector<int> ncs = {1, 2, 4};
    if (getenv("SLOTS")) ncs = {atoi(getenv("SLOTS"))};
    for (int nc : ncs) {
        // fresh sequence in every slot: run the prompt token by token
        set_tp(nc, toks[0], 0); cudaGraphExec_t ge = graph_for(nc, (int)toks.size() - 1);
        float msum = 0;
        for (size_t i = 0; i < toks.size(); i++) {
            set_tp(nc, toks[i], (int)i);
            CK(cudaSetDevice(0));
            cudaEventRecord(e0, S[0].st); CK(cudaGraphLaunch(ge, S[0].st)); cudaEventRecord(e1, S[0].st);
            CK(cudaStreamSynchronize(S[0].st));
            float ms; cudaEventElapsedTime(&ms, e0, e1); msum += ms;
        }
        printf("slots %d: ", nc);
        for (int c = 0; c < nc; c++) {
            std::vector<float> lg(h.V);
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaMemcpy(lg.data() + (size_t)d * (h.V / NG), S[d].logits + (size_t)c * (h.V / NG), (size_t)(h.V / NG) * 4, cudaMemcpyDeviceToHost)); }
            if (getenv("DUMPLOG")) { std::string fn = std::string(getenv("DUMPLOG")) + ".dec" + std::to_string(nc) + "_" + std::to_string(c); FILE* df = fopen(fn.c_str(), "wb"); fwrite(lg.data(), 4, lg.size(), df); fclose(df); }
            if (rl.size() == lg.size()) { printf("[slot %d ", c); compare(lg); printf("] "); }
        }
        CK(cudaSetDevice(0));
        cudaEventRecord(e0, S[0].st);
        for (int r = 0; r < 20; r++) CK(cudaGraphLaunch(ge, S[0].st));
        cudaEventRecord(e1, S[0].st); CK(cudaStreamSynchronize(S[0].st));
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("\n  slots %d: %.2f ms/step = %.1f tok/s per slot, %.1f tok/s total\n", nc, ms / 20, 20000.f / ms, nc * 20000.f / ms);
        if (getenv("PROFILE")) {
            g_prof = true; decode(h, S, nc);
            for (int d = 0; d < NG; d++) { CK(cudaSetDevice(d)); CK(cudaDeviceSynchronize()); }
            for (int d = 0; d < NG; d++) {
                std::map<std::string, double> tot; double all = 0;
                for (size_t i = 1; i < g_ev[d].size(); i++) { float m2; cudaEventElapsedTime(&m2, g_ev[d][i - 1].second, g_ev[d][i].second); tot[g_ev[d][i].first] += m2; all += m2; }
                printf("  profile GPU%d (non-graph, %.2f ms):", d, all);
                for (auto& kv : tot) printf("  %s %.2f", kv.first.c_str(), kv.second);
                printf("\n");
                g_ev[d].clear();
            }
            g_prof = false;
        }
    }
    return 0;
}
#endif // PE_NO_MAIN
