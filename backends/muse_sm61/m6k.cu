/* SPDX-License-Identifier: MPL-2.0 */ // m6k.cu — tenseries, mode B (sm_61: P6000 / P40), one GPU, Muse Glimmer.
// Weights: lossless per-type repack (pgb layout) decoded to int8 and multiplied with DP4A (decode GEMV: int16 activations
// split in hi/lo bytes) or DP2A (prefill GEMM: plain int16 activations); integer sums exact, one float scale per 32
// activations. Attention, norms, sampling helpers, KV handling and the server API are shared with the mode-A engine
// (engine/src/ops.cu, prefill.cu, server.cpp). Implements engine_api.h.
// usage (test): m6k MODEL REFDIR     env: CTX (per slot), PREFILL=1, PD=1, POSTEST=1, PFSWEEP=1
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "types_b.cuh"
#include "pgb.cuh"
#include "gemvn.cuh"
#include "gemm.cuh"
#include "../../common/gguf.hpp"
#include "ggml.h"
#include "../../common/qmat.cuh"
#include "../../common/ops.cuh"
#include "../../common/prefill.cuh"
#include "../../common/engine_api.h"
#define MH_LAYOUT 1
#include "../../common/mhead.cuh"
#include "../../common/tiermem.hpp"
#include "../../common/kvstage.hpp"
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "CU %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
using eng::ActIn;
static constexpr int MAXS = 4;      // most decode slots
static int g_slots = MAXS;          // agent slots in use (env PE_SLOTS, 1-4): each one costs card memory for its sliding-window rings
static constexpr int TOPK = 256;    // candidates per slot for sampling
static bool g_ckram = false; static size_t g_card = 0;   // restore points in RAM; size of the card
static int PT = 1024;               // prefill batch (env PE_PF_BATCH; 512 on cards below 14 GB)

// ---------------------------------------------------------------- packed matrices
struct QB { uint32_t type = 0; int K = 0, N = 0, F = 1; uint8_t* w = nullptr; size_t bytes = 0; };
static std::map<uint32_t, uint4*> g_tab;
static std::mutex g_tab_mu;
static int g_nsm = 0;
static bool g_to_host = false; static tier::Arena g_wmem, g_rmem;   // weights; rings
static size_t packed_bytes(uint32_t type, int K, int N) { size_t b = 0; const int F = pgb::fold_of(K); pgb::visit(type, [&](auto tr) { typedef decltype(tr) T; b = pgb::Lay<T>::mat_bytes(N / (pgb::R * F), K / 32 * F); }); return b; }
static QB upload(uint32_t type, const uint8_t* src, int K, int N, int nth) {
    QB m; m.type = type; m.K = K; m.N = N; m.F = pgb::fold_of(K);
    const bool ok = pgb::visit(type, [&](auto tr) {
        typedef decltype(tr) T;
        if (K % T::BW || N % (pgb::R * m.F)) throw std::runtime_error("upload: shape");
        const int ng = N / (pgb::R * m.F), vsb = K / 32 * m.F;
        m.bytes = pgb::Lay<T>::mat_bytes(ng, vsb);
        std::vector<uint8_t> dst(m.bytes);
        std::vector<std::thread> th; const int per = (ng + nth - 1) / nth;
        for (int i = 0; i < nth; i++) { const int g0 = i * per, g1 = std::min(ng, g0 + per); if (g0 >= g1) break; th.emplace_back([&, g0, g1] { pgb::repack<T>(src, K, N, dst.data(), g0, g1); }); }
        for (auto& t : th) t.join();
        if (g_to_host) { void *hp, *d; CK(cudaHostAlloc(&hp, m.bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined)); memcpy(hp, dst.data(), m.bytes); CK(cudaHostGetDevicePointer(&d, hp, 0)); m.w = (uint8_t*)d; }   // layer in RAM, read over PCIe
        else { m.w = (uint8_t*)g_wmem.get(m.bytes); CK(cudaMemcpy(m.w, dst.data(), m.bytes, cudaMemcpyHostToDevice)); }
        std::lock_guard<std::mutex> lk(g_tab_mu);
        if (!g_tab.count(type)) { std::vector<uint8_t> t(std::max(16, T::TAB)); T::table(t.data()); uint4* d; CK(cudaMalloc(&d, t.size())); CK(cudaMemcpy(d, t.data(), t.size(), cudaMemcpyHostToDevice)); g_tab[type] = d; }
    });
    if (!ok) throw std::runtime_error("unsupported type " + std::to_string(type));
    return m;
}
// y[c*N + n] = W x_c, c < nc (activations: hi/lo split format)
static void gemv(const QB& m, const ActIn& a, int nc, float* y, cudaStream_t st) {
    pgb::visit(m.type, [&](auto tr) {
        typedef decltype(tr) T;
        const int need = (m.N / (pgb::R * m.F) + 3) / 4;
        if (nc == 1) {
            static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, pgb::k_gemv<T, 128>, 128, 0));
            pgb::launch_gemv<T, 128>(std::min(need, occ * g_nsm), st, m.w, 0, nullptr, 1, a.bq, a.bs, 0, g_tab[m.type], y, m.K, m.N, 1);
        } else {
            pgb::Cols c; for (int i = 0; i < 4; i++) c.p[i] = y + (size_t)std::min(i, nc - 1) * m.N;
            auto go = [&](auto nct) { constexpr int NC = decltype(nct)::value;
                static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, pgb::k_gemvn<T, NC>, 128, 0));
                pgb::k_gemvn<T, NC><<<std::min(need, occ * g_nsm), 128, 0, st>>>(m.w, a.bq, a.bs, g_tab[m.type], c, m.K, m.N, m.F, 1); };
            if (nc == 2) go(std::integral_constant<int, 2>()); else if (nc == 3) go(std::integral_constant<int, 3>()); else go(std::integral_constant<int, 4>());
        }
    });
}
// prefill: y[t*N + n] = W x_t for T tokens (activations: plain int16 format); items = token tiles on the device
struct Items { int4* d64 = nullptr; int4* d32 = nullptr; int n64 = 0, n32 = 0; };
static void gemm(const QB& m, const ActIn& a, const Items& it, float* y, cudaStream_t st) {
    pgb::visit(m.type, [&](auto tr) {
        typedef decltype(tr) T;
        const int rt = (m.N + pgb::GR - 1) / pgb::GR;
        if (a.bfmt == 3) {   // 8-bit activations (option PE_ACT8)
            if constexpr (T::TAB > 8192) pgb::k_gemm<T, false, 32><<<it.n32 * rt, 128, 0, st>>>(m.w, 0, it.d32, rt, nullptr, a.bq, a.bs, g_tab[m.type], y, m.K, m.N, m.F);
            else pgb::k_gemm<T, false, 64><<<it.n64 * rt, 256, 0, st>>>(m.w, 0, it.d64, rt, nullptr, a.bq, a.bs, g_tab[m.type], y, m.K, m.N, m.F);
        } else if constexpr (T::TAB > 8192) pgb::k_gemm<T, true, 32><<<it.n32 * rt, 128, 0, st>>>(m.w, 0, it.d32, rt, nullptr, a.bq, a.bs, g_tab[m.type], y, m.K, m.N, m.F);
        else pgb::k_gemm<T, true, 64><<<it.n64 * rt, 256, 0, st>>>(m.w, 0, it.d64, rt, nullptr, a.bq, a.bs, g_tab[m.type], y, m.K, m.N, m.F);
    });
}
static ActIn act_alloc(int K, int ncol, int fmt) {
    ActIn a{}; a.K = K; a.nc = 0; a.xh0 = nullptr; a.bfmt = fmt;
    CK(cudaMalloc(&a.bq, (size_t)K / 32 * ncol * 64)); CK(cudaMalloc(&a.bs, (size_t)K / 32 * ncol * 4));
    return a;
}
static ActIn col(const ActIn& a, int c) { ActIn v = a; v.bq = a.bq + (size_t)c * a.K / 8; v.bs = a.bs + (size_t)c * a.K / 32; return v; }

// ---------------------------------------------------------------- model
struct Layer {
    QB q, gate, kv, o, up, fgate, down;
    float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    __half *kc[MAXS], *vc[MAXS], *ck_k[MAXS], *ck_v[MAXS]; int nslots; bool swa;
    __half **d_kc, **d_vc;
};
struct Hp { int n_layer, E, F, H, HK, hd, V, n_swa; float eps, base, lscale, cap; std::vector<double> pat; };
static Hp g_h;
static std::vector<Layer> g_L;
static void* g_emb = nullptr; static const void* g_emb_h = nullptr; static float* g_out_norm = nullptr; static QB g_out;
static cudaStream_t g_st;
static int g_nctx = 0;
// decode work (MAXS columns)
static float *g_x, *g_q, *g_g, *g_kv, *g_att, *g_o, *g_u, *g_fg, *g_d, *g_logits, *g_pm, *g_pl, *g_pacc, *g_tkv; static int* g_tki;
static ActIn g_ae, g_aq, g_aff; static int* g_tp; static unsigned* g_counter;
static __half** g_kvtab; static std::vector<__half*> g_kvtab_h;
// prefill work (PT tokens)
static float *p_x, *p_q, *p_g, *p_kv, *p_att, *p_o, *p_u, *p_fg, *p_d; static int* p_tp;
static ActIn p_ae, p_aq, p_aff; static Items g_items;
static void* g_ascr = nullptr; static size_t g_ascr_bytes = 0;   // prefill attention scratch (env PE_ATTN_SCRATCH_MB, default 384)
static int g_items_T = -1;
static int swa_ring(int n_swa, int n_ctx) { return std::min(n_swa + PT, n_ctx); }
// paged KV pool (global layers), as in the mode-A engine: contiguous virtual range per slot, 2 MB pages mapped on demand
static kvp::Pager g_pg; static kvp::Stage g_stage; static int g_layers_ram = 0;

static float* up_f32(const gguf::Tensor& t) { size_t n = 1; for (int i = 0; i < t.ndim; i++) n *= t.ne[i]; float* p = (float*)g_wmem.get(n * 4); CK(cudaMemcpy(p, t.data, n * 4, cudaMemcpyHostToDevice)); return p; }
static float* fbuf(size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); return p; }

static void alloc_work() {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd, HK = h.HK * h.hd, F = h.F;
    // decode buffers
    g_x = fbuf((size_t)MAXS * E); g_q = fbuf((size_t)MAXS * HQ); g_g = fbuf((size_t)MAXS * HQ); g_kv = fbuf((size_t)MAXS * 2 * HK); g_att = fbuf((size_t)MAXS * HQ);
    g_o = fbuf((size_t)MAXS * E); g_u = fbuf((size_t)MAXS * F); g_fg = fbuf((size_t)MAXS * F); g_d = fbuf((size_t)MAXS * E); g_logits = fbuf((size_t)MAXS * h.V);
    g_pm = fbuf((size_t)MAXS * h.H * 256); g_pl = fbuf((size_t)MAXS * h.H * 256); g_pacc = fbuf((size_t)MAXS * h.H * 256 * 128);
    g_tkv = fbuf((size_t)MAXS * TOPK); CK(cudaMalloc(&g_tki, (size_t)MAXS * TOPK * 4));
    g_ae = act_alloc(E, MAXS, 1); g_aq = act_alloc(HQ, MAXS, 1); g_aff = act_alloc(F, MAXS, 1);
    CK(cudaMalloc(&g_tp, 8 * MAXS)); CK(cudaMalloc(&g_counter, 4 * MAXS)); CK(cudaMemset(g_counter, 0, 4 * MAXS));
    // prefill buffers
    p_x = fbuf((size_t)PT * E);
    // prefill activations: int16 (default) or int8 (env PE_ACT8=1: llama.cpp-like q8_1 precision, ~40% faster GEMMs)
    const int pf = getenv("PE_ACT8") && atoi(getenv("PE_ACT8")) ? 3 : 2;
    p_ae = act_alloc(E, PT, pf); p_aq = act_alloc(HQ, PT, pf); p_aff = act_alloc(F, PT, pf);
    CK(cudaMalloc(&p_tp, 8 * PT));
    g_ascr_bytes = (size_t)(getenv("PE_ATTN_SCRATCH_MB") ? atoi(getenv("PE_ATTN_SCRATCH_MB")) : g_card < 14e9 ? std::min<size_t>(128, 64 + (size_t)g_nctx * 900 / 1048576) : 384) << 20;   // longer contexts than fit there: attn_prefill_gemm32 takes the keys chunk by chunk
    {   // one stream runs the steps of a layer in order, and each step's results are used up before the next one writes: [q g kv att + attention scratch], [o], [u fg], [d] lie on top of each other
        const size_t al = 64, T = PT, q = (T * HQ + al - 1) / al * al, k = (T * 2 * HK + al - 1) / al * al, u = (T * F + al - 1) / al * al, scr = (g_ascr_bytes + 3) / 4;
        float* b = fbuf(std::max({3 * q + k + scr, 2 * u, T * E})); p_q = b; p_g = b + q; p_att = b + 2 * q; p_kv = b + 3 * q; g_ascr = b + 3 * q + k; p_o = p_d = b; p_u = b; p_fg = b + u; }
    CK(cudaMalloc(&g_items.d64, (PT / 32 + 1) * sizeof(int4))); CK(cudaMalloc(&g_items.d32, (PT / 32 + 1) * sizeof(int4)));
}
static bool load(const gguf::File& f, int n_ctx, int pool_tokens, int nth) {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd, HK = h.HK * h.hd, F = h.F;
    int dev; CK(cudaGetDevice(&dev)); alloc_work(); int ngl = 0;
    for (int il = 0; il < h.n_layer; il++) { Layer l{}; l.swa = il < (int)h.pat.size() && h.pat[il] != 0; l.nslots = l.swa ? swa_ring(h.n_swa, n_ctx) : n_ctx; ngl += !l.swa;   // rings of the sliding-window layers
        g_L.push_back(l); }
    const size_t gran = kvp::granularity(dev), row = (size_t)HK * 2, keep = tier::keep_bytes(); const int ptok = (int)(gran / row);
    {   std::vector<size_t> lb(h.n_layer); for (int il = 0; il < h.n_layer; il++) for (const char* n : {"attn_q", "attn_gate", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_gate", "ffn_down"}) { const auto& t = f.tensor("blk." + std::to_string(il) + "." + n + ".weight"); lb[il] += tier::Arena::up(packed_bytes(t.type, t.ne[0], t.ne[1])); }
        const size_t rest = packed_bytes(f.tensor("output.weight").type, E, h.V) + ((size_t)h.n_layer * (4 * E + 2 * h.hd) + E) * 4 + (size_t)h.n_layer * 6 * 256 + 4096; size_t all = rest, ring = 0; for (auto b : lb) all += b;
        const bool ckcard = !g_ckram && !getenv("NO_CKPT"); for (auto& l : g_L) if (l.swa) ring += tier::Arena::up((size_t)l.nslots * HK * 2) * (ckcard ? 4 : 2);
        g_slots = tier::plan_slots(MAXS, ring, all, gran * 2 * ngl, keep);
        if ((g_layers_ram = tier::plan_layers(lb, rest + g_slots * ring, gran * 2 * ngl, ptok, pool_tokens, keep)) < 0) return false;
        for (int i = 0; i < g_layers_ram; i++) all -= lb[h.n_layer - 1 - i]; g_wmem.init(all); g_rmem.init(g_slots * ring);
        for (auto& l : g_L) if (l.swa) for (int c = 0; c < g_slots; c++) for (__half** p : {&l.kc[c], &l.vc[c], &l.ck_k[c], &l.ck_v[c]}) { const bool ck = p == &l.ck_k[c] || p == &l.ck_v[c]; if (ck && getenv("NO_CKPT")) continue; const size_t n = (size_t)l.nslots * HK * 2; *p = (__half*)(ck && g_ckram ? tier::ckpt_alloc(n, true) : g_rmem.get(n)); } }
    g_out_norm = up_f32(f.tensor("output_norm.weight"));
    g_out = upload(f.tensor("output.weight").type, f.tensor("output.weight").data, E, h.V, nth);
    for (int il = 0; il < h.n_layer; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        auto T = [&](const char* n) -> const gguf::Tensor& { return f.tensor(b + n); };
        Layer& l = g_L[il]; g_to_host = il >= h.n_layer - g_layers_ram;
        l.q = upload(T("attn_q.weight").type, T("attn_q.weight").data, E, HQ, nth);
        l.gate = upload(T("attn_gate.weight").type, T("attn_gate.weight").data, E, HQ, nth);
        {
            const auto& tk = T("attn_k.weight"); const auto& tv = T("attn_v.weight");
            if (tk.type != tv.type) throw std::runtime_error("k/v types differ");
            const size_t rb = ggml_row_size((ggml_type)tk.type, E);
            std::vector<uint8_t> tmp(2 * HK * rb); memcpy(tmp.data(), tk.data, HK * rb); memcpy(tmp.data() + HK * rb, tv.data, HK * rb);
            l.kv = upload(tk.type, tmp.data(), E, 2 * HK, nth);
        }
        l.o = upload(T("attn_output.weight").type, T("attn_output.weight").data, HQ, E, nth);
        l.up = upload(T("ffn_up.weight").type, T("ffn_up.weight").data, E, F, nth);
        l.fgate = upload(T("ffn_gate.weight").type, T("ffn_gate.weight").data, E, F, nth);
        l.down = upload(T("ffn_down.weight").type, T("ffn_down.weight").data, F, E, nth); g_to_host = false;
        l.attn_norm = up_f32(T("attn_norm.weight")); l.post_attn_norm = up_f32(T("post_attention_norm.weight"));
        l.ffn_norm = up_f32(T("ffn_norm.weight")); l.post_ffn_norm = up_f32(T("post_ffw_norm.weight"));
        l.q_norm = up_f32(T("attn_q_norm.weight")); l.k_norm = up_f32(T("attn_k_norm.weight"));
        if (il % 13 == 12) fprintf(stderr, "  loaded %d layers\n", il + 1);
    }
    std::vector<kvp::Pager::Arr> arr;
    for (auto& l : g_L) if (!l.swa) for (int kv = 0; kv < 2; kv++) { kvp::Pager::Arr a{dev, {}}; for (int c = 0; c < MAXS; c++) { CUdeviceptr p; DK(cuMemAddressReserve(&p, kvp::Pager::vbytes(n_ctx, row, gran), gran, 0, 0)); a.va.push_back(p); (kv ? l.vc : l.kc)[c] = (__half*)p; } arr.push_back(a); }
    int pages = 0; if (!tier::make_pager(g_pg, gran, ptok, MAXS, n_ctx, arr, pool_tokens, {dev}, {keep}, &pages) || g_pg.pool_tokens() < PT) return false;
    std::vector<bool> gl; for (auto& l : g_L) gl.push_back(!l.swa); g_stage.init(g_pg, pages, gl, MAXS);
    CK(cudaMalloc(&g_kvtab, (size_t)h.n_layer * 2 * MAXS * sizeof(void*)));
    g_kvtab_h.resize((size_t)h.n_layer * 2 * MAXS);
    for (int il = 0; il < h.n_layer; il++) {
        Layer& l = g_L[il];
        for (int c = 0; c < MAXS; c++) { g_kvtab_h[(il * 2) * MAXS + c] = l.kc[c]; g_kvtab_h[(il * 2 + 1) * MAXS + c] = l.vc[c]; }
        l.d_kc = g_kvtab + (il * 2) * MAXS; l.d_vc = g_kvtab + (il * 2 + 1) * MAXS;
    }
    CK(cudaMemcpy(g_kvtab, g_kvtab_h.data(), g_kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice));
    return true;
}

// ---------------------------------------------------------------- decode
static int g_split_swa = 1, g_split_glob = 1;
// optional per-stage profile (non-graph runs): events summed per label
static bool g_prof = false; static std::vector<std::pair<std::string, cudaEvent_t>> g_ev;
static void P(const char* label) { if (!g_prof) return; cudaEvent_t e; CK(cudaEventCreate(&e)); CK(cudaEventRecord(e, g_st)); g_ev.push_back({label, e}); }
static void decode_step(int nc) {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd, HK = h.HK * h.hd; cudaStream_t st = g_st;
    P("start"); g_stage.begin(0, st);
    eng::embed_norm(g_emb, g_tp, E, h.eps, g_x, st, nc);
    eng::act_fused(eng::ACT_NORM, E, g_x, 1, nullptr, 0, g_L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, g_ae, st, nullptr, 0, nc);
    P("embed+norm");
    for (int il = 0; il < h.n_layer; il++) {
        Layer& l = g_L[il];
        gemv(l.q, g_ae, nc, g_q, st); P("gemv q"); gemv(l.gate, g_ae, nc, g_g, st); P("gemv gate"); gemv(l.kv, g_ae, nc, g_kv, st); P("gemv kv");
        const int nsplit = l.swa ? g_split_swa : g_split_glob;
        g_stage.before(0, il, st);
        if (nsplit > 1)
            eng::attention_split(g_q, g_kv, l.q_norm, l.k_norm, h.H, h.HK, h.eps, g_tp, h.base, l.swa, l.d_kc, l.d_vc, l.nslots,
                                 l.swa ? h.n_swa : 0, 1.f / sqrtf((float)h.hd), g_att, g_g, g_aq, nc, nsplit, g_pm, g_pl, g_pacc, g_counter, st, g_stage.table<__half>(0, il, 0), g_stage.table<__half>(0, il, 1));
        else if (!eng::attention_fused(g_q, g_kv, g_kv + HK, l.q_norm, l.k_norm, h.H, h.HK, h.eps, g_tp, h.base, l.swa, l.kc[0], l.vc[0], l.nslots,
                                       l.swa ? h.n_swa : 0, 1.f / sqrtf((float)h.hd), g_att, g_g, g_aq, g_counter, st, nc, 2 * HK, l.d_kc, l.d_vc))
            throw std::runtime_error("attention_fused shape");
        g_stage.after(0, il, st); P("attention");
        gemv(l.o, g_aq, nc, g_o, st); P("gemv o");
        eng::act_fused(eng::ACT_POSTNORM, E, g_o, 1, g_x, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, g_x, nullptr, g_ae, st, nullptr, 0, nc); P("act");
        gemv(l.up, g_ae, nc, g_u, st); P("gemv up"); gemv(l.fgate, g_ae, nc, g_fg, st); P("gemv fgate");
        eng::act_fused(eng::ACT_SWIGLU, h.F, g_fg, 1, g_u, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, g_aff, st, nullptr, 0, nc); P("act");
        gemv(l.down, g_aff, nc, g_d, st); P("gemv down");
        const float* wn = il + 1 < h.n_layer ? g_L[il + 1].attn_norm : g_out_norm;
        eng::act_fused(eng::ACT_POSTNORM, E, g_d, 1, g_x, 1, wn, h.eps, l.post_ffn_norm, 1e-8f, g_x, nullptr, g_ae, st, nullptr, 0, nc); P("act");
    }
    gemv(g_out, g_ae, nc, g_logits, st); P("gemv lm_head");
    eng::logits_final(g_logits, nc * h.V, h.lscale, h.cap, st);
    eng::topk(g_logits, h.V, nc, TOPK, 0, g_tkv, g_tki, st); P("logits+topk");
}

// ---------------------------------------------------------------- prefill
static void set_items(int T) {
    if (T == g_items_T) return;
    std::vector<int4> a, b; for (int t = 0; t < T; t += 64) a.push_back(make_int4(0, t, std::min(64, T - t), 0)); for (int t = 0; t < T; t += 32) b.push_back(make_int4(0, t, std::min(32, T - t), 0));
    CK(cudaMemcpyAsync(g_items.d64, a.data(), a.size() * sizeof(int4), cudaMemcpyHostToDevice, g_st)); CK(cudaMemcpyAsync(g_items.d32, b.data(), b.size() * sizeof(int4), cudaMemcpyHostToDevice, g_st));
    g_items.n64 = (int)a.size(); g_items.n32 = (int)b.size(); g_items_T = T;
}
// tokens (or embeddings) at positions p0..p0+T-1 of `slot`; logits of the last one -> g_logits row `slot`
static void prefill(const int* toks, int T, int p0, int slot, const float* embd = nullptr) {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd, HK = h.HK * h.hd; cudaStream_t st = g_st;
    std::vector<int> tp(2 * T); for (int t = 0; t < T; t++) { tp[2 * t] = toks ? toks[t] : 0; tp[2 * t + 1] = p0 + t; }
    CK(cudaMemcpyAsync(p_tp, tp.data(), 8 * T, cudaMemcpyHostToDevice, st));
    if (embd) { CK(cudaMemcpyAsync(p_x, embd, (size_t)T * E * 4, cudaMemcpyHostToDevice, st)); eng::norm_rows(p_x, E, h.eps, T, st); }
    else eng::embed_norm(g_emb, p_tp, E, h.eps, p_x, st, T);
    set_items(T);
    eng::act_fused(eng::ACT_NORM, E, p_x, 1, nullptr, 0, g_L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, p_ae, st, nullptr, 0, T);
    for (int il = 0; il < h.n_layer; il++) {
        Layer& l = g_L[il];
        gemm(l.q, p_ae, g_items, p_q, st); gemm(l.gate, p_ae, g_items, p_g, st); gemm(l.kv, p_ae, g_items, p_kv, st);
        eng::qk_prefill(p_q, p_kv, h.H, h.HK, T, l.q_norm, l.k_norm, h.eps, p0, h.base, l.swa, l.kc[slot], l.vc[slot], l.nslots, st);
        static const bool tiled = getenv("PF_ATTN_TILED") != nullptr;   // fp32 tiled kernel instead of the GEMM attention
        if (tiled || T < 16) eng::attn_prefill2(p_q, l.kc[slot], l.vc[slot], h.H, h.HK, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), p_att, st);
        else eng::attn_prefill_gemm32(p_q, l.kc[slot], l.vc[slot], h.H, h.HK, T, p0, l.swa ? h.n_swa : 0, l.nslots, 1.f / sqrtf((float)h.hd), p_att, g_ascr, g_ascr_bytes, st);
        eng::act_fused(eng::ACT_GATE, HQ, p_att, 1, p_g, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, p_aq, st, nullptr, 0, T);
        gemm(l.o, p_aq, g_items, p_o, st);
        eng::act_fused(eng::ACT_POSTNORM, E, p_o, 1, p_x, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, p_x, nullptr, p_ae, st, nullptr, 0, T);
        gemm(l.up, p_ae, g_items, p_u, st); gemm(l.fgate, p_ae, g_items, p_fg, st);
        eng::act_fused(eng::ACT_SWIGLU, h.F, p_fg, 1, p_u, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, p_aff, st, nullptr, 0, T);
        gemm(l.down, p_aff, g_items, p_d, st);
        const float* wn = il + 1 < h.n_layer ? g_L[il + 1].attn_norm : g_out_norm;
        eng::act_fused(eng::ACT_POSTNORM, E, p_d, 1, p_x, 1, wn, h.eps, l.post_ffn_norm, 1e-8f, p_x, nullptr, p_ae, st, nullptr, 0, T);
    }
    // last token: output norm in the GEMV format, LM head into the slot's logits row
    ActIn a = col(g_ae, slot);
    eng::act_fused(eng::ACT_NORM, E, p_x + (size_t)(T - 1) * E, 1, nullptr, 0, g_out_norm, h.eps, nullptr, 0, nullptr, nullptr, a, st, nullptr, 0, 1);
    gemv(g_out, a, 1, g_logits + (size_t)slot * h.V, st);
    eng::logits_final(g_logits + (size_t)slot * h.V, h.V, h.lscale, h.cap, st);
}

// ======================= host API (engine_api.h) =======================
namespace pe {
static int* g_htp = nullptr; static float* g_hlog = nullptr;
static std::map<int, cudaGraphExec_t> g_graphs;
static int g_sp_swa = 8, g_sp_glob = 32, g_long_from = 0;   // 0: also the first tokens use the split attention, whose values do not depend on the other rows of the step
static bool g_built = false; bool step_built() { return g_built; }
static cudaGraphExec_t graph(int nc, int maxpos) { g_built = false;
    const int bucket = maxpos < std::min(g_long_from, 4096) ? 0 : maxpos < 8192 ? 1 : maxpos < 65536 ? 2 : 3;
    const int key = nc * 8 + bucket;
    if (g_stage.active) { if (auto e = g_stage.find(key)) return e; } else if (auto it = g_graphs.find(key); it != g_graphs.end()) return it->second;
    g_split_swa = bucket ? g_sp_swa : 1;
    g_split_glob = bucket == 0 ? 1 : bucket == 1 ? g_sp_glob : bucket == 2 ? 128 : 256;
    CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
    decode_step(nc);
    cudaGraph_t g; CK(cudaStreamEndCapture(g_st, &g));
    cudaGraphExec_t ge = g_stage.build(g); if (!ge) { g_built = true; return ge; }
    g_built = true; if (g_stage.active) g_stage.keep(key, ge); else g_graphs[key] = ge; return ge;
}
static int g_map[MAXS] = {0, 1, 2, 3};
static void set_map(int nc, const int* slots) {
    bool ch = false;
    for (int c = 0; c < nc; c++) { const int sl = slots ? slots[c] : c; if (g_map[c] != sl) { g_map[c] = sl; ch = true; } }
    if (!ch) return;
    for (int il = 0; il < g_h.n_layer; il++) for (int c = 0; c < MAXS; c++) {
        g_kvtab_h[(il * 2) * MAXS + c] = g_L[il].kc[g_map[c]]; g_kvtab_h[(il * 2 + 1) * MAXS + c] = g_L[il].vc[g_map[c]]; }
    CK(cudaMemcpyAsync(g_kvtab, g_kvtab_h.data(), g_kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice, g_st));
    CK(cudaStreamSynchronize(g_st));
}

bool init(const char* model_path, int n_ctx, int pool_tokens) {
    static gguf::File* f = new gguf::File(model_path);
    const std::string a = "muse-glimmer.";
    Hp& h = g_h;
    h.n_layer = (int)f->num(a + "block_count"); h.E = (int)f->num(a + "embedding_length"); h.F = (int)f->num(a + "feed_forward_length");
    h.H = (int)f->num(a + "attention.head_count"); h.HK = (int)f->num(a + "attention.head_count_kv"); h.hd = (int)f->num(a + "attention.key_length");
    h.eps = (float)f->num(a + "attention.layer_norm_rms_epsilon"); h.base = (float)f->num(a + "rope.freq_base");
    h.lscale = (float)f->num(a + "logit_scale"); h.cap = (float)f->num(a + "final_logit_softcapping", 0.0);
    h.n_swa = (int)f->num(a + "attention.sliding_window"); h.pat = f->val(a + "attention.sliding_window_pattern").arr;
    h.V = (int)f->tensor("token_embd.weight").ne[1];
    g_nctx = n_ctx;
    { const size_t tot = tier::card_limit(); g_card = tot; g_ckram = tier::ckpt_ram(tot); PT = tier::envi("PE_PF_BATCH", tot < 14e9 ? 512 : 1024); PT = std::max(256, std::min(1024, PT / 256 * 256)); }
    if (pool_tokens <= 0) pool_tokens = MAXS * n_ctx;
    CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    {   // bf16 token embeddings in pinned mapped host memory (one row per token over PCIe)
        const auto& te = f->tensor("token_embd.weight");
        void* hp; CK(cudaHostAlloc(&hp, (size_t)h.V * h.E * 2, cudaHostAllocMapped));
        memcpy(hp, te.data, (size_t)h.V * h.E * 2); CK(cudaHostGetDevicePointer(&g_emb, hp, 0)); g_emb_h = hp;
    }
    const int nth = std::max(4u, std::thread::hardware_concurrency() - 2);
    if (!load(*f, n_ctx, pool_tokens, nth)) return false;
    f->release();
    CK(cudaMallocHost(&g_htp, 8 * MAXS)); CK(cudaMallocHost(&g_hlog, (size_t)MAXS * h.V * 4));
    for (int c = 0; c < MAXS; c++) { g_htp[2 * c] = 0; g_htp[2 * c + 1] = 0; }
    size_t fr, tot; CK(cudaMemGetInfo(&fr, &tot)); fprintf(stderr, "m6k: %.2f GB free of %.2f after load\n", fr / 1e9, tot / 1e9);
    return true;
}
TIER_KV_API(g_pg, g_h.n_layer, g_layers_ram)
int n_vocab() { return g_h.V; }
int max_slots() { return g_slots; }
int n_ctx() { return g_nctx; }
int prefill_batch() { return PT; }
int n_embd() { return g_h.E; }
int swa_window() { return g_h.n_swa; }
const double* row_cost() { static const double c[4] = {1, 1.15, 1.49, 1.88}; return c; }   // 41.0 / 47.2 / 60.7 / 76.5 ms (P6000, warm)
int swa_ring() { return ::swa_ring(g_h.n_swa, g_nctx); }
bool has_checkpoints() { return !getenv("NO_CKPT"); }
void checkpoint(int slot, bool save) {
    const size_t HK = (size_t)g_h.HK * g_h.hd;
    for (auto& l : g_L) if (l.swa && l.ck_k[slot]) { const size_t nb = (size_t)l.nslots * HK * 2;
        CK(cudaMemcpyAsync(save ? l.ck_k[slot] : l.kc[slot], save ? l.kc[slot] : l.ck_k[slot], nb, cudaMemcpyDefault, g_st));
        CK(cudaMemcpyAsync(save ? l.ck_v[slot] : l.vc[slot], save ? l.vc[slot] : l.ck_v[slot], nb, cudaMemcpyDefault, g_st)); }
    CK(cudaStreamSynchronize(g_st));
}
void kv_copy(int dst, int src, int ntok, bool from_ckpt) {
    g_pg.copy(dst, src, ntok);
    const size_t HK = (size_t)g_h.HK * g_h.hd;
    for (auto& l : g_L) {
        if (l.swa) { const size_t nb = (size_t)l.nslots * HK * 2;
            CK(cudaMemcpyAsync(l.kc[dst], from_ckpt ? l.ck_k[src] : l.kc[src], nb, cudaMemcpyDefault, g_st));
            CK(cudaMemcpyAsync(l.vc[dst], from_ckpt ? l.ck_v[src] : l.vc[src], nb, cudaMemcpyDefault, g_st)); }
    }
    CK(cudaStreamSynchronize(g_st));
}
static void finish_logits(int row, float* out) { CK(cudaMemcpyAsync(g_hlog, g_logits + (size_t)row * g_h.V, (size_t)g_h.V * 4, cudaMemcpyDeviceToHost, g_st)); CK(cudaStreamSynchronize(g_st)); memcpy(out, g_hlog, (size_t)g_h.V * 4); }
void prefill(int slot, const int* toks, int n, int p0, float* logits_out) { ::prefill(toks, n, p0, slot); finish_logits(slot, logits_out); }
void prefill_nolog(int slot, const int* toks, int n, int p0) { ::prefill(toks, n, p0, slot); CK(cudaStreamSynchronize(g_st)); }
void prefill_embd(int slot, const float* embd, int n, int p0) { ::prefill(nullptr, n, p0, slot, embd); CK(cudaStreamSynchronize(g_st)); }
void fetch_logits(int row, float* out) { finish_logits(row, out); }
int topk_count() { return TOPK; }
static void run_step(int nc, const int* slots, const int* toks, const int* pos) {
    set_map(nc, slots);
    int maxpos = 0;
    for (int c = 0; c < MAXS; c++) { g_htp[2 * c] = c < nc ? toks[c] : 0; g_htp[2 * c + 1] = c < nc ? pos[c] : 0; if (c < nc) maxpos = std::max(maxpos, pos[c]); }
    CK(cudaMemcpyAsync(g_tp, g_htp, 8 * MAXS, cudaMemcpyHostToDevice, g_st));
    if (maxpos >= g_long_from) g_stage.prepare(nc, g_map, pos); else g_stage.active = false;
    if (const auto ge = graph(nc, maxpos)) CK(cudaGraphLaunch(ge, g_st)); else decode_step(nc);   // null: no memory for the graph
}
void decode(int nc, const int* toks, const int* pos, float* logits_out) {
    if (nc > g_slots) throw std::runtime_error("decode: more columns than agent slots");   // slots above g_slots have no rings (null in g_kvtab); all kernels run over columns < nc only
    run_step(nc, nullptr, toks, pos);
    CK(cudaMemcpyAsync(g_hlog, g_logits, (size_t)nc * g_h.V * 4, cudaMemcpyDeviceToHost, g_st)); CK(cudaStreamSynchronize(g_st));
    memcpy(logits_out, g_hlog, (size_t)nc * g_h.V * 4);
}
// ---- trained draft head: h = residual stream after the last layer, which every card has complete
static std::unique_ptr<mhead::Drafter> g_dh; static int g_hpre = 0;   // > 0: the last run was a prompt batch of this many tokens
bool draft_init(const char* dir) try { std::vector<mhead::Card> c; if (g_out.type != 23) throw std::runtime_error("output.weight is not IQ4_XS"); c.push_back({0, g_st, g_out.w, 0, g_h.V, g_out_norm}); g_dh.reset(new mhead::Drafter(dir, g_h.E, g_h.V, (const uint16_t*)g_emb_h, c)); fprintf(stderr, "draft head: rank %d, %zu table entries\n", g_dh->H.r, g_dh->H.ent.size() / 2); return true; } catch (const std::exception& e) { fprintf(stderr, "draft head: off, %s\n", e.what()); return false; }
bool draft_head() { return (bool)g_dh; }
int draft_next(int row, int x1, float* margin, const int* more, int n_more) { const float* h[1] = {g_hpre ? p_x + (size_t)(g_hpre - 1) * g_h.E : g_x + (size_t)row * g_h.E}; return g_dh->draft(h, x1, margin, more, n_more); }
void draft_hidden(int row, float* h) { CK(cudaMemcpy(h, g_hpre ? p_x + (size_t)(g_hpre - 1) * g_h.E : g_x + (size_t)row * g_h.E, (size_t)g_h.E * 4, cudaMemcpyDeviceToHost)); }
int draft_scores(const int** c, const float** s) { *c = g_dh->c.data(); *s = g_dh->score.data(); return (int)g_dh->c.size(); }
void decode_topk(int nc, const int* slots, const int* toks, const int* pos, float* vals_out, int* toks_out) {
    g_hpre = 0;
    for (int c = 0; c < nc; c++) if (nc > g_slots || slots[c] >= g_slots) throw std::runtime_error("decode: no such agent slot");
    run_step(nc, slots, toks, pos);
    CK(cudaMemcpyAsync(vals_out, g_tkv, (size_t)nc * TOPK * 4, cudaMemcpyDeviceToHost, g_st));
    CK(cudaMemcpyAsync(toks_out, g_tki, (size_t)nc * TOPK * 4, cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
}
void prefill_topk(int slot, const int* toks, int n, int p0, float* vals_out, int* toks_out) {
    g_hpre = n;
    ::prefill(toks, n, p0, slot);
    eng::topk(g_logits + (size_t)slot * g_h.V, g_h.V, 1, TOPK, 0, g_tkv, g_tki, g_st);
    CK(cudaMemcpyAsync(vals_out, g_tkv, TOPK * 4, cudaMemcpyDeviceToHost, g_st)); CK(cudaMemcpyAsync(toks_out, g_tki, TOPK * 4, cudaMemcpyDeviceToHost, g_st));
    CK(cudaStreamSynchronize(g_st));
}
} // namespace pe

#ifndef PE_NO_MAIN
#include "../../common/muse_kvtest.hpp"
static std::vector<float> readf(const std::string& fn) { FILE* f = fopen(fn.c_str(), "rb"); if (!f) return {}; fseek(f, 0, SEEK_END); const long n = ftell(f) / 4; fseek(f, 0, SEEK_SET); std::vector<float> v(n); if (fread(v.data(), 4, n, f) != (size_t)n) v.clear(); fclose(f); return v; }
int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: m6k MODEL REFDIR\n"); return 1; }
    if (getenv("KVTEST")) return kvtest(argc, argv, g_pg);
    const std::string ref = argv[2];
    const int ctx = getenv("CTX") ? atoi(getenv("CTX")) : 8192;
    auto t0 = std::chrono::steady_clock::now();
    if (!pe::init(argv[1], ctx, getenv("NEAREND") ? ctx : 0)) return 1;
    fprintf(stderr, "load %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::vector<int> toks;
    { FILE* tf = fopen((ref + "/tokens.bin").c_str(), "rb"); int n = 0; if (!tf || fread(&n, 4, 1, tf) != 1) return 1; toks.resize(n); if (fread(toks.data(), 4, n, tf) != (size_t)n) return 1; fclose(tf); }
    if (getenv("NEAREND")) {   // one batch at the end of the context over synthetic KV (random fp16, same in every run). SAVE / GOLD: file with the logits
        pe::kv_use(0, 2); const int p0 = ctx - PT; if (!pe::kv_ensure(0, ctx)) { printf("KV pool too small\n"); return 1; }
        std::vector<uint16_t> r(9 << 20); uint32_t x = 12345; for (auto& v : r) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; v = (uint16_t)((x & 0x83ff) | ((13 + (x >> 14 & 1)) << 10)); }   // +-0.25 .. 1
        for (int il = 0; il < g_h.n_layer; il++) for (int k = 0; k < 2; k++) { Layer& l = g_L[il]; const size_t tot = (size_t)std::min(l.nslots, ctx) * g_h.HK * 2, st = 2 << 20; char* d = (char*)(k ? l.vc[0] : l.kc[0]);
            for (size_t o = 0, i = 0; o < tot; o += st, i++) CK(cudaMemcpy(d + o, r.data() + (il * 7919 + k * 104729 + i * 1299709) % (8 << 20), std::min(st, tot - o), cudaMemcpyDefault)); }
        std::vector<int> tk(PT); for (int i = 0; i < PT; i++) tk[i] = toks[i % toks.size()]; std::vector<float> a(g_h.V);
        try { for (int k = 0; k < 2; k++) { const auto t = std::chrono::steady_clock::now(); pe::prefill(0, tk.data(), PT, p0, a.data());   // twice: the second run reads the same keys, so the bits must repeat
                printf("batch of %d at %d of %d, scratch %zu MB, pages %d card %d RAM: %.2f s\n", PT, p0, ctx, g_ascr_bytes >> 20, (int)g_pg.n_v[0], (int)g_pg.n_r[0], std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count()); } }
        catch (const std::exception& e) { printf("FAILED: %s\n", e.what()); return 1; }
        bool fin = true; for (float v : a) fin &= std::isfinite(v); printf("logits finite: %d\n", fin);
        if (const char* f = getenv("SAVE")) { FILE* o = fopen(f, "wb"); if (!o || fwrite(a.data(), 4, a.size(), o) != a.size()) return 1; fclose(o); }
        if (const char* f = getenv("GOLD")) { const auto g = readf(f); if (g.size() != a.size()) { printf("no reference\n"); return 1; } double d = 0, aa = 0, gg = 0, mx = 0; for (size_t i = 0; i < a.size(); i++) { d += (double)a[i] * g[i]; aa += (double)a[i] * a[i]; gg += (double)g[i] * g[i]; mx = std::max(mx, (double)fabsf(a[i] - g[i])); }
            printf("against the large scratch: %s, cos %.8f, largest difference %.3g\n", memcmp(a.data(), g.data(), a.size() * 4) ? "DIFFERENT" : "bit-identical", d / sqrt(aa * gg), mx); }
        return fin ? 0 : 1; }
    pe::kv_use(0, 2); for (int c = 0; c < MAXS; c++) if (!pe::kv_ensure(c, c ? 1024 : ctx)) { fprintf(stderr, "KV pool too small for the test\n"); return 1; }
    const auto rl = readf(ref + "/logits.bin"); const int V = g_h.V, n = (int)toks.size();
    auto compare = [&](const std::vector<float>& lg) {
        double dot = 0, a2 = 0, b2 = 0, e2 = 0; int am = 0, bm = 0;
        for (int i = 0; i < V; i++) { dot += (double)lg[i] * rl[i]; a2 += (double)lg[i] * lg[i]; b2 += (double)rl[i] * rl[i]; e2 += (double)(lg[i] - rl[i]) * (lg[i] - rl[i]); if (lg[i] > lg[am]) am = i; if (rl[i] > rl[bm]) bm = i; }
        printf("cos %.6f rel.err %.2e argmax %d (ref %d)", dot / sqrt(a2 * b2), sqrt(e2 / b2), am, bm);
    };
    std::vector<float> lg((size_t)MAXS * V);
    if (getenv("PREFILL")) {
        for (int rep = 0; rep < 2; rep++) {
            auto a = std::chrono::steady_clock::now();
            for (int b = 0; b < n; b += PT) { const int T = std::min(PT, n - b); if (b + T < n) pe::prefill_nolog(0, toks.data() + b, T, b); else pe::prefill(0, toks.data() + b, T, b, lg.data()); }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
            printf("prefill %d tokens: %.1f ms = %.1f tok/s  ", n, s * 1e3, n / s); if (rl.size() == (size_t)V) compare(lg); printf("\n");
        }
        return 0;
    }
    if (getenv("PROFILE")) {   // per-stage decode profile (non-graph) at position POS
        const int pos = getenv("POS") ? atoi(getenv("POS")) : 100;
        for (int nc : {1, g_slots}) {
            const int bucket = pos < 256 ? 0 : pos < 8192 ? 1 : pos < 65536 ? 2 : 3;
            g_split_swa = bucket ? 8 : 1; g_split_glob = bucket == 0 ? 1 : bucket == 1 ? 32 : bucket == 2 ? 128 : 256;
            for (int c = 0; c < MAXS; c++) { pe::g_htp[2 * c] = toks[0]; pe::g_htp[2 * c + 1] = pos; }
            CK(cudaMemcpy(g_tp, pe::g_htp, 8 * MAXS, cudaMemcpyHostToDevice));
            decode_step(nc); CK(cudaDeviceSynchronize());
            g_prof = true; decode_step(nc); CK(cudaDeviceSynchronize()); g_prof = false;
            std::map<std::string, double> tot; double all = 0;
            for (size_t i = 1; i < g_ev.size(); i++) { float m; cudaEventElapsedTime(&m, g_ev[i - 1].second, g_ev[i].second); tot[g_ev[i].first] += m; all += m; }
            g_ev.clear();
            printf("slots %d pos %d: %.2f ms (non-graph)", nc, pos, all); for (auto& kv : tot) printf("  %s %.2f", kv.first.c_str(), kv.second); printf("\n");
        }
        return 0;
    }
    if (getenv("PFSWEEP")) {   // one batch of T tokens at position P0 (timing only)
        const int p0 = getenv("P0") ? atoi(getenv("P0")) : 0; std::vector<int> tk(PT); for (int i = 0; i < PT; i++) tk[i] = toks[i % n];
        for (int T : {16, 64, 256, 1024}) { double best = 1e9;
            for (int r = 0; r < 3; r++) { auto a = std::chrono::steady_clock::now(); pe::prefill_nolog(0, tk.data(), T, p0); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count()); }
            printf("T=%4d p0=%d: %.1f ms = %.1f tok/s\n", T, p0, best * 1e3, T / best); eng::prefill_timer_report(); }
        return 0;
    }
    if (getenv("PD")) {   // prefill all but the last token, decode the last one
        for (int b = 0; b + 1 < n; b += PT) pe::prefill_nolog(0, toks.data() + b, std::min(PT, n - 1 - b), b);
        int tk = toks[n - 1], ps = n - 1; pe::decode(1, &tk, &ps, lg.data());
        printf("prefill %d + decode 1: ", n - 1); compare(lg); printf("\n"); return 0;
    }
    // token-by-token decode with nc identical slots
    for (int nc : {1, g_slots}) {
        for (int i = 0; i < n; i++) { std::vector<int> tk(nc, toks[i]), ps(nc, i); pe::decode(nc, tk.data(), ps.data(), lg.data()); }
        printf("decode %d tokens, slots %d:", n, nc);
        for (int c = 0; c < nc; c++) { std::vector<float> one(lg.begin() + (size_t)c * V, lg.begin() + (size_t)(c + 1) * V); printf(" ["); compare(one); printf("]"); }
        printf("\n");
        std::vector<int> tk(nc, toks[0]), ps(nc, n); cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        pe::decode(nc, tk.data(), ps.data(), lg.data());
        cudaEventRecord(a, g_st); for (int r = 0; r < 20; r++) { std::vector<float> v(nc * TOPK); std::vector<int> t(nc * TOPK); int sl[4] = {0, 1, 2, 3}; pe::decode_topk(nc, sl, tk.data(), ps.data(), v.data(), t.data()); } cudaEventRecord(b, g_st); CK(cudaEventSynchronize(b));
        float ms; cudaEventElapsedTime(&ms, a, b); printf("  slots %d: %.2f ms/step = %.1f tok/s total\n", nc, ms / 20, nc * 20000.f / ms);
    }
    return 0;
}
#endif
