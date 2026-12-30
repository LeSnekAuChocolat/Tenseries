/* SPDX-License-Identifier: MPL-2.0 */ // m1.cu - tenseries, Muse Glimmer on ONE sm_60 card (P100 / GP100): fp16 GEMMs and kernels of the two-card engine (common/), control flow of the
// one-card engine for sm_61. Implements engine_api.h. What does not fit on the card goes to RAM, and only that:
//   KV:     card pages first, overflow pages in pinned RAM (common/kvpager.hpp), read in place by decode and staged once per batch by prefill
//   layers: only if weights + buffers + PE_KV_MIN tokens do not fit: the last layers' matrices stay in pinned RAM and are read over PCIe
// env: see common/tiermem.hpp; PE_PF_BATCH (256 .. 1024, prompt batch)
#include "../../common/gguf.hpp"
#include "../../common/qmat.cuh"
#include "../../common/ops.cuh"
#include "../../common/prefill.cuh"
// one card: the fused prompt attention is off by default. With it, 4 requests at once and the same request alone gave other words in 1 of 4 test prompts (without it in 0 of 4). PF_ATTN_FUSED=1 switches it on
static const bool g_fused_off = (eng::pf_fused_default = false);
#include "../../common/engine_api.h"
#define MH_LAYOUT 0
#include "../../common/mhead.cuh"
#include "../../common/tiermem.hpp"
#include "../../common/kvstage.hpp"
#include "ggml.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
using namespace eng;
static constexpr int MAXS = 4, MAXR = 6, TOPK = 256;   // slots; rows per step: further ones are guesses, several rows then belong to one slot
static_assert(MAXR <= QMAT_EXACT_COLS && MAXR >= MAXS, "a step may only have as many rows as give the same bits as one row alone");
static bool g_ckram = false;   // restore points in RAM
static int PT = 1024;               // prefill batch
using tier::envi;

struct Layer {
    QMat q, gate, kv, o, up, fgate, down; float *attn_norm, *post_attn_norm, *ffn_norm, *post_ffn_norm, *q_norm, *k_norm;
    __half *kc[MAXS], *vc[MAXS], *ck_k[MAXS], *ck_v[MAXS]; int nslots; bool swa, ram; __half **d_kc, **d_vc;
};
struct Hp { int n_layer, E, F, H, HK, hd, V, n_swa; float eps, base, lscale, cap; std::vector<double> pat; };
static Hp g_h; static std::vector<Layer> g_L; static void* g_emb; static const void* g_emb_h; static float* g_out_norm; static QMat g_out;
static cudaStream_t g_st, g_side[3]; static cudaEvent_t g_fork[8], g_join[8][3]; static int g_fslot = 0, g_nctx = 0;
static float *g_x, *g_q, *g_g, *g_kv, *g_att, *g_o, *g_u, *g_fg, *g_d, *g_logits, *g_pm, *g_pl, *g_pacc, *g_tkv; static int *g_tki, *g_tp; static unsigned* g_counter;
static ActIn g_ae, g_aq, g_aff, p_ae, p_aq, p_aff; static __half** g_kvtab; static std::vector<__half*> g_kvtab_h;
static float *p_x, *p_q, *p_g, *p_kv, *p_att, *p_o, *p_u, *p_fg, *p_d; static int* p_tp; static PrefillScratch g_sc;
static kvp::Pager g_pg; static kvp::Stage g_stage; static int g_layers_ram = 0;

static float* fbuf(size_t n) { float* p; CK(cudaMalloc(&p, n * 4)); return p; }
static float* up_f32(const gguf::Tensor& t) { size_t n = 1; for (int i = 0; i < t.ndim; i++) n *= t.ne[i]; float* p = fbuf(n); CK(cudaMemcpy(p, t.data, n * 4, cudaMemcpyHostToDevice)); return p; }
static ActIn cols_from(const ActIn& in, int t0) { ActIn v = in; const size_t o = (size_t)t0 * in.K; v.xh0 = in.xh0 + o; v.xh14 = in.xh14 + o; v.xs0 = in.xs0 + t0; v.xs14 = in.xs14 + t0; v.asum = in.asum + o / 8; v.nc = 1; return v; }

static void alloc_work() {
    const Hp& h = g_h; const size_t E = h.E, F = h.F, HQ = h.H * h.hd, HK = h.HK * h.hd, S = MAXR, T = PT;
    g_x = fbuf(S * E); g_q = fbuf(S * HQ); g_g = fbuf(S * HQ); g_kv = fbuf(S * 2 * HK); g_att = fbuf(S * HQ); g_o = fbuf(S * E); g_u = fbuf(S * F); g_fg = fbuf(S * F); g_d = fbuf(S * E); g_logits = fbuf(S * h.V);
    g_pm = fbuf(S * h.H * 256); g_pl = fbuf(S * h.H * 256); g_pacc = fbuf(S * h.H * 256 * 128); g_tkv = fbuf(S * TOPK); g_tki = (int*)fbuf(S * TOPK); g_tp = (int*)fbuf(2 * S); g_counter = (unsigned*)fbuf(S); CK(cudaMemset(g_counter, 0, 4 * S));
    g_ae = actin_alloc(E, MAXR); g_aq = actin_alloc(HQ, MAXR); g_aff = actin_alloc(F, MAXR); p_ae = actin_alloc(E, PT); p_aq = actin_alloc(HQ, PT); p_aff = actin_alloc(F, PT);
    p_x = fbuf(T * E); p_q = fbuf(T * HQ); p_g = fbuf(T * HQ); p_kv = fbuf(T * 2 * HK); p_att = fbuf(T * HQ); p_o = fbuf(T * E); p_u = fbuf(T * F); p_fg = fbuf(T * F); p_d = fbuf(T * E); p_tp = (int*)fbuf(2 * T);
    const size_t kc = std::max(128, envi("PF_KC", 512)), c = [&](size_t K) { return (K + kc - 1) / kc; }(E);   // fp16 partials: up and gate together, or down
    g_sc = prefill_scratch_alloc(F * E, std::max(2 * c * T * F, (F + kc - 1) / kc * T * E));
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking)); for (auto& x : g_side) CK(cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking));
    for (int i = 0; i < 8; i++) { CK(cudaEventCreateWithFlags(&g_fork[i], cudaEventDisableTiming)); for (auto& e : g_join[i]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }
}
static const char* MATS[] = {"attn_q", "attn_gate", "attn_k", "attn_v", "attn_output", "ffn_up", "ffn_gate", "ffn_down"};
static bool load(const gguf::File& f, int n_ctx, int pool_tokens, int nth) {
    const Hp& h = g_h; const int E = h.E, HK = h.HK * h.hd; int ngl = 0; CK(cudaFree(0)); int dev; CK(cudaGetDevice(&dev));
    qmat_init_tables(); alloc_work();
    // rings of the sliding-window layers
    for (int il = 0; il < h.n_layer; il++) { Layer l{}; l.swa = il < (int)h.pat.size() && h.pat[il] != 0; l.nslots = l.swa ? std::min(h.n_swa + PT, n_ctx) : n_ctx; ngl += !l.swa;
        if (l.swa) for (int c = 0; c < MAXS; c++) for (__half** p : {&l.kc[c], &l.vc[c], &l.ck_k[c], &l.ck_v[c]}) { const bool ck = p == &l.ck_k[c] || p == &l.ck_v[c]; if (ck && getenv("NO_CKPT")) continue; *p = (__half*)tier::ckpt_alloc((size_t)l.nslots * HK * 2, ck && g_ckram); }
        g_L.push_back(l); }
    const size_t gran = kvp::granularity(dev), row = (size_t)HK * 2, page = gran * 2 * ngl; const int ptok = (int)(gran / row);
    const size_t keep = tier::keep_bytes(128 + tier::row_graphs_mb(MAXS, MAXR));
    // layers that stay in RAM
    auto T = [&](int il, const std::string& n) -> const gguf::Tensor& { return f.tensor("blk." + std::to_string(il) + "." + n + ".weight"); };
    std::vector<size_t> lb(h.n_layer); size_t all = qmat_bytes(f.tensor("output.weight").type, E, h.V) + ((size_t)h.n_layer * (4 * E + 2 * h.hd) + E) * 4;
    for (int il = 0; il < h.n_layer; il++) { for (const char* n : MATS) { const auto& t = T(il, n); lb[il] += qmat_bytes(t.type, t.ne[0], t.ne[1]); } }
    if ((g_layers_ram = tier::plan_layers(lb, all, page, ptok, pool_tokens, keep)) < 0) return false;
    g_out_norm = up_f32(f.tensor("output_norm.weight")); { const auto& t = f.tensor("output.weight"); g_out = qmat_upload(t.type, t.data, E, h.V, nth); }
    for (int il = 0; il < h.n_layer; il++) { Layer& l = g_L[il]; l.ram = il >= h.n_layer - g_layers_ram; qmat_to_host() = l.ram;
        auto up = [&](const char* n) { const auto& t = T(il, n); return qmat_upload(t.type, t.data, (int)t.ne[0], (int)t.ne[1], nth); };
        l.q = up("attn_q"); l.gate = up("attn_gate"); l.o = up("attn_output"); l.up = up("ffn_up"); l.fgate = up("ffn_gate"); l.down = up("ffn_down");
        { const auto &k = T(il, "attn_k"), &v = T(il, "attn_v"); if (k.type != v.type) { fprintf(stderr, "k/v types differ\n"); return false; } const size_t n = ggml_row_size((ggml_type)k.type, E) * HK; std::vector<uint8_t> t(2 * n); memcpy(t.data(), k.data, n); memcpy(t.data() + n, v.data, n); l.kv = qmat_upload(k.type, t.data(), E, 2 * HK, nth); }
        qmat_to_host() = false;
        l.attn_norm = up_f32(T(il, "attn_norm")); l.post_attn_norm = up_f32(T(il, "post_attention_norm")); l.ffn_norm = up_f32(T(il, "ffn_norm")); l.post_ffn_norm = up_f32(T(il, "post_ffw_norm")); l.q_norm = up_f32(T(il, "attn_q_norm")); l.k_norm = up_f32(T(il, "attn_k_norm")); }
    // KV memory of the global layers: as much as fits on the card, the rest (up to the limit) in RAM
    std::vector<kvp::Pager::Arr> arr;
    for (auto& l : g_L) if (!l.swa) for (int kv = 0; kv < 2; kv++) { kvp::Pager::Arr a{dev, {}}; for (int c = 0; c < MAXS; c++) { CUdeviceptr p; KVP_DK(cuMemAddressReserve(&p, kvp::Pager::vbytes(n_ctx, row, gran), gran, 0, 0)); a.va.push_back(p); (kv ? l.vc : l.kc)[c] = (__half*)p; } arr.push_back(a); }
    int pages = 0; if (!tier::make_pager(g_pg, gran, ptok, MAXS, n_ctx, arr, pool_tokens, {dev}, {keep}, &pages) || g_pg.pool_tokens() < PT) return false;
    std::vector<bool> gl; for (auto& l : g_L) gl.push_back(!l.swa); g_stage.init(g_pg, pages, gl, MAXR);
    CK(cudaMalloc(&g_kvtab, (size_t)h.n_layer * 2 * MAXR * sizeof(void*))); g_kvtab_h.resize((size_t)h.n_layer * 2 * MAXR);
    for (int il = 0; il < h.n_layer; il++) { Layer& l = g_L[il]; for (int c = 0; c < MAXR; c++) { g_kvtab_h[il * 2 * MAXR + c] = l.kc[c % MAXS]; g_kvtab_h[(il * 2 + 1) * MAXR + c] = l.vc[c % MAXS]; } l.d_kc = g_kvtab + il * 2 * MAXR; l.d_vc = g_kvtab + (il * 2 + 1) * MAXR; }
    CK(cudaMemcpy(g_kvtab, g_kvtab_h.data(), g_kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice)); return true;
}

// ---------------------------------------------------------------- decode
static int g_split_swa = 1, g_split_glob = 1;
struct GV { const QMat* m; float* y; };
static void par_gemv(const ActIn& in, std::initializer_list<GV> v) {   // the first on the main stream, the others beside it
    const int f = g_fslot++ % 8; int i = 0; CK(cudaEventRecord(g_fork[f], g_st));
    for (auto& g : v) { if (i) { CK(cudaStreamWaitEvent(g_side[i - 1], g_fork[f], 0)); qmat_gemv(*g.m, in, g.y, g_side[i - 1]); CK(cudaEventRecord(g_join[f][i - 1], g_side[i - 1])); } i++; }
    qmat_gemv(*v.begin()->m, in, v.begin()->y, g_st); for (int j = 0; j < i - 1; j++) CK(cudaStreamWaitEvent(g_st, g_join[f][j], 0)); }
static void decode_step(int nc) {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd, HK = h.HK * h.hd; cudaStream_t st = g_st; const float sc = 1.f / sqrtf((float)h.hd);
    g_stage.begin(0, st); embed_norm(g_emb, g_tp, E, h.eps, g_x, st, nc); act_fused(ACT_NORM, E, g_x, 1, nullptr, 0, g_L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, g_ae, st, nullptr, 0, nc);
    for (int il = 0; il < h.n_layer; il++) { Layer& l = g_L[il]; const int ns = l.swa ? g_split_swa : g_split_glob, win = l.swa ? h.n_swa : 0;
        par_gemv(g_ae, {{&l.q, g_q}, {&l.gate, g_g}, {&l.kv, g_kv}});
        g_stage.before(0, il, st);
        if (ns > 1) attention_split(g_q, g_kv, l.q_norm, l.k_norm, h.H, h.HK, h.eps, g_tp, h.base, l.swa, l.d_kc, l.d_vc, l.nslots, win, sc, g_att, g_g, g_aq, nc, ns, g_pm, g_pl, g_pacc, g_counter, st, g_stage.table<__half>(0, il, 0), g_stage.table<__half>(0, il, 1));
        else if (!attention_fused(g_q, g_kv, g_kv + HK, l.q_norm, l.k_norm, h.H, h.HK, h.eps, g_tp, h.base, l.swa, l.kc[0], l.vc[0], l.nslots, win, sc, g_att, g_g, g_aq, g_counter, st, nc, 2 * HK, l.d_kc, l.d_vc)) throw std::runtime_error("attention_fused shape");
        g_stage.after(0, il, st); qmat_gemv(l.o, g_aq, g_o, st); act_fused(ACT_POSTNORM, E, g_o, 1, g_x, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, g_x, nullptr, g_ae, st, nullptr, 0, nc);
        par_gemv(g_ae, {{&l.up, g_u}, {&l.fgate, g_fg}}); act_fused(ACT_SWIGLU, h.F, g_fg, 1, g_u, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, g_aff, st, nullptr, 0, nc);
        qmat_gemv(l.down, g_aff, g_d, st); act_fused(ACT_POSTNORM, E, g_d, 1, g_x, 1, il + 1 < h.n_layer ? g_L[il + 1].attn_norm : g_out_norm, h.eps, l.post_ffn_norm, 1e-8f, g_x, nullptr, g_ae, st, nullptr, 0, nc); }
    qmat_gemv(g_out, g_ae, g_logits, st); logits_final(g_logits, nc * h.V, h.lscale, h.cap, st); topk(g_logits, h.V, nc, TOPK, 0, g_tkv, g_tki, st);
}
// ---------------------------------------------------------------- prefill: tokens (or embeddings) at p0 .. p0+T-1 of `slot`; logits of the last one -> row `slot`
static void prefill(const int* toks, int T, int p0, int slot, const float* embd = nullptr) {
    const Hp& h = g_h; const int E = h.E, HQ = h.H * h.hd; cudaStream_t st = g_st; const float sc = 1.f / sqrtf((float)h.hd);
    std::vector<int> tp(2 * T); for (int t = 0; t < T; t++) { tp[2 * t] = toks ? toks[t] : 0; tp[2 * t + 1] = p0 + t; } CK(cudaMemcpyAsync(p_tp, tp.data(), 8 * T, cudaMemcpyHostToDevice, st));
    if (embd) { CK(cudaMemcpyAsync(p_x, embd, (size_t)T * E * 4, cudaMemcpyHostToDevice, st)); norm_rows(p_x, E, h.eps, T, st); } else embed_norm(g_emb, p_tp, E, h.eps, p_x, st, T);
    act_fused(ACT_NORM, E, p_x, 1, nullptr, 0, g_L[0].attn_norm, h.eps, nullptr, 0, nullptr, nullptr, p_ae, st, nullptr, 0, T); int Tl = T, off = 0;
    for (int il = 0; il < h.n_layer; il++) { Layer& l = g_L[il]; if (il == h.n_layer - 1) { Tl = 1; off = T - 1; }   // after the last attention only the last token matters
        gemm_prefill(l.q, p_ae, T, p_q, g_sc, st); gemm_prefill(l.gate, p_ae, T, p_g, g_sc, st); gemm_prefill(l.kv, p_ae, T, p_kv, g_sc, st);
        qk_prefill(p_q, p_kv, h.H, h.HK, T, l.q_norm, l.k_norm, h.eps, p0, h.base, l.swa, l.kc[slot], l.vc[slot], l.nslots, st);
        if (T < 16) attn_prefill2(p_q, l.kc[slot], l.vc[slot], h.H, h.HK, T, p0, l.swa ? h.n_swa : 0, l.nslots, sc, p_att, st);
        else if (l.swa) attn_prefill_gemm(p_q, l.kc[slot], l.vc[slot], h.H, T, p0, h.n_swa, l.nslots, sc, p_att, g_sc, st, h.HK);
        else attn_prefill_tiled(p_q, l.kc[slot], l.vc[slot], h.H, T, p0, 0, l.nslots, sc, p_att, g_sc, st, h.HK, g_pg.ram_flags(slot), g_pg.ptok);
        act_fused(ACT_GATE, HQ, p_att + (size_t)off * HQ, 1, p_g + (size_t)off * HQ, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, p_aq, st, nullptr, 0, Tl); gemm_prefill(l.o, p_aq, Tl, p_o, g_sc, st);
        float* x = p_x + (size_t)off * E; act_fused(ACT_POSTNORM, E, p_o, 1, x, 1, l.ffn_norm, h.eps, l.post_attn_norm, 1e-8f, x, nullptr, p_ae, st, nullptr, 0, Tl);
        PrefillPartials u, g; if (gemm_prefill_pair(l.up, l.fgate, p_ae, Tl, p_u, p_fg, g_sc, st, u, g)) act_swiglu_partials(h.F, g.P, g.nb, g.xs, u.P, u.nb, u.xs, p_aff, st, Tl); else act_fused(ACT_SWIGLU, h.F, p_fg, 1, p_u, 1, nullptr, 0, nullptr, 0, nullptr, nullptr, p_aff, st, nullptr, 0, Tl);
        gemm_prefill(l.down, p_aff, Tl, p_d, g_sc, st); act_fused(ACT_POSTNORM, E, p_d, 1, x, 1, il + 1 < h.n_layer ? g_L[il + 1].attn_norm : g_out_norm, h.eps, l.post_ffn_norm, 1e-8f, x, nullptr, p_ae, st, nullptr, 0, Tl); }
    float* lg = g_logits + (size_t)slot * h.V; qmat_gemv(g_out, cols_from(p_ae, Tl - 1), lg, st); logits_final(lg, h.V, h.lscale, h.cap, st);
}

// ======================= host API (engine_api.h) =======================
namespace pe {
static int* g_htp = nullptr; static float* g_hlog = nullptr; static std::map<int, cudaGraphExec_t> g_graphs; static int g_map[MAXR] = {0, 1, 2, 3, 0, 1};
static bool g_built = false; bool step_built() { return g_built; }
static cudaGraphExec_t graph(int nc, int maxpos) { g_built = false;
    const int b = maxpos < 8192 ? 1 : maxpos < 65536 ? 2 : 3, key = nc * 8 + b; if (g_stage.active) { if (auto e = g_stage.find(key)) return e; } else if (auto it = g_graphs.find(key); it != g_graphs.end()) return it->second;
    g_split_swa = b ? 8 : 1; g_split_glob = b == 0 ? 1 : b == 1 ? 32 : b == 2 ? 128 : 256; CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal)); decode_step(nc);
    cudaGraph_t g; CK(cudaStreamEndCapture(g_st, &g)); cudaGraphExec_t ge = g_stage.build(g); if (!ge) { g_built = true; return ge; } g_built = true; if (g_stage.active) g_stage.keep(key, ge); else g_graphs[key] = ge; return ge; }
static void set_map(int nc, const int* slots) { bool ch = false; for (int c = 0; c < nc; c++) { const int s = slots ? slots[c] : c; if (g_map[c] != s) { g_map[c] = s; ch = true; } } if (!ch) return;
    for (int il = 0; il < g_h.n_layer; il++) for (int c = 0; c < MAXR; c++) { g_kvtab_h[il * 2 * MAXR + c] = g_L[il].kc[g_map[c]]; g_kvtab_h[(il * 2 + 1) * MAXR + c] = g_L[il].vc[g_map[c]]; }
    CK(cudaMemcpyAsync(g_kvtab, g_kvtab_h.data(), g_kvtab_h.size() * sizeof(void*), cudaMemcpyHostToDevice, g_st)); CK(cudaStreamSynchronize(g_st)); }

bool kv_ensure(int s, int n); int kv_trim(int s, int n);
bool init(const char* path, int n_ctx, int pool_tokens) try {
    static gguf::File* f = new gguf::File(path); const std::string a = "muse-glimmer."; Hp& h = g_h; auto I = [&](const char* k) { return (int)f->num(a + k); };
    h.n_layer = I("block_count"); h.E = I("embedding_length"); h.F = I("feed_forward_length"); h.H = I("attention.head_count"); h.HK = I("attention.head_count_kv"); h.hd = I("attention.key_length"); h.n_swa = I("attention.sliding_window");
    h.eps = (float)f->num(a + "attention.layer_norm_rms_epsilon"); h.base = (float)f->num(a + "rope.freq_base"); h.lscale = (float)f->num(a + "logit_scale"); h.cap = (float)f->num(a + "final_logit_softcapping", 0.0);
    h.pat = f->val(a + "attention.sliding_window_pattern").arr; h.V = (int)f->tensor("token_embd.weight").ne[1];
    if (h.H != 16 * h.HK || h.hd != 128) { fprintf(stderr, "unexpected attention shape\n"); return false; }
    if (pool_tokens <= 0) pool_tokens = MAXS * n_ctx;
    const size_t tot = tier::card_limit(); g_ckram = tier::ckpt_ram(tot); PT = envi("PE_PF_BATCH", tot < 14e9 ? 512 : 1024); PT = std::max(256, std::min(1024, PT / 256 * 256)); g_nctx = n_ctx;
    { const auto& te = f->tensor("token_embd.weight"); void* p; const size_t n = (size_t)h.V * h.E * 2; CK(cudaHostAlloc(&p, n, cudaHostAllocMapped)); memcpy(p, te.data, n); g_emb_h = p; CK(cudaHostGetDevicePointer(&g_emb, p, 0)); }
    if (!load(*f, n_ctx, pool_tokens, std::max(4u, std::thread::hardware_concurrency() / 2 - 2))) return false;
    f->release();
    CK(cudaMallocHost(&g_htp, 8 * MAXR)); CK(cudaMallocHost(&g_hlog, (size_t)MAXR * h.V * 4)); memset(g_htp, 0, 8 * MAXR);
    if (!getenv("PE_NO_WARMUP")) { const auto t0 = std::chrono::steady_clock::now(); std::vector<int> tk(PT, 0); g_pg.use(0, 1); if (!kv_ensure(0, PT)) return false;
        for (int T = 16; T <= PT; T *= 2) { ::prefill(tk.data(), std::min(T, n_ctx - 1), 0, 0); CK(cudaStreamSynchronize(g_st)); } kv_trim(0, 0); g_pg.use(0, 0);
        fprintf(stderr, "prefill warmup/autotune: %.1f s; %.0f MB of card memory free\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), tier::free_mem() / 1048576.0); }
    return true;
} catch (const std::exception& e) { fprintf(stderr, "init: %s\n", e.what()); return false; }
TIER_KV_API(g_pg, g_h.n_layer, g_layers_ram)
int n_vocab() { return g_h.V; }  int max_slots() { return MAXS; }  int n_ctx() { return g_nctx; }  int prefill_batch() { return PT; }  int n_embd() { return g_h.E; }
const double* row_cost() { static const double c[MAXR] = {1, 1.30, 1.60, 1.94, 2.20, 2.45}; return c; }  int max_rows() { return tier::step_rows(MAXS, MAXR); }   // 34.7 / 45.0 / 55.0 / 68.0 ms (GP100 alone, warm)
int swa_window() { return g_h.n_swa; }  int swa_ring() { return std::min(g_h.n_swa + PT, g_nctx); }  bool has_checkpoints() { return !getenv("NO_CKPT"); }  int topk_count() { return TOPK; }
static void cp(void* d, const void* s, size_t n) { CK(cudaMemcpyAsync(d, s, n, cudaMemcpyDefault, g_st)); }
static void sync() { CK(cudaStreamSynchronize(g_st)); }
void checkpoint(int c, bool save) { for (auto& l : g_L) if (l.swa && l.ck_k[c]) { const size_t n = (size_t)l.nslots * g_h.HK * g_h.hd * 2; if (save) { cp(l.ck_k[c], l.kc[c], n); cp(l.ck_v[c], l.vc[c], n); } else { cp(l.kc[c], l.ck_k[c], n); cp(l.vc[c], l.ck_v[c], n); } } sync(); }
void kv_copy(int d, int s, int ntok, bool ck) { g_pg.copy(d, s, ntok); for (auto& l : g_L) if (l.swa) { const size_t n = (size_t)l.nslots * g_h.HK * g_h.hd * 2; cp(l.kc[d], ck ? l.ck_k[s] : l.kc[s], n); cp(l.vc[d], ck ? l.ck_v[s] : l.vc[s], n); } sync(); }
void fetch_logits(int row, float* out) { cp(g_hlog, g_logits + (size_t)row * g_h.V, (size_t)g_h.V * 4); sync(); memcpy(out, g_hlog, (size_t)g_h.V * 4); }
void prefill(int s, const int* t, int n, int p0, float* out) { ::prefill(t, n, p0, s); fetch_logits(s, out); }
void prefill_nolog(int s, const int* t, int n, int p0) { ::prefill(t, n, p0, s); sync(); }
void prefill_embd(int s, const float* e, int n, int p0) { ::prefill(nullptr, n, p0, s, e); sync(); }
// ---- trained draft head: h = residual stream after the last layer, which every card has complete
static std::unique_ptr<mhead::Drafter> g_dh; static int g_hpre = 0;   // > 0: the last run was a prompt batch of this many tokens
bool draft_init(const char* dir) try { std::vector<mhead::Card> c; if (g_out.type != 23) throw std::runtime_error("output.weight is not IQ4_XS"); c.push_back({0, g_st, g_out.w, 0, g_h.V, g_out_norm}); g_dh.reset(new mhead::Drafter(dir, g_h.E, g_h.V, (const uint16_t*)g_emb_h, c)); fprintf(stderr, "draft head: rank %d, %zu table entries\n", g_dh->H.r, g_dh->H.ent.size() / 2); return true; } catch (const std::exception& e) { fprintf(stderr, "draft head: off, %s\n", e.what()); return false; }
bool draft_head() { return (bool)g_dh; }
int draft_next(int row, int x1, float* margin, const int* more, int n_more) { const float* h[1] = {g_hpre ? p_x + (size_t)(g_hpre - 1) * g_h.E : g_x + (size_t)row * g_h.E}; return g_dh->draft(h, x1, margin, more, n_more); }
void draft_hidden(int row, float* h) { CK(cudaMemcpy(h, g_hpre ? p_x + (size_t)(g_hpre - 1) * g_h.E : g_x + (size_t)row * g_h.E, (size_t)g_h.E * 4, cudaMemcpyDeviceToHost)); }
int draft_scores(const int** c, const float** s) { *c = g_dh->c.data(); *s = g_dh->score.data(); return (int)g_dh->c.size(); }
void prefill_topk(int s, const int* t, int n, int p0, float* v, int* ix) { g_hpre = n; ::prefill(t, n, p0, s); topk(g_logits + (size_t)s * g_h.V, g_h.V, 1, TOPK, 0, g_tkv, g_tki, g_st); cp(v, g_tkv, TOPK * 4); cp(ix, g_tki, TOPK * 4); sync(); }
static void step(int nc, const int* slots, const int* toks, const int* pos) { set_map(nc, slots); int mp = 0; for (int c = 0; c < MAXR; c++) { g_htp[2 * c] = c < nc ? toks[c] : 0; g_htp[2 * c + 1] = c < nc ? pos[c] : 0; if (c < nc) mp = std::max(mp, pos[c]); }
    g_stage.prepare(nc, g_map, pos);
    const auto ge = graph(nc, mp); cp(g_tp, g_htp, 8 * MAXR); if (ge) CK(cudaGraphLaunch(ge, g_st)); else decode_step(nc); }   // null: no memory for the graph
void decode(int nc, const int* t, const int* p, float* out) { step(nc, nullptr, t, p); cp(g_hlog, g_logits, (size_t)nc * g_h.V * 4); sync(); memcpy(out, g_hlog, (size_t)nc * g_h.V * 4); }
void decode_topk(int nc, const int* s, const int* t, const int* p, float* v, int* ix) { g_hpre = 0; step(nc, s, t, p); cp(v, g_tkv, (size_t)nc * TOPK * 4); cp(ix, g_tki, (size_t)nc * TOPK * 4); sync(); }
} // namespace pe
#ifndef PE_NO_MAIN
#include "../../common/muse_kvtest.hpp"
int main(int argc, char** argv) { return kvtest(argc, argv, g_pg); }
#endif
