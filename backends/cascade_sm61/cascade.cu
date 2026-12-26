/* SPDX-License-Identifier: MPL-2.0 */ // cascade.cu - tenseries, mode B (sm_61: P6000 / P40 / 1080 Ti class), Nemotron Cascade 3 (llama.cpp arch nemotron_h_moe): Mamba-2, attention without positions, MoE.
// usage: cq MODEL.gguf REFDIR [n_generate]     REFDIR from tools/cref (tokens.bin, logits.bin, nll.bin, t_<name>.bin)
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <vector>
#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "types_b.cuh"
#include "pgb.cuh"
#include "gemm.cuh"
#include "gemvn.cuh"
#include <cublas_v2.h>
#include "../../common/gguf.hpp"
#include "../../common/cpu.h"
#include "../../common/prefill.cuh"
using namespace pgb;
#define CK PGB_CK
// fixed shape of this model family, checked against the file at load
enum { E = 2688, NEXP = 128, NUSE = 6, FF = 1856, SFF = 3712, NH = 32, NKV = 2, HQ = 4096, DI = 4096, DST = 128, HD = 64, NHS = 64, NGR = 8, XBC = DI + 2 * NGR * DST, PIN = 2 * DI + 2 * NGR * DST + NHS, MAXS = 4 };
#include "kernels.cuh"
#include "sparse.cuh"

struct QM { uint32_t type = 0; int K = 0, N = 0, F = 1, M = 1, ks = 1; uint8_t* w = nullptr; size_t stride = 0; };
static std::map<uint32_t, uint4*> g_tab; static size_t g_wbytes = 0; static int g_nsm = 0;
static bool g_host = false; static size_t g_hbytes = 0;   // true: weights being loaded stay in host memory (experts of a model that does not fit on the card)
static uint8_t* place(const std::vector<uint8_t>& h);
template <class T> static T* dmalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static uint8_t* place(const std::vector<uint8_t>& h) { uint8_t* p; if (g_host) { CK(cudaMallocHost(&p, h.size())); memcpy(p, h.data(), h.size()); g_hbytes += h.size(); } else { p = dmalloc<uint8_t>(h.size()); CK(cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice)); g_wbytes += h.size(); } return p; }
static void init_tables() { cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0);
    for (uint32_t t : {8u, 20u}) visit(t, [&](auto tr) { typedef decltype(tr) T; std::vector<uint8_t> h(T::TAB); T::table(h.data()); g_tab[t] = (uint4*)dmalloc<uint8_t>(T::TAB); CK(cudaMemcpy(g_tab[t], h.data(), T::TAB, cudaMemcpyHostToDevice)); }); }
template <class Fn> static void parfor(int n, Fn f) { std::atomic<int> c{0}; std::vector<std::thread> th; for (int i = 0; i < 16; i++) th.emplace_back([&] { cpu::rest(); for (int j; (j = c++) < n;) f(j); }); for (auto& t : th) t.join(); }
static std::string tname(uint32_t t) { return ggml_type_name((ggml_type)t); }
// tensors of equal K and type, concatenated along the rows, per expert
static QM up_q(const std::vector<const gguf::Tensor*>& ts) {
    QM m; m.type = ts[0]->type; m.K = ts[0]->ne[0]; m.M = ts[0]->ne[2]; m.F = fold_of(m.K); for (auto t : ts) { if (t->type != m.type || t->ne[0] != m.K) throw std::runtime_error("cannot merge " + t->name); m.N += t->ne[1]; }
    const bool ok = visit(m.type, [&](auto tr) { typedef decltype(tr) T; if (m.N % (R * m.F) || m.K % T::BW) throw std::runtime_error("shape " + ts[0]->name);
        const size_t rb = (size_t)(m.K / T::BW) * T::BB; m.stride = Lay<T>::mat_bytes(m.N / (R * m.F), m.K / 32 * m.F); std::vector<uint8_t> h(m.stride * m.M);
        const int ng = m.N / (R * m.F), sl = m.M == 1 ? 64 : 1, per = (ng + sl - 1) / sl;
        parfor(m.M * sl, [&](int j) { const int e = j / sl, g0 = j % sl * per; if (ts.size() == 1) repack<T>(ts[0]->data + rb * m.N * e, m.K, m.N, h.data() + m.stride * e, g0, g0 + per);
            else { std::vector<uint8_t> c(rb * m.N); size_t o = 0; for (auto t : ts) { memcpy(&c[o], t->data + rb * t->ne[1] * e, rb * t->ne[1]); o += rb * t->ne[1]; } repack<T>(c.data(), m.K, m.N, h.data() + m.stride * e, g0, g0 + per); } });
        m.w = place(h); });
    if (!ok) throw std::runtime_error("unsupported weight type " + tname(m.type) + " in " + ts[0]->name + " (supported: Q8_0, IQ4_NL)");
    const int nch = (m.K / 32 * m.F + 31) / 32; if (m.M == 1 && m.N / (R * m.F) < 960 && nch % 2 == 0) m.ks = 2; return m; }
// by-column layout for k_spmm / k_spmv (sparse.cuh)
static bool g_sparse = [] { const char* v = getenv("PE_DENSE"); return !(v && *v && atoi(v)); }();
template <class F> static void sp_visit(uint32_t t, F&& f) { if (t == 20) f(SpNL()); else if (t == 8) f(SpQ8()); else throw std::runtime_error("by-column layout: weight type " + tname(t)); }
static QM up_sp(const gguf::Tensor* t) { QM m; m.type = t->type; m.K = t->ne[0]; m.N = t->ne[1]; m.M = t->ne[2]; if (m.K % 32 || m.K > 4096 || m.N % 128) throw std::runtime_error("by-column layout: shape of " + t->name); const int ng = m.K / 32, nt = m.N / 128;
    sp_visit(m.type, [&](auto q) { typedef decltype(q) Q; m.stride = (size_t)ng * nt * (256 + 32 * Q::CB); const size_t bb = Q::CB / 4 + 2, rb = bb * ng; std::vector<uint8_t> h(m.stride * m.M);
        parfor(m.M * nt, [&](int j) { const int e = j / nt, tile = j % nt; uint8_t* D = h.data() + m.stride * e;
            for (int g = 0; g < ng; g++) for (int r = 0; r < 128; r++) { const uint8_t* b = t->data + rb * ((size_t)m.N * e + tile * 128 + r) + bb * g; memcpy(D + sp_s<Q>(tile, g, m.N, m.K) + r * 2, b, 2);
                for (int c = 0; c < 32; c++) { uint8_t* o = D + sp_c<Q>(tile, g, c, m.N, m.K); if (Q::TYPE == 8) o[r] = b[2 + c]; else o[r / 2] |= (c < 16 ? b[2 + c] & 15 : b[2 + c - 16] >> 4) << 4 * (r & 1); } } });
        m.w = place(h); }); return m; }
static float* up_v(const gguf::Tensor& t, size_t want) { size_t n = 1; for (int d = 0; d < t.ndim; d++) n *= t.ne[d]; if (t.type != 0 || n != want) throw std::runtime_error("vector " + t.name); float* p = dmalloc<float>(n); CK(cudaMemcpy(p, t.data, n * 4, cudaMemcpyHostToDevice)); g_wbytes += n * 4; return p; }
// y[(m * ks + part) * N + row]; ids: matrices, activation row = per_mat ? m / per_mat : 0
static void gemv(const QM& m, const Act& a, float* y, cudaStream_t st, const int* ids = nullptr, int nm = 1, int per_mat = 0) {
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_gemv<T, 128>, 128, 0));
        const int need = (nm * (m.N / (R * m.F)) * m.ks + 3) / 4; launch_gemv<T, 128>(std::min(need, occ * g_nsm), st, m.w, m.stride, ids, nm, a.q, a.s, per_mat, g_tab[m.type], y, m.K, m.N, m.ks); }); }
// nc activation rows -> y[c][part][N]
static void gemv_nc(const QM& m, const Act& a, float* y, int nc, cudaStream_t st) { if (nc == 1) { gemv(m, a, y, st); return; } Cols o; for (int c = 0; c < 4; c++) o.p[c] = y + (size_t)std::min(c, nc - 1) * m.ks * m.N;
    auto go = [&](auto k) { constexpr int NC = decltype(k)::value; visit(m.type, [&](auto tr) { typedef decltype(tr) T; static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_gemvn<T, NC>, 128, 0)); const int need = (m.N / (R * m.F) * m.ks + 3) / 4; k_gemvn<T, NC><<<std::min(need, occ * g_nsm), 128, 0, st>>>(m.w, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, m.ks); }); };
    if (nc == 2) go(std::integral_constant<int, 2>()); else if (nc == 3) go(std::integral_constant<int, 3>()); else go(std::integral_constant<int, 4>()); }

static const double g_epool = [] { const char* v = getenv("PE_EXPERT_GB"); return v && *v ? atof(v) : 0.; }();   // > 0: card memory for experts, in GB; the others are fetched from RAM
enum { MAMBA, ATTN, MOE };
struct Layer { int kind; float* norm; QM in, out; float4* cw; float *cb, *A, *dtb, *sd, *nw; QM q, kv; float *router, *bias; QM up, dn, sup, sdn; int im = 0; };
// ---- experts in RAM ----
// P expert slots on the card shared by all layers (writing: a missing expert replaces the one unused for longest), plus two halves of SG slots through which a
// prompt batch streams its missing experts without disturbing the others. All experts stay in host memory. Kernels see a slot number instead of the expert's
struct XPool { enum { SG = 16 }; int P = 0; uint8_t *up = nullptr, *dn = nullptr; std::vector<int> slot, own; std::vector<uint64_t> used; uint64_t clock = 0, hit = 0, miss = 0, streamed = 0, rows = 0; cudaStream_t cs; cudaEvent_t ready[2], idle[2]; int *h_sid = nullptr, *sid = nullptr;
    ~XPool() { if (P) fprintf(stderr, "experts: %d slots on the card, writing %.1f%% of %llu found there, %llu copied for prompts\n", P, 100. * hit / std::max<uint64_t>(1, hit + miss), (unsigned long long)(hit + miss), (unsigned long long)streamed); } };
struct Model { std::shared_ptr<XPool> px; int nl; float eps, wscale; std::vector<Layer> L; float* onorm; QM out; const uint8_t* emb; uint32_t emb_type; size_t emb_rb; int nvocab, eos; };
static Model load(const gguf::File& f) {
    Model m; const std::string a = "nemotron_h_moe."; if (f.val("general.architecture").str != "nemotron_h_moe") throw std::runtime_error("not a nemotron_h_moe model");
    auto req = [&](const char* k, double v) { if (f.num(a + k) != v) throw std::runtime_error(std::string("unexpected ") + k); };
    req("embedding_length", E); req("expert_count", NEXP); req("expert_used_count", NUSE); req("expert_feed_forward_length", FF); req("expert_shared_feed_forward_length", SFF); req("attention.head_count", NH); req("attention.key_length", 128); req("attention.value_length", 128);
    req("ssm.conv_kernel", 4); req("ssm.state_size", DST); req("ssm.group_count", NGR); req("ssm.inner_size", DI); req("ssm.time_step_rank", NHS); req("expert_weights_norm", 1); if (f.num(a + "expert_group_count", 1) > 1) throw std::runtime_error("expert groups");
    m.nl = (int)f.num(a + "block_count") - (int)f.num(a + "nextn_predict_layers", 0); m.eps = f.num(a + "attention.layer_norm_rms_epsilon"); m.wscale = f.num(a + "expert_weights_scale"); m.eos = (int)f.num("tokenizer.ggml.eos_token_id", 11);
    auto T = [&](const std::string& n) { return &f.tensor(n); }; auto& te = *T("token_embd.weight"); m.emb = te.data; m.emb_type = te.type; m.emb_rb = ggml_row_size((ggml_type)te.type, E); m.nvocab = te.ne[1];
    m.onorm = up_v(*T("output_norm.weight"), E); m.out = up_q({f.has("output.weight") ? T("output.weight") : &te});
    for (int il = 0; il < m.nl; il++) { const std::string b = "blk." + std::to_string(il) + "."; auto t = [&](const char* n) { return T(b + n); }; Layer l{}; l.norm = up_v(*t("attn_norm.weight"), E);
        if (f.has(b + "ssm_in.weight")) { l.kind = MAMBA; l.in = up_q({t("ssm_in.weight")}); l.out = up_q({t("ssm_out.weight")}); if (l.in.N != PIN || l.in.ks != 1) throw std::runtime_error("ssm_in"); l.cw = (float4*)up_v(*t("ssm_conv1d.weight"), 4 * XBC); l.cb = up_v(*t("ssm_conv1d.bias"), XBC); l.A = up_v(*t("ssm_a"), NHS); l.sd = up_v(*t("ssm_d"), NHS); l.dtb = up_v(*t("ssm_dt.bias"), NHS); l.nw = up_v(*t("ssm_norm.weight"), DI); }
        else if (f.has(b + "attn_q.weight")) { l.kind = ATTN; l.q = up_q({t("attn_q.weight")}); l.kv = up_q({t("attn_k.weight"), t("attn_v.weight")}); l.out = up_q({t("attn_output.weight")}); if (l.kv.N != 512 || l.q.N != HQ || l.q.ks != 1) throw std::runtime_error("attention shape"); }
        else { l.kind = MOE; l.router = up_v(*t("ffn_gate_inp.weight"), (size_t)E * NEXP); l.bias = up_v(*t("exp_probs_b.bias"), NEXP); g_host = g_epool > 0; l.up = up_q({t("ffn_up_exps.weight")}); l.dn = g_sparse ? up_sp(t("ffn_down_exps.weight")) : up_q({t("ffn_down_exps.weight")}); g_host = false; l.sup = up_q({t("ffn_up_shexp.weight")}); l.sdn = g_sparse ? up_sp(t("ffn_down_shexp.weight")) : up_q({t("ffn_down_shexp.weight")}); if (l.sup.ks != 1) throw std::runtime_error("shared expert"); }
        m.L.push_back(l); }
    if (g_epool > 0) { int nm = 0; QM U{}, D{}; for (auto& l : m.L) if (l.kind == MOE) { l.im = nm++; U = l.up; D = l.dn; } auto q = std::make_shared<XPool>(); q->P = (int)std::min<double>(nm * NEXP, g_epool * 1e9 / (U.stride + D.stride)); if (q->P < 32) throw std::runtime_error("PE_EXPERT_GB: at least 32 experts must fit"); const int n = q->P + 2 * XPool::SG;
        q->up = dmalloc<uint8_t>(n * U.stride); q->dn = dmalloc<uint8_t>(n * D.stride); g_wbytes += n * (U.stride + D.stride); q->slot.assign(nm * NEXP, -1); q->own.assign(q->P, -1); q->used.assign(q->P, 0); CK(cudaStreamCreate(&q->cs)); for (int i = 0; i < 2; i++) { CK(cudaEventCreateWithFlags(&q->ready[i], cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&q->idle[i], cudaEventDisableTiming)); } CK(cudaMallocHost(&q->h_sid, MAXS * NUSE * 4)); q->sid = dmalloc<int>(MAXS * NUSE);
        int s = 0; for (int e = 0; e < NEXP && s < q->P; e++) for (auto& l : m.L) if (l.kind == MOE && s < q->P) { CK(cudaMemcpy(q->up + s * U.stride, l.up.w + e * U.stride, U.stride, cudaMemcpyHostToDevice)); CK(cudaMemcpy(q->dn + s * D.stride, l.dn.w + e * D.stride, D.stride, cudaMemcpyHostToDevice)); q->own[s] = l.im * NEXP + e; q->slot[l.im * NEXP + e] = s++; }
        m.px = q; fprintf(stderr, "experts: %d of %d on the card, %.1f GB in RAM\n", q->P, nm * NEXP, g_hbytes / 1e9); }
    return m; }
static size_t g_sbytes = 0; template <class T> static T* smalloc(size_t n) { g_sbytes += n * sizeof(T); return dmalloc<T>(n); }
struct SLayer { float *hist = nullptr, *S = nullptr; __half *k = nullptr, *v = nullptr; };
struct Slot { std::vector<SLayer> L; int n_ctx; };
static void reset(Slot& s) { for (auto& l : s.L) if (l.S) { CK(cudaMemset(l.hist, 0, 3 * XBC * 4)); CK(cudaMemset(l.S, 0, (size_t)NHS * DST * HD * 4)); } }
static Slot new_slot(const Model& m, int n_ctx) { Slot s; s.n_ctx = n_ctx; for (auto& l : m.L) { SLayer x; if (l.kind == MAMBA) { x.hist = smalloc<float>(3 * XBC); x.S = smalloc<float>((size_t)NHS * DST * HD); } else if (l.kind == ATTN) { x.k = smalloc<__half>((size_t)n_ctx * 256); x.v = smalloc<__half>((size_t)n_ctx * 256); } s.L.push_back(x); } return s; }

// ---- profiling and dumps ----
static bool g_prof = false; static std::vector<std::pair<const char*, cudaEvent_t>> g_ev;
static void P(const char* l, cudaStream_t st) { if (!g_prof) return; cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, st); g_ev.push_back({l, e}); }
static std::map<std::string, std::vector<float>> g_dump; static bool g_dumping = false;
static void dump(const std::string& n, const float* p, size_t c, cudaStream_t st) { if (!g_dumping) return; CK(cudaStreamSynchronize(st)); std::vector<float> h(c); CK(cudaMemcpy(h.data(), p, c * 4, cudaMemcpyDeviceToHost)); g_dump[n] = h; }

// ZSTAT=1: how many values after ReLU^2 are not zero, and how many blocks of 32 / rows of 4 hold any
static std::map<std::string, std::array<double, 5>> g_z;
static void zstat(const char* n, const float* y, int rows, int K, cudaStream_t st) { static const bool on = getenv("ZSTAT"); if (!on) return; CK(cudaStreamSynchronize(st)); std::vector<float> h((size_t)rows * K); CK(cudaMemcpy(h.data(), y, h.size() * 4, cudaMemcpyDeviceToHost)); auto& z = g_z[n];
    for (int r = 0; r < rows; r++) { const float* v = &h[(size_t)r * K]; double e = 0, big = 0; float mx = 0; for (int k = 0; k < K; k++) { const float q = std::max(v[k], 0.f); mx = std::max(mx, q * q); } for (int k = 0; k < K; k++) { z[0]++; z[1] += v[k] > 0; const float q = std::max(v[k], 0.f); big += q * q > mx * 0.002f; } for (int k = 0; k < K; k += 32) { bool a = false; for (int j = 0; j < 32; j++) a |= v[k + j] > 0; z[2]++; z[3] += a; } z[4] += big; (void)e; } }
// ---- work buffers for up to Tmax rows. Buffers whose uses do not overlap share memory ----
struct Work { int Tmax; bool a16; size_t bytes = 0; float *emb, *X, *xn, *Y, *cv, *o, *out, *rl, *w, *ye, *yd, *q, *kv, *logits, *pm, *pl, *pacc, *gpart, *pv; int *pi, *ids, *slot, *perm; int4 *items, *h_items; Act aE, aI, aF, aS; float* h_emb; int *h_ids, *h_slot, *h_perm; size_t npart; void* ascr; size_t ascr_b; cublasHandle_t bl; SpA sA, sB, sP; SpQ sE, sS; int *sid, *h_sid; };
enum { MAXSPLIT = 240 };   // parts of the context per KV head while writing
static const int g_attn = getenv("PE_DATTN") ? atoi(getenv("PE_DATTN")) : 4, g_split = getenv("PE_DSPLIT") ? std::min(240, atoi(getenv("PE_DSPLIT"))) : 60;   // test switches: heads per thread (0 = old kernel), most parts
static Work new_work(const Model& m, int T) { Work p; T = std::max(T, 8); p.Tmax = T; { const char* v = getenv("PE_ACT8"); p.a16 = !(v && *v && atoi(v)); } auto F = [&](size_t n) { p.bytes += n * 4; return dmalloc<float>(n); }; auto A = [&](size_t K) { return Act{(uint4*)F(K / 2), F(K / 32)}; }; const size_t t = T, sl = t * NUSE;
    p.emb = F(t * E); p.X = F(t * E); p.xn = F(t * E); p.out = F(t * E * 2); p.rl = F(t * NEXP); p.w = F(sl); p.ids = (int*)F(sl); p.slot = (int*)F(sl); p.perm = (int*)F(sl); p.items = (int4*)F((sl / 6 + 6 * NEXP) * 4);
    const size_t mam = t * (PIN + XBC + DI), moe = sl * E, att = t * (2 * HQ + 512); p.ascr_b = (size_t)384 << 20; float* b = F(std::max({mam, moe, att + p.ascr_b / 4 + 64})); p.Y = b; p.cv = b + t * PIN; p.o = p.cv + t * XBC; p.ye = p.yd = b; p.q = b; p.kv = b + t * HQ; p.ascr = b + att;   // one layer's step uses only one of the three
    p.aE = A(t * E); p.aI = A(t * HQ); p.aF = A(sl * FF); p.aS = A(t * SFF); if (g_sparse) { const size_t few = MAXS * NUSE; auto L = [&](size_t n) { return SpA{F(n), (uint16_t*)F(n / 2), (uint32_t*)F(n / 32)}; }; p.sA = L(few * FF); p.sB = L((size_t)MAXS * SFF); auto S = [&](size_t r, size_t K) { return SpQ{(uint4*)F(r * K / 8), F(r * K / 32), (uint4*)F(r * K / 8 * 7), (uint32_t*)F(r * ((K + 127) / 128))}; }; p.sE = S(sl, FF); p.sS = S(t, SFF); p.sP = L((size_t)NEXP * 16 * FF); p.sid = (int*)F(NEXP * 16); CK(cudaMallocHost(&p.h_sid, NEXP * 16 * 4)); } p.npart = 24u << 20; p.gpart = F(p.npart); p.logits = F((size_t)MAXS * m.nvocab); p.pm = F(MAXS * NH * MAXSPLIT); p.pl = F(MAXS * NH * MAXSPLIT); p.pacc = F(MAXS * NH * MAXSPLIT * 128); p.pv = F(MAXS * 256); p.pi = (int*)F(MAXS * 256);
    CK(cudaMallocHost(&p.h_emb, t * E * 4)); CK(cudaMallocHost(&p.h_ids, sl * 4)); CK(cudaMallocHost(&p.h_slot, sl * 4)); CK(cudaMallocHost(&p.h_perm, sl * 4)); CK(cudaMallocHost(&p.h_items, (sl / 6 + 6 * NEXP) * 16)); if (cublasCreate(&p.bl) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate"); return p; }
// cols > 0: the items are the columns 0 .. cols - 1; few of them: the work is also split along K and the parts are added
static void gemm(const Work& p, const QM& m, const Act& a, float* y, int nitems, const int4* items, const int* perm, cudaStream_t st, int cols, bool g32) {
    if (nitems <= 0) return; const int rt = (m.N + GR - 1) / GR; enum { GPART = 120 };
    int ks = 1, step = 0; float* o = y; const int chunks = (m.K + 127) / 128; const size_t n = (size_t)cols * m.N; if (cols && nitems * rt * 2 <= GPART) { step = std::max(1, (chunks * nitems * rt + GPART - 1) / GPART); ks = (chunks + step - 1) / step; step *= 4; if (ks > 1 && n * ks <= p.npart) o = p.gpart; else ks = 1; }
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; auto go = [&](auto g) { constexpr int G = decltype(g)::value; const int nb = nitems * rt * ks; if (p.a16) k_gemm<T, true, G><<<nb, 4 * G, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); else k_gemm<T, false, G><<<nb, 4 * G, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); };
        if (g32) go(std::integral_constant<int, 32>()); else go(std::integral_constant<int, 64>()); });
    if (ks > 1) k_gsum<<<(int)std::min<size_t>(g_nsm * 8, (n + 255) / 256), 256, 0, st>>>(p.gpart, ks, n, n, y); }
// experts with few tokens (prompt path, 16-bit activations, experts on the card): GEMV-style, the weights of a row group are decoded once and multiplied
// with the item's tokens. Same integer sums as k_gemm, other float order (relative 1.5e-7 against k_gemm). PE_GX = max tokens per expert (default 4, 0 = off, at most 8).
static int g_gx = [] { const char* v = getenv("PE_GX"); return std::min(8, v && *v ? atoi(v) : 4); }();
// k_gemvx handles types with one scale per record and no minimum (NSUB == 1, !HAS_MIN, e.g. IQ4_NL, Q8_0); for the others the tiles stay
static bool gemvx_ok(int type) { bool ok = false; visit(type, [&](auto tr) { typedef decltype(tr) T; ok = T::NSUB == 1 && !T::HAS_MIN; }); return ok; }
static void gemvx(const QM& m, const Act& a, float* y, int nitems, const int4* items, const int* perm, cudaStream_t st) { if (nitems <= 0) return;
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; if constexpr (T::NSUB == 1 && !T::HAS_MIN) { const int grid = std::min(nitems * (m.N / R) / 4 + 1, g_nsm * 8); k_gemvx<T, 2><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N); } }); }
// relu(y)^2 -> lists, lists x weights
static void spact(const float* y, int n, int K, const SpA& a, cudaStream_t st) { if (n <= 0) return; k_spact<<<std::min(n, g_nsm * 8), 512, 0, st>>>(y, n, K, a); }
static void spact(const float* y, int n, int K, const SpQ& a, cudaStream_t st) { if (n <= 0) return; k_spactq<<<std::min(n, g_nsm * 16), 128, 0, st>>>(y, n, K, a); }
static void spmm(const QM& m, const SpQ& a, float* y, int nitems, const int4* items, cudaStream_t st) { if (nitems <= 0) return; const int nt = m.N / 128; sp_visit(m.type, [&](auto q) { typedef decltype(q) Q; k_spq<Q, 2><<<nitems * nt, 256, 0, st>>>(m.w, m.stride, items, nt, a, y, m.K, m.N); }); }
static void spmv(const QM& m, const SpA& a, float* y, const int* ids, int rows, cudaStream_t st) { if (rows <= 0) return; const int b = rows * (m.N / 128); sp_visit(m.type, [&](auto q) { typedef decltype(q) Q; k_spmv<Q><<<std::min(b, g_nsm * 8), rows < 6 ? 512 : 128, 0, st>>>(m.w, m.stride, ids, rows, a, y, m.K, m.N); }); }
// experts with few tokens, prompt path (sparse, experts on the card): their rows go last and the down product runs as k_spmv (fp32 lists, only the columns of
// non-zero values) instead of k_spq's 128-row tiles. PE_SPD = max tokens per expert (default 16, 0 = off, at most 16)
static int g_spd = [] { const char* v = getenv("PE_SPD"); return std::min(16, v && *v ? atoi(v) : 16); }();
// expert up: the last piece of an expert with at most 32 tokens uses the 32-token tile, everything else the 64-token tile, at every batch size (same bits). PE_MIX=0 = off
static const bool g_mix = [] { const char* v = getenv("PE_MIX"); return !(v && *v && !atoi(v)); }();
static int make_items(int4* it, int n, int start, int cnt, int mat, int G) { for (int i = 0; i < cnt; i += G) it[n++] = make_int4(mat, start + i, std::min(G, cnt - i), 0); return n; }
static void embed(const Model& m, int tok, float* o) { if (tok < 0 || tok >= m.nvocab) throw std::runtime_error("token out of range"); ggml_get_type_traits((ggml_type)m.emb_type)->to_float(m.emb + (size_t)tok * m.emb_rb, o, E); }

// writing: make the experts of this step present, return their slots on the card
static const int* pool_need(XPool& q, const Layer& l, const int* ids, int* h_ids, int ns, cudaStream_t st) { CK(cudaMemcpyAsync(h_ids, ids, ns * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); q.clock++;
    for (int i = 0; i < ns; i++) { const int s = q.slot[l.im * NEXP + h_ids[i]]; if (s >= 0) { q.used[s] = q.clock; q.hit++; } }
    for (int i = 0; i < ns; i++) { const int x = l.im * NEXP + h_ids[i]; int s = q.slot[x]; if (s < 0) { q.miss++; s = (int)(std::min_element(q.used.begin(), q.used.end()) - q.used.begin()); if (q.own[s] >= 0) q.slot[q.own[s]] = -1; q.own[s] = x; q.slot[x] = s; q.used[s] = q.clock;
            CK(cudaMemcpyAsync(q.up + s * l.up.stride, l.up.w + h_ids[i] * l.up.stride, l.up.stride, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(q.dn + s * l.dn.stride, l.dn.w + h_ids[i] * l.dn.stride, l.dn.stride, cudaMemcpyHostToDevice, st)); } q.h_sid[i] = s; }
    CK(cudaMemcpyAsync(q.sid, q.h_sid, ns * 4, cudaMemcpyHostToDevice, st)); return q.sid; }
// keep[i] >= 0: the i-th missing expert is used so much that it takes over this slot, whose expert had its turn in group 0
// a prompt batch: ord = its experts, the first `res` are on the card; at[g] = first item of group g (0 = the resident ones, then SG missing experts each). run(first item, items)
template <class F> static void pool_run(XPool& q, uint8_t* dst, const QM& m, const std::vector<int>& ord, int res, const std::vector<int>& at, const std::vector<int>& keep, cudaStream_t st, F&& run) { const int ng = (int)at.size() - 1;
    auto copy = [&](int g) { if (g >= ng) return; const int h = g & 1; CK(cudaStreamWaitEvent(q.cs, q.idle[h], 0)); for (int j = 0; j < XPool::SG; j++) { const size_t i = res + (size_t)(g - 1) * XPool::SG + j; if (i < ord.size()) CK(cudaMemcpyAsync(dst + (q.P + h * XPool::SG + j) * m.stride, m.w + ord[i] * m.stride, m.stride, cudaMemcpyHostToDevice, q.cs)); } CK(cudaEventRecord(q.ready[h], q.cs)); };
    copy(1); copy(2); if (at[1] > at[0]) run(at[0], at[1] - at[0]);
    for (int g = 1; g < ng; g++) { const int h = g & 1; CK(cudaStreamWaitEvent(st, q.ready[h], 0)); run(at[g], at[g + 1] - at[g]); for (int j = 0; j < XPool::SG; j++) { const size_t i = (size_t)(g - 1) * XPool::SG + j; if (i < keep.size() && keep[i] >= 0) CK(cudaMemcpyAsync(dst + keep[i] * m.stride, dst + (q.P + h * XPool::SG + j) * m.stride, m.stride, cudaMemcpyDeviceToDevice, st)); } CK(cudaEventRecord(q.idle[h], st)); copy(g + 2); } }

#include "helpers.cuh"
// nseq == 1: T tokens of slot sl[0] from position pos[0]; nseq > 1: one token of each slot. T == 1 or nseq > 1 runs the GEMV kernels, else the GEMMs. Leaves the residual rows in p.X and the pending update in the return value
// rows != nullptr: the caller needs the last prompt token only (need) or none (!need); the last layers skip the others and *rows says how many rows are left in p.X.
// The last layer is a MoE layer: every token for itself, no state, so it and ssm_out of the layer below matter only for rows whose logits are read
static Res forward(Model& m, Work& p, Slot* const* sl, const int* pos, int nseq, int T, const int* toks, cudaStream_t st, int* rows = nullptr, bool need = true) {
    int n = nseq > 1 ? nseq : T; const int T0 = T; bool tail = false; const bool can = rows && n != nseq && m.nl > 2 && m.L[m.nl - 1].kind == MOE && m.L[m.nl - 2].kind == MAMBA && !g_dumping; if (rows) *rows = can ? need : n; const bool dec = n == nseq; const int a16 = !dec && p.a16, g1 = g_nsm * 16; if (n > p.Tmax) throw std::runtime_error("batch too large"); for (int s = 0; s < nseq; s++) if (pos[s] + (nseq > 1 ? 1 : T) > sl[s]->n_ctx) throw std::runtime_error("context full");
    if (n < 64) for (int c = 0; c < n; c++) embed(m, toks[c], p.h_emb + (size_t)c * E); else parfor((n + 63) / 64, [&](int b) { for (int c = b * 64; c < std::min(n, b * 64 + 64); c++) embed(m, toks[c], p.h_emb + (size_t)c * E); });
    CK(cudaMemcpyAsync(p.X, p.h_emb, (size_t)n * E * 4, cudaMemcpyHostToDevice, st)); int nd = 0, ne = 0, nq = 0; int4 *ei = p.items, *eq = nullptr; if (!dec) { nd = make_items(p.h_items, 0, 0, T, 0, 64); if (g_sparse) { eq = p.items + nd; nq = make_items(p.h_items + nd, 0, 0, T, 0, 64); nd += nq; } CK(cudaMemcpyAsync(p.items, p.h_items, nd * 16, cudaMemcpyHostToDevice, st)); ei += nd; nd -= nq; } int4* hei = p.h_items + nd + nq;
    auto dense = [&](const QM& q, const Act& a, float* y) { if (dec) gemv_nc(q, a, y, n, st); else gemm(p, q, a, y, nd, p.items, nullptr, st, tail ? 0 : T, false); }; auto ks = [&](const QM& q) { return dec ? q.ks : 1; };
    for (int s = 0; s < nseq; s++) g_help.cut(sl[s], pos[s]); int ia = 0; if (!dec && !g_help.c.empty()) { std::vector<std::pair<__half*, __half*>> kv; for (auto& x : sl[0]->L) if (x.k) kv.push_back({x.k, x.v}); g_help.begin(sl[0], kv, pos[0], T, st); }
    P("start", st); Res u{}; int gn = std::min(n, g_nsm * 2);
    for (int il = 0; il < m.nl; il++) { Layer& l = m.L[il]; const std::string sn = "-" + std::to_string(il);
        if (tail) { CK(cudaMemcpyAsync(p.X, p.X + (size_t)(T - 1) * E, E * 4, cudaMemcpyDeviceToDevice, st)); u.o += (size_t)(T - 1) * E; n = T = gn = nq = 1; CK(cudaMemcpyAsync(p.items, p.h_items + 1, 32, cudaMemcpyHostToDevice, st)); }   // from here on row 0 is the last token
        k_addnorm<<<gn, 672, 0, st>>>(p.X, u, l.norm, m.eps, n, p.aE.q, p.aE.s, l.kind == MOE ? p.xn : nullptr, a16); P("add+norm", st); if (il) dump("nemotron_h_block_out-" + std::to_string(il - 1), p.X + (size_t)(n - 1) * E, E, st);
        if (l.kind == MAMBA) { SeqP h{}, S{}; for (int s = 0; s < nseq; s++) { h.p[s] = sl[s]->L[il].hist; S.p[s] = sl[s]->L[il].S; }
            dense(l.in, p.aE, p.Y); P("ssm_in", st); k_conv<<<std::min(g1, n * (XBC / 128)), 128, 0, st>>>(p.Y, h, nseq, l.cw, l.cb, n, p.cv); if (!dec) k_hist<<<XBC / 128, 128, 0, st>>>(p.Y, h.p[0], T); P("conv", st);
            k_ssm<<<NHS * nseq, 256, 0, st>>>(p.cv, p.Y, S, nseq, nseq > 1 ? 1 : T, l.A, l.dtb, l.sd, p.o); P("ssm", st); k_ssmout<<<std::min(g_nsm * 8, n * NGR), 256, 0, st>>>(p.o, p.Y, l.nw, m.eps, n, p.aI.q, p.aI.s, a16); P("ssm norm", st);
            if (can && il == m.nl - 2) { if (!need) break; CK(cudaStreamSynchronize(st)); p.h_items[0] = make_int4(0, T - 1, 1, 0); p.h_items[1] = p.h_items[2] = make_int4(0, 0, 1, 0); CK(cudaMemcpyAsync(p.items, p.h_items, 16, cudaMemcpyHostToDevice, st)); tail = true; nd = 1; eq = p.items + 1; ei = p.items + 3; hei = p.h_items + 3; }
            dense(l.out, p.aI, p.out); P("ssm_out", st); u = {p.out, ks(l.out)};
        } else if (l.kind == ATTN) { KvP a{}; int mx = 0; for (int s = 0; s < nseq; s++) { a.k[s] = sl[s]->L[il].k; a.v[s] = sl[s]->L[il].v; a.pos[s] = pos[s]; mx = std::max(mx, pos[s] + 1); }
            dense(l.q, p.aE, p.q); P("attn_q", st); if (l.kv.ks != 1) throw std::runtime_error("kv split"); dense(l.kv, p.aE, p.kv); k_kvput<<<std::min(g1, n * 2), 128, 0, st>>>(p.kv, a, nseq, nseq > 1 ? n : T); P("attn_kv", st); const float sc = 1.f / sqrtf(128.f);
            if (dec) { const int ns = g_attn ? std::min(g_split, (mx + 63) / 64) : std::min(32, (mx + 127) / 128); if (!g_attn) k_dattn<<<2 * ns * n, 256, 0, st>>>(p.q, a, ns, sc, p.pm, p.pl, p.pacc); else if (g_attn == 8) k_dattn3<8><<<2 * ns * n, 32, 0, st>>>(p.q, a, ns, sc, p.pm, p.pl, p.pacc); else k_dattn3<4><<<2 * ns * n, 64, 0, st>>>(p.q, a, ns, sc, p.pm, p.pl, p.pacc); k_dattn_fin<<<NH * n, 128, 0, st>>>(p.pm, p.pl, p.pacc, ns, p.aI.q, p.aI.s); }
            else { float* o = p.kv + (size_t)T * 512; o = (float*)(((uintptr_t)o + 255) & ~(uintptr_t)255); const size_t used = (char*)(o + (size_t)T * HQ) - (char*)p.q; char* sp = (char*)p.q + ((used + 255) & ~(size_t)255); const size_t cap = ((size_t)p.Tmax * (2 * HQ + 512)) * 4 + p.ascr_b; const int n_ctx = sl[0]->n_ctx;
                if (T < 16) eng::attn_prefill2(p.q, a.k[0], a.v[0], NH, NKV, T, pos[0], 0, n_ctx, sc, o, st); else if (!g_help.run(ia++, p.q, a.k[0], a.v[0], pos[0], T, n_ctx, sc, o, sp, cap - (sp - (char*)p.q), st)) eng::attn_prefill_gemm32(p.q, a.k[0], a.v[0], NH, NKV, T, pos[0], 0, n_ctx, sc, o, sp, cap - (sp - (char*)p.q), st); k_act<<<g1, 128, 0, st>>>(o, T * HQ, p.aI.q, p.aI.s, a16); }
            P("attention", st); dense(l.out, p.aI, p.out); P("attn_out", st); u = {p.out, ks(l.out)};
        } else {
            if (dec) k_fgemv<<<std::min(g1, NEXP * n), 128, 0, st>>>(l.router, p.xn, p.rl, E, NEXP, n); else { cublasSetStream(p.bl, st); const float one = 1.f, zero = 0.f; if (cublasSgemm(p.bl, CUBLAS_OP_T, CUBLAS_OP_N, NEXP, T, E, &one, l.router, E, p.xn, E, &zero, p.rl, NEXP) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("sgemm"); }
            k_route<<<std::min(g1, (n + 3) / 4), 128, 0, st>>>(p.rl, l.bias, m.wscale, n, p.ids, p.w); P("router", st); const int ns = n * NUSE; bool g32 = false; int nx = 0, nb = ns, spd = 0; XPool* q = m.px.get(); QM U = l.up, D = l.dn; if (q) { U.w = q->up; D.w = q->dn; } const int* eid = p.ids; std::vector<int> ord, at1, at2, keep; int res = 0;
            if (dec) { if (q) { eid = pool_need(*q, l, p.ids, p.h_ids, ns, st); P("experts fetch", st); } gemv(U, p.aE, p.ye, st, eid, ns, NUSE); P("experts up", st); }
            else { CK(cudaMemcpyAsync(p.h_ids, p.ids, ns * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); P("ids to host", st); g32 = T0 < 1536; int cnt[NEXP + 1] = {}, at[NEXP]; for (int i = 0; i < ns; i++) cnt[p.h_ids[i] + 1]++; for (int e = 0; e < NEXP; e++) cnt[e + 1] += cnt[e]; spd = g_sparse && !q ? g_spd : 0; int beg[NEXP]; auto num = [&](int e) { return cnt[e + 1] - cnt[e]; };
                if (spd) { nb = 0; for (int e = 0; e < NEXP; e++) { beg[e] = nb; if (num(e) > spd) nb += num(e); } int r = nb; for (int e = 0; e < NEXP; e++) if (num(e) > 0 && num(e) <= spd) { beg[e] = r; for (int c = 0; c < num(e); c++) p.h_sid[r - nb + c] = e; r += num(e); } } else for (int e = 0; e < NEXP; e++) beg[e] = cnt[e];   // spd: rows of experts with 1..spd tokens last
                for (int e = 0; e < NEXP; e++) at[e] = beg[e];
                for (int i = 0; i < ns; i++) { const int k = at[p.h_ids[i]]++; p.h_slot[i] = k; p.h_perm[k] = i / NUSE; } ne = 0;
                if (q) { for (int e = 0; e < NEXP; e++) if (cnt[e + 1] > cnt[e] && q->slot[l.im * NEXP + e] >= 0) ord.push_back(e); res = ord.size(); for (int e = 0; e < NEXP; e++) if (cnt[e + 1] > cnt[e] && q->slot[l.im * NEXP + e] < 0) ord.push_back(e); q->streamed += ord.size() - res; q->clock++;
                    std::vector<int> mi, vi; for (size_t i = res; i < ord.size(); i++) mi.push_back(i); for (int e = 0; e < NEXP; e++) if (const int s = q->slot[l.im * NEXP + e]; s >= 0) { vi.push_back(e); if (num(e) * NEXP >= ns) q->used[s] = q->clock; }
                    std::sort(mi.begin(), mi.end(), [&](int a, int b) { return num(ord[a]) > num(ord[b]); }); std::sort(vi.begin(), vi.end(), [&](int a, int b) { return num(a) < num(b); }); keep.assign(ord.size() - res, -1);
                    for (size_t k = 0; k < mi.size() && k < vi.size() && num(ord[mi[k]]) > num(vi[k]) * 3 / 2 + 1; k++) keep[mi[k] - res] = q->slot[l.im * NEXP + vi[k]]; } else for (int e = 0; e < NEXP; e++) ord.push_back(e);
                auto list = [&](int4* it, int G, std::vector<int>& at) { int n = 0; at.assign(1, 0); for (size_t i = 0; i < ord.size(); i++) { const int e = ord[i], j = (int)i - res; if (q && j >= 0 && j % XPool::SG == 0) at.push_back(n); n = make_items(it, n, beg[e], cnt[e + 1] - cnt[e], !q ? e : j < 0 ? q->slot[l.im * NEXP + e] : q->P + (1 + j / XPool::SG & 1) * XPool::SG + j % XPool::SG, G); } at.push_back(n); return n; };
                const bool gx = g_gx > 0 && p.a16 && g32 && !q && U.F == 1 && gemvx_ok(U.type); int nv = 0;   // tiles first, then one GEMV item per expert with 1..g_gx tokens
                const bool mix = g_mix && g_sparse && !q; int n64 = 0;
                if (mix) { auto big = [&](int e) { const int c = num(e), k = c & ~63; return gx && c <= g_gx ? 0 : c - k > 32 ? c : k; };
                    for (int e = 0; e < NEXP; e++) ne = make_items(hei, ne, beg[e], big(e), e, 64); n64 = ne;
                    for (int e = 0; e < NEXP; e++) if (const int k = big(e), c = num(e); c > k && !(gx && c <= g_gx)) ne = make_items(hei, ne, beg[e] + k, c - k, e, 32);
                    if (gx) for (int e = 0; e < NEXP; e++) if (const int c = num(e); c > 0 && c <= g_gx) { ne = make_items(hei, ne, beg[e], c, e, 8); nv++; } }
                else if (gx) { for (int e = 0; e < NEXP; e++) if (cnt[e + 1] - cnt[e] > g_gx) ne = make_items(hei, ne, beg[e], cnt[e + 1] - cnt[e], e, 32); const int nt = ne;
                    for (int e = 0; e < NEXP; e++) if (const int c = cnt[e + 1] - cnt[e]; c > 0 && c <= g_gx) ne = make_items(hei, ne, beg[e], c, e, 8); nv = ne - nt; }
                else ne = list(hei, g32 ? 32 : 64, at1);
                CK(cudaMemcpyAsync(p.slot, p.h_slot, ns * 4, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(p.perm, p.h_perm, ns * 4, cudaMemcpyHostToDevice, st)); nx = 0; if (spd) { for (int e = 0; e < NEXP; e++) if (num(e) > spd) nx = make_items(hei + ne, nx, beg[e], num(e), e, 64); if (ns > nb) CK(cudaMemcpyAsync(p.sid, p.h_sid, (ns - nb) * 4, cudaMemcpyHostToDevice, st)); } else if (g_sparse) nx = list(hei + ne, 64, at2); CK(cudaMemcpyAsync(ei, hei, (ne + nx) * 16, cudaMemcpyHostToDevice, st)); P("group", st);
                auto run = [&](int a, int k) { gemm(p, U, p.aE, p.ye, k, ei + a, p.perm, st, 0, g32); }; if (q) pool_run(*q, q->up, l.up, ord, res, at1, keep, st, run); else if (mix) { gemm(p, U, p.aE, p.ye, n64, ei, p.perm, st, 0, false); gemm(p, U, p.aE, p.ye, ne - nv - n64, ei + n64, p.perm, st, 0, true); if (nv) gemvx(U, p.aE, p.ye, nv, ei + ne - nv, p.perm, st); } else if (gx) { run(0, ne - nv); gemvx(U, p.aE, p.ye, nv, ei + ne - nv, p.perm, st); } else run(0, ne); P("experts up", st); }
            zstat("experts", p.ye, ns, FF, st); if (g_sparse) { if (dec) spact(p.ye, ns, FF, p.sA, st); else { spact(p.ye, nb, FF, p.sE, st); if (ns > nb) spact(p.ye + (size_t)nb * FF, ns - nb, FF, p.sP, st); } } else k_relu2<<<std::min(g1, ns * FF / 128), 128, 0, st>>>(p.ye, ns * FF, p.aF.q, p.aF.s, a16); P("relu2", st);
            dense(l.sup, p.aE, p.ye); zstat("shared", p.ye, n, SFF, st); if (g_sparse && !dec) spact(p.ye, n, SFF, p.sS, st); else if (g_sparse) spact(p.ye, n, SFF, p.sB, st); else k_relu2<<<std::min(g1, n * SFF / 128), 128, 0, st>>>(p.ye, n * SFF, p.aS.q, p.aS.s, a16); P("shared up", st);   // p.ye again: the experts' values are activations by now
            if (g_sparse) { if (dec) spmv(D, p.sA, p.yd, eid, ns, st); else { auto run = [&](int a, int k) { spmm(D, p.sE, p.yd, k, ei + ne + a, st); }; if (q) pool_run(*q, q->dn, l.dn, ord, res, at2, keep, st, run); else { run(0, nx); if (ns > nb) spmv(D, p.sP, p.yd + (size_t)nb * D.N, p.sid, ns - nb, st); } } } else if (dec) gemv(D, p.aF, p.yd, st, eid, ns, 1); else { auto run = [&](int a, int k) { gemm(p, D, p.aF, p.yd, k, ei + a, nullptr, st, 0, g32); }; if (q) pool_run(*q, q->dn, l.dn, ord, res, at1, keep, st, run); else run(0, ne); } P("experts down", st);
            for (size_t i = 0; i < keep.size(); i++) if (const int s = keep[i]; s >= 0) { const int x = l.im * NEXP + ord[res + i]; q->slot[q->own[s]] = -1; q->own[s] = x; q->slot[x] = s; q->used[s] = q->clock; }
            if (g_sparse) { if (dec) spmv(l.sdn, p.sB, p.out, nullptr, n, st); else spmm(l.sdn, p.sS, p.out, nq, eq, st); } else dense(l.sdn, p.aS, p.out); P("shared down", st); u = {p.out, ks(l.sdn), p.yd, dec ? nullptr : p.slot, p.w}; } }
    if (!dec) g_help.done(); CK(cudaGetLastError()); return u; }
// logits of the rows r0 .. r0 + nr - 1 -> p.logits (nr <= 4), best token of each -> p.pv / p.pi. first: the pending update of the last layer is still to be added (once per batch)
static void finish(Model& m, Work& p, const Res& u, int n, cudaStream_t st) { k_addnorm<<<std::min(n, g_nsm * 2), 672, 0, st>>>(p.X, u, m.onorm, m.eps, n, p.aE.q, p.aE.s, nullptr, 0); }
static void head(Model& m, Work& p, int r0, int nr, cudaStream_t st) { const Act a{p.aE.q + (size_t)r0 * (E / 32) * 4, p.aE.s + (size_t)r0 * (E / 32)}; gemv_nc(m.out, a, p.logits, nr, st); P("lm_head", st); for (int c = 0; c < nr; c++) k_argmax<<<256, 256, 0, st>>>(p.logits + (size_t)c * m.nvocab, m.nvocab, p.pv + c * 256, p.pi + c * 256); P("argmax", st); }
#ifndef CQ_NO_MAIN
#include "main.hpp"
#endif
