/* SPDX-License-Identifier: MPL-2.0 */ // engine_qwen4.cu - the pe:: engine API on top of qwen4.cu
#define QE_NO_MAIN
#include "qwen4.cu"
#include "engine_api.h"
#include "../../common/cpu.h"
#include "ramtable.hpp"
#include <atomic>
#include <chrono>
#include <fcntl.h>
#include <memory>
#include <thread>
#include <unistd.h>
// exact top-NTK of the logits, one block of 1024 threads per sequence: radix select on order-preserving integers; ties at the edge: any
enum { NTK = 256 };
__global__ void k_topk(const float* __restrict__ l, int n, float* __restrict__ ov, int* __restrict__ oi) { l += (size_t)blockIdx.x * n; ov += blockIdx.x * NTK; oi += blockIdx.x * NTK; __shared__ int hist[256]; __shared__ int cnt, tie; const int t = threadIdx.x; uint32_t pre = 0; int need = NTK;
    auto key = [&](int i) { const int b = __float_as_int(l[i]); return (uint32_t)(b ^ ((b >> 31) | 0x80000000)); };
    NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { if (t < 256) hist[t] = 0; __syncthreads();
        NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = key(i); if (sh == 24 || (v >> (sh + 8)) == pre) atomicAdd(&hist[(v >> sh) & 255], 1); }
        __syncthreads(); int d = 255, r = need; NOUNROLL while (d > 0 && hist[d] < r) { r -= hist[d]; d--; } need = r; pre = pre << 8 | d; __syncthreads(); }
    if (t == 0) { cnt = 0; tie = 0; } __syncthreads();
    NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = key(i); if (v > pre || (v == pre && atomicAdd(&tie, 1) < need)) { const int o = atomicAdd(&cnt, 1); ov[o] = l[i]; oi[o] = i; } } }
namespace pe {
struct Snap { int pos; std::vector<uint8_t> d; };
// a snapshot is copied to dstage on the card (< 1 ms); this thread brings it to host memory. Whoever reads a snapshot or uses the stages waits for it first
static struct SnapWorker { std::thread th; void wait() { if (th.joinable()) th.join(); } ~SnapWorker() { wait(); } } SW; static uint8_t* dstage; static cudaStream_t snst;
static Model M; static Pre Pb; static Work W; static std::vector<Slot> S; static std::vector<std::vector<int>> TK; static std::vector<std::vector<std::shared_ptr<Snap>>> SN;
static cudaStream_t st; static int C = 0, PoolTok = 0, VramTok = 0; static float* he; static float* hv; static int* hi; static float* dv; static int* di; static uint8_t* stage; static size_t snap_bytes; static std::unique_ptr<gguf::File> F1, F2; static RamTable& g_tab = *new RamTable; static std::string name;
int n_vocab() { return M.nvocab; } int max_slots() { return S.size(); } int n_ctx() { return C; } int prefill_batch() { return Pb.Tmax; } int topk_count() { return NTK; } const char* model_name() { return name.c_str(); }
// recurrent state of one slot: every part that is not indexed by position
template <class Fn> static void parts(Slot& s, Fn f) { for (auto& l : s.L) { if (l.S) { f(l.hist, 4 * (QKV + ZD) * 4); f(l.S, SHV * SD * SD * 4); f(l.pend, SHV * 2 * SD * 4); } else f(l.c.ik, KPOOL * IDIM * 4); } f(s.phist, 16 * HD * 4); }
bool init(const char* path, int pool_tokens, int slot_ctx, int slots) try {
    CK(cudaSetDevice(0)); const char* ng = getenv("PE_NGRAM"); if (!ng) throw std::runtime_error("PE_NGRAM (n-gram GGUF) is not set"); if (slots < 1 || slots > 4) throw std::runtime_error("1 to 4 slots");
    F1.reset(new gguf::File(path)); F2.reset(new gguf::File(ng)); init_tables(); M = load(*F1, *F2); { int na = 0; for (auto& l : M.L) na += !l.rec; const char* rg = getenv("PE_KV_RAM_GB"); g_kv.init(na, pool_tokens, rg && *rg ? atof(rg) : 0); const char* ra = getenv("PE_KV_RAM_ACTIVE"); g_kv.idle_only = g_kv.ram_max > 0 && ra && *ra && !atoi(ra); } PoolTok = g_kv.ram_max && !g_kv.idle_only ? g_kv.tokens(g_kv.h.size() + g_kv.ram_max) : pool_tokens; VramTok = pool_tokens; C = std::min(slot_ctx > 0 ? std::min(slot_ctx, PoolTok) : PoolTok, 1 << 20) & ~(KPOOL - 1);
    for (int i = 0; i < slots; i++) { S.push_back(new_slot(M, C)); reset(S[i]); } g_kv.slots = &S; TK.resize(slots); SN.resize(slots);
    W = new_work(M, C); init_side(); Pb = new_pre(M, 4096, C); CK(cudaStreamCreate(&st)); CK(cudaMallocHost(&he, 4 * 2 * E * 4)); CK(cudaMallocHost(&hv, 4 * NTK * 4)); CK(cudaMallocHost(&hi, 4 * NTK * 4)); dv = dmalloc<float>(4 * NTK); di = dmalloc<int>(4 * NTK);
    snap_bytes = 0; parts(S[0], [&](void*, size_t n) { snap_bytes += n; }); CK(cudaMallocHost(&stage, snap_bytes)); dstage = dmalloc<uint8_t>(snap_bytes); CK(cudaStreamCreate(&snst)); name = getenv("PE_MODEL_NAME") ? getenv("PE_MODEL_NAME") : "qwen4-35b-a3b";
    // The weights are on the card: free their RAM for the n-gram table. The token embeddings are still read from the file, for every token.
    const size_t en = (size_t)M.nvocab * E * 2, eo = (const uint8_t*)M.emb - F1->base; F1->release((const uint8_t*)M.emb, en);
    // The table stays in host memory as page cache; cold, every token costs ~14 disk reads (54 instead of 93 tok/s)
    madvise((void*)F2->base, F2->size, MADV_RANDOM); g_cold = true; g_tab.add(ng, F2->base, 0, F2->size); g_tab.add(path, F1->base, eo, en);
    if (!getenv("PE_NO_WARM")) g_tab.start(&g_cold, getenv("PE_NGRAM_WATCH_S") ? atoi(getenv("PE_NGRAM_WATCH_S")) : 60);
    size_t fr, tot; cudaMemGetInfo(&fr, &tot); fprintf(stderr, "engine: weights %.2f GB, KV pool of %d tokens %.2f GB (%zu chunks), up to %d per slot, %d slots, state %.2f GB, free %.2f GB, snapshot %.0f MB (host)\n", g_wbytes / 1e9, PoolTok, g_kv.h.size() * g_kv.gran / 1e9, g_kv.h.size(), C, slots, g_sbytes / 1e9, fr / 1e9, snap_bytes / 1e6); return true;
} catch (const std::exception& e) { fprintf(stderr, "engine: %s\n", e.what()); return false; }
int kv_pool_tokens() { return PoolTok; } int kv_chunks() { return g_kv.h.size() + (g_kv.idle_only ? 0 : g_kv.ram_max); } int kv_free_chunks() { return g_kv.free.size() + g_kv.ram_room(); } int kv_need(int ntok) { return g_kv.need(ntok); } int kv_free_tokens() { return std::min(PoolTok, g_kv.tokens(kv_free_chunks())); }
void kv_use(int s, int r) { g_kv.use(s, r); } void kv_balance() { if (g_kv.ram_max) g_kv.balance(); }
void residency(Residency* r) { const long long g = g_kv.gran; *r = {M.nl, 0, VramTok, !g_kv.ram_max ? 0 : g_kv.idle_only ? g_kv.tokens(g_kv.ram_max) : PoolTok - VramTok, g_kv.ram_live * g, g_kv.in * g, g_kv.out * g, g_kv.us, 0}; }
Table table() { return {(long long)g_tab.total, (long long)std::min(g_tab.have.load(), g_tab.total), g_tab.loaded && !g_cold, g_tab.room}; }
void kv_slot_bytes(int s, long long* v, long long* r) { *v = g_kv.nv[s] * (long long)g_kv.gran; *r = g_kv.nr[s] * (long long)g_kv.gran; }
int kv_missing(int s, int ntok) { int k = 0; for (auto& a : S[s].kv) k += std::max(0, g_kv.chunks(a.kind, ntok) - (int)a.ch.size()); return g_kv.idle_only ? k + g_kv.nr[s] - (int)g_kv.free.size() : k - kv_free_chunks(); }
bool kv_ensure(int s, int ntok) { return kv_map(S[s], ntok); }
static Snap* best(int s, int upto) { Snap* b = nullptr; for (auto& x : SN[s]) if (x->pos <= upto && (!b || x->pos > b->pos)) b = x.get(); return b; }
int resume_pos(int src, int common, int len) { if (common >= len) return len; const Snap* b = best(src, common); return b ? b->pos : 0; }
void resume(int d, int s, int pos) {
    if (pos == 0) { kv_unmap(S[d], 0); reset(S[d]); S[d].rp.clear(); SN[d].clear(); TK[d].clear(); return; }
    if (d == s && pos == (int)TK[d].size()) return;   // the live state
    if (d != s && S[d].cap < pos) { fprintf(stderr, "resume: slot %d has no room for %d tokens\n", d, pos); abort(); }
    std::shared_ptr<Snap> sn; for (auto& x : SN[s]) if (x->pos == pos) sn = x;
    if (d != s) { // copy the position-indexed cache, whole pools
        kv_dup(S[d], S[s], pos, st);
        TK[d].assign(TK[s].begin(), TK[s].begin() + pos); SN[d].clear(); for (auto& x : SN[s]) if (x->pos <= pos) SN[d].push_back(x); }   // snapshots are immutable and shared
    if (d != s) S[d].rp = S[s].rp; if (!S[d].rp.empty()) S[d].rp.resize(pos);
    CK(cudaStreamSynchronize(st));
    if (sn) { SW.wait(); memcpy(stage, sn->d.data(), snap_bytes); size_t o = 0; parts(S[d], [&](void* p, size_t n) { CK(cudaMemcpyAsync(p, stage + o, n, cudaMemcpyHostToDevice, st)); o += n; }); }
    else { std::vector<std::pair<void*, size_t>> a, b; parts(S[d], [&](void* p, size_t n) { a.push_back({p, n}); }); parts(S[s], [&](void* p, size_t n) { b.push_back({p, n}); }); for (size_t i = 0; i < a.size(); i++) CK(cudaMemcpyAsync(a[i].first, b[i].first, a[i].second, cudaMemcpyDeviceToDevice, st)); }
    CK(cudaStreamSynchronize(st)); if (d == s) kv_unmap(S[d], pos); TK[d].resize(pos); auto& v = SN[d]; v.erase(std::remove_if(v.begin(), v.end(), [&](auto& x) { return x->pos > pos; }), v.end()); }
// give at least `chunks` chunks of this slot back: cut it to its latest restore point that is short enough, or empty it. Returns the tokens it still holds
int kv_evict(int s, int chunks) { int held = 0; for (auto& a : S[s].kv) held += a.ch.size(); Snap* b = nullptr; for (auto& x : SN[s]) if (g_kv.need(x->pos) <= held - chunks && (!b || x->pos > b->pos)) b = x.get(); const int pos = b && b->pos < (int)TK[s].size() ? b->pos : 0; resume(s, s, pos); return pos; }
void snapshot(int s) { enum { MAXS = 10 }; const auto t0 = std::chrono::steady_clock::now(); struct L { decltype(t0) t; ~L() { if (getenv("PE_TIMES")) fprintf(stderr, "snapshot %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); } } lt{t0}; const int pos = TK[s].size(); if (!pos) return; auto& v = SN[s]; for (auto& x : v) if (x->pos == pos) return;
    if (v.size() >= MAXS) { std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a->pos < b->pos; }); size_t k = 0; int g = 1 << 30; for (size_t i = 0; i + 2 < v.size(); i++) { const int w = v[i + 1]->pos - (i ? v[i - 1]->pos : 0); if (w < g) { g = w; k = i; } } v.erase(v.begin() + k); }   // drop the densest one, keep the last two
    SW.wait(); size_t o = 0; parts(S[s], [&](void* p, size_t n) { CK(cudaMemcpyAsync(dstage + o, p, n, cudaMemcpyDeviceToDevice, st)); o += n; }); CK(cudaStreamSynchronize(st)); auto x = std::make_shared<Snap>(); x->pos = pos; v.push_back(x);
    int dev; CK(cudaGetDevice(&dev)); SW.th = std::thread([x, dev] { cpu::rest(); CK(cudaSetDevice(dev)); CK(cudaMemcpyAsync(stage, dstage, snap_bytes, cudaMemcpyDeviceToHost, snst)); CK(cudaStreamSynchronize(snst)); x->d.assign(stage, stage + snap_bytes); }); }
static void top(int nc, float* v, int* i) { k_topk<<<nc, 1024, 0, st>>>(W.logits, M.nvocab, dv, di); CK(cudaMemcpyAsync(hv, dv, nc * NTK * 4, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync(hi, di, nc * NTK * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); CK(cudaGetLastError()); memcpy(v, hv, nc * NTK * 4); memcpy(i, hi, nc * NTK * 4); }
// up to FEW tokens go through single decode steps (11 ms each; the smallest batch takes 40-47 ms)
enum { FEW = 3 };
int n_embd() { return E; }
// rotary positions of n more text tokens: after an image they go on from its largest row / column + 1
static int next_rope(const Slot& s) { const int3 l = s.rp.back(); return std::max(l.x, std::max(l.y, l.z)) + 1; }
static void rope_text(Slot& s, int n) { if (s.rp.empty()) return; int q = next_rope(s); for (int i = 0; i < n; i++, q++) s.rp.push_back(make_int3(q, q, q)); }
void prefill_image(int s, const float* emb, const int* rel, int n, int p0) { static const bool flat = getenv("PE_FLATPOS"); /* test control: wrong on purpose */ std::vector<int> fl; if (flat) { for (int i = 0; i < n; i++) fl.insert(fl.end(), 3, i); rel = fl.data(); } if ((int)TK[s].size() != p0) { fprintf(stderr, "prefill_image: slot %d is at %zu, not %d\n", s, TK[s].size(), p0); abort(); }
    auto& rp = S[s].rp; if (rp.empty()) for (int i = 0; i < p0; i++) rp.push_back(make_int3(i, i, i)); const int q = rp.empty() ? 0 : next_rope(S[s]); for (int i = 0; i < n; i++) rp.push_back(make_int3(q + rel[3 * i], q + rel[3 * i + 1], q + rel[3 * i + 2]));
    TK[s].insert(TK[s].end(), n, M.img); for (int b = 0; b < n; b += Pb.Tmax) { Pb.img = emb + (size_t)b * E; ::prefill(M, Pb, S[s], TK[s], p0 + b, std::min(Pb.Tmax, n - b), st); CK(cudaStreamSynchronize(st)); } Pb.img = nullptr; }
void prefill(int s, const int* t, int n, int p0) { if ((int)TK[s].size() != p0) { fprintf(stderr, "prefill: slot %d is at %zu, not %d\n", s, TK[s].size(), p0); abort(); } TK[s].insert(TK[s].end(), t, t + n); rope_text(S[s], n);
    if (n <= FEW) { for (int k = 0; k < n; k++) { if (g_cold) host_embed(M, TK[s], p0 + k, nullptr); host_embed(M, TK[s], p0 + k, he); CK(cudaMemcpyAsync(W.emb, he, 2 * E * 4, cudaMemcpyHostToDevice, st)); decode(M, W, S[s], p0 + k, st); CK(cudaStreamSynchronize(st)); } return; }
    ::prefill(M, Pb, S[s], TK[s], p0, n, st); CK(cudaStreamSynchronize(st)); }
void fetch_logits(int row, float* out) { CK(cudaMemcpy(out, W.logits + (size_t)row * M.nvocab, (size_t)M.nvocab * 4, cudaMemcpyDeviceToHost)); }
static const float *g_dx, *g_dr;
void prefill_topk(int s, const int* t, int n, int p0, float* v, int* i) { g_dx = W.X; g_dr = W.mix; prefill(s, t, n, p0); if (n > FEW) head(M, Pb, W, n - 1, st); top(1, v, i); }
void decode_topk(int nc, const int* sl, const int* t, const int* pos, float* v, int* i) { Slot* sp[4]; for (int c = 0; c < nc; c++) { auto& k = TK[sl[c]]; if ((int)k.size() != pos[c]) { fprintf(stderr, "decode: slot %d is at %zu, not %d\n", sl[c], k.size(), pos[c]); abort(); } k.push_back(t[c]); rope_text(S[sl[c]], 1); sp[c] = &S[sl[c]]; if (g_cold) host_embed(M, k, pos[c], nullptr); host_embed(M, k, pos[c], he + (size_t)c * 2 * E); }
    CK(cudaMemcpyAsync(nc == 1 ? W.emb : Pb.emb, he, (size_t)nc * 2 * E * 4, cudaMemcpyHostToDevice, st)); if (nc == 1) decode(M, W, *sp[0], pos[0], st); else if (nc == 2) decode_n<2>(M, Pb, W, sp, pos, st); else if (nc == 3) decode_n<3>(M, Pb, W, sp, pos, st); else decode_n<4>(M, Pb, W, sp, pos, st); top(nc, v, i); }
}
#include "draft.cuh"
