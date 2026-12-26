/* SPDX-License-Identifier: MPL-2.0 */ // engine_nemo.cu - the pe:: engine API (engine_api.h) on top of engine.cuh. Settings besides those of engine.cuh:
//   PE_EXP_MB        experts on the card, MB (default: what is left beside weights, context pool and buffers, minus PE_VRAM_MARGIN_MB=300)
//   PE_USAGE_FILE    expert counts, read at the start and saved (default ~/.local/state/tenseries/MODELFILE.usage; "-": none)
//   PE_PROMOTE=1     most experts moved to the card between two decode steps (0: the placement of the start stays)
#include "engine.cuh"
#include "engine_api.h"
#include <cuda.h>
#include <sys/stat.h>
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "CU %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
// exact top-NTK of the logits, one block of 1024 threads per sequence: radix select on order-preserving integers; ties at the edge: any (from the Cascade engine)
enum { NTK = 256 };
__global__ void k_topk(const float* __restrict__ l, int n, float* __restrict__ ov, int* __restrict__ oi) { l += (size_t)blockIdx.x * n; ov += blockIdx.x * NTK; oi += blockIdx.x * NTK; __shared__ int hist[256]; __shared__ int cnt, tie; const int t = threadIdx.x; uint32_t pre = 0; int need = NTK;
    NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { if (t < 256) hist[t] = 0; __syncthreads();
        NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = fkey(l[i]); if (sh == 24 || (v >> (sh + 8)) == pre) atomicAdd(&hist[(v >> sh) & 255], 1); }
        __syncthreads(); int d = 255, r = need; NOUNROLL while (d > 0 && hist[d] < r) { r -= hist[d]; d--; } need = r; pre = pre << 8 | d; __syncthreads(); }
    if (t == 0) { cnt = 0; tie = 0; } __syncthreads();
    NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = fkey(l[i]); if (v > pre || (v == pre && atomicAdd(&tie, 1) < need)) { const int o = atomicAdd(&cnt, 1); ov[o] = l[i]; oi[o] = i; } } }
// ---- context pool: 2 MB chunks of card memory shared by all slots, mapped into a slot's address ranges as its sequence grows (as in the Cascade engine).
// Per attention layer three ranges: keys and values with 512 bytes per token, index keys with 256. Whoever unmaps must have no kernel running on the slot
static const int BPT[3] = {HD * 2, HD * 2, IDIM * 2};
static struct Pool { size_t gran = 0; int na = 0, dev = 0; std::vector<CUmemGenericAllocationHandle> h; std::vector<int> free;
    int per(size_t n, int k) const { return (int)((n * BPT[k] + gran - 1) / gran); } int need(size_t n) const { return na * (2 * per(n, 0) + per(n, 2)); }
    int tokens(int c) const { const size_t u = gran / BPT[0]; size_t a = 0; while (need((a + 1) * u) <= c) a++; return (int)std::min<size_t>(a * u, 1 << 30); }
    void init(int layers, size_t tok) { na = layers; CK(cudaGetDevice(&dev)); CK(cudaFree(0)); CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev; DK(cuMemGetAllocationGranularity(&gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); h.resize(need(tok));
        for (size_t i = 0; i < h.size(); i++) { if (cuMemCreate(&h[i], gran, &p, 0) != CUDA_SUCCESS) throw std::runtime_error("not enough card memory for a context pool of " + std::to_string(tok) + " tokens"); free.push_back((int)(h.size() - 1 - i)); } }
    void map(CUdeviceptr p, int x) { DK(cuMemMap(p, gran, 0, h[x], 0)); CUmemAccessDesc a = {}; a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; DK(cuMemSetAccess(p, gran, &a, 1)); } } g_kv;
struct Range { CUdeviceptr p; int k; std::vector<int> ch; };
namespace pe {
struct Shot { int pos; std::vector<uint8_t> d; };   // immutable once the worker is done, so slots can share them
// a snapshot is copied to dstage on the card first; this thread brings it to host memory. Whoever reads a snapshot or uses the stages waits for it first
static struct SnapWorker { std::thread th; void wait() { if (th.joinable()) th.join(); } ~SnapWorker() { wait(); } } SW; static uint8_t *dstage, *stage; static size_t rec_bytes; static cudaStream_t snst;
enum { MAXSN = 8, FEW = 3 };   // most snapshots of a slot; up to FEW prompt tokens go through single decode steps
static Model M; static Work W; static CpuExperts CX; static std::vector<Seq> S; static std::vector<std::vector<Range>> KV; static std::vector<std::vector<std::shared_ptr<Shot>>> SN; static int C = 0, PoolTok = 0, g_promote = 0; static float *hv, *dv; static int *hi, *di; static std::unique_ptr<gguf::File> F1; static std::string name, usage; static std::vector<int> g_missed; static uint64_t g_uses = 0, g_miss = 0, g_aged = 0; static std::mutex g_use_mu;
int n_vocab() { return M.nv; } int max_slots() { return S.size(); } int n_ctx() { return C; } int prefill_batch() { return W.B; } int topk_count() { return NTK; } const char* model_name() { return name.c_str(); } int n_embd() { return E; }
template <class Fn> static void parts(Seq& s, Fn f) { for (auto& z : s.z) if (z.S) { f(z.hist, (size_t)HISTB); f(z.S, (size_t)SB); f(z.pend, (size_t)PENDB); } }   // recurrent state: every part that is not indexed by position
static std::string usage_path(const char* model) { if (const char* e = getenv("PE_USAGE_FILE")) return !strcmp(e, "-") ? "" : e; const char* h = getenv("HOME"); if (!h) return ""; std::string d = std::string(h) + "/.local"; for (const char* x : {"", "/state", "/tenseries"}) { d += x; mkdir(d.c_str(), 0755); } const char* b = strrchr(model, '/'); return d + "/" + (b ? b + 1 : model) + ".usage"; }
bool init(const char* path, int pool_tokens, int slot_ctx, int slots) try {
    CK(cudaSetDevice(0)); if (slots < 1 || slots > MAXSEQ) throw std::runtime_error("1 to 4 slots"); if (pool_tokens < 4096) throw std::runtime_error("the context pool needs at least 4096 tokens"); cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0); ggml_cpu_init(); F1.reset(new gguf::File(path)); M = load(*F1, false); rec_bytes = snap_bytes(M); g_ram_later = rec_bytes * MAXSN * slots + ((size_t)512 << 20); int na = 0; for (auto& l : M.L) na += !l.rec;
    g_kv.init(na, pool_tokens); PoolTok = g_kv.tokens(g_kv.h.size()); C = std::min(slot_ctx > 0 ? std::min(slot_ctx, PoolTok) : PoolTok, 1 << 20);
    for (int i = 0; i < slots; i++) { Seq s; s.cap = C; std::vector<Range> kv; auto range = [&](int k) { Range r; r.k = k; DK(cuMemAddressReserve(&r.p, (size_t)g_kv.per(C, k) * g_kv.gran, g_kv.gran, 0, 0)); kv.push_back(r); return (__half*)r.p; };
        for (auto& l : M.L) { State z; if (l.rec) { z.hist = (float*)dmalloc<uint8_t>(HISTB); z.S = (float*)dmalloc<uint8_t>(SB); z.pend = (float*)dmalloc<uint8_t>(PENDB); } else { z.K = range(0); z.V = range(1); z.ik = range(2); } s.z.push_back(z); } S.push_back(s); KV.push_back(kv); }
    SN.resize(slots); W = new_work(M, C, nullptr); W.hostlog = false; CK(cudaStreamCreate(&snst)); hv = hmalloc<float>(MAXSEQ * NTK); hi = hmalloc<int>(MAXSEQ * NTK); dv = dmalloc<float>(MAXSEQ * NTK); di = dmalloc<int>(MAXSEQ * NTK); stage = hmalloc<uint8_t>(rec_bytes); dstage = dmalloc<uint8_t>(rec_bytes);
    // the experts get what is left of the card
    size_t fr, tot, cap; cudaMemGetInfo(&fr, &tot); const size_t margin = (size_t)envi("PE_VRAM_MARGIN_MB", 330) << 20, small = M.x.largest(), rest = fr > margin + small ? fr - margin - small : 0, st3 = 3 * stage_bytes(M); const int mb = envi("PE_EXP_MB", -1);
    if (rest >= M.x.packed() && mb < 0) cap = ~(size_t)0; else { if (rest < st3) throw std::runtime_error("not enough card memory: " + std::to_string(fr >> 20) + " MB free beside weights and context pool, " + std::to_string((st3 + margin + small) >> 20) + " MB needed; use a smaller context pool"); cap = mb >= 0 ? std::min((size_t)mb << 20, rest - st3) : rest - st3; }
    usage = usage_path(path); const bool have = !usage.empty() && access(usage.c_str(), R_OK) == 0; place_experts(M, cap, have ? usage.c_str() : nullptr); F1->release(); init_missing(M, W, &CX); calibrate(M, W); g_promote = envi("PE_PROMOTE", 1);
    if (const size_t av = mem_avail(), need = ((size_t)envi("PE_FREE_MB", 6144) << 20) + rec_bytes * MAXSN * slots; av < need) throw std::runtime_error("not enough RAM: " + std::to_string(av >> 20) + " MB available after loading, " + std::to_string(need >> 20) + " MB have to stay free or are kept for snapshots");
    name = getenv("PE_MODEL_NAME") ? getenv("PE_MODEL_NAME") : "nemochonk"; cudaMemGetInfo(&fr, &tot); const int all = M.x.L.size() * NX;
    fprintf(stderr, "engine: weights %.2f GB, experts on the card %d of %d (%.2f GB), in RAM %.2f GB, placement %s, context pool of %d tokens %.2f GB (%zu chunks), up to %d per slot, %d slots, batch %d, card free %.2f GB, RAM available %.1f GB, snapshot %.0f MB (host)\n", g_wbytes / 1e9, M.x.resident, all, M.x.card / 1e9, M.x.ram / 1e9, have ? "from the saved usage" : "without usage counts", PoolTok, g_kv.h.size() * g_kv.gran / 1e9, g_kv.h.size(), C, slots, W.B, fr / 1e9, mem_avail() / 1e9, rec_bytes / 1e6);
    if (W.cx) fprintf(stderr, "engine: missing expert %.3f ms per use on the CPU, %.3f ms per copy\n", W.cpu_ms, W.copy_ms); return true;
} catch (const std::exception& e) { fprintf(stderr, "engine: %s\n", e.what()); return false; }
Experts_ experts() { std::lock_guard<std::mutex> g(g_use_mu); return {M.x.resident, (int)M.x.L.size() * NX, (long long)M.x.card, (long long)M.x.ram, (long long)g_uses, (long long)(g_uses - g_miss), (long long)M.x.moved}; }
bool save_usage() { std::lock_guard<std::mutex> g(g_use_mu); return usage.empty() || !g_uses || M.x.save_use(usage); }
static int held(int s) { int k = 0; for (auto& r : KV[s]) k += r.ch.size(); return k; }
static void unmap(int s, int n) { for (auto& r : KV[s]) { const size_t c = n ? g_kv.per(n, r.k) : 0; while (r.ch.size() > c) { DK(cuMemUnmap(r.p + (r.ch.size() - 1) * g_kv.gran, g_kv.gran)); g_kv.free.push_back(r.ch.back()); r.ch.pop_back(); } } }
int kv_pool_tokens() { return PoolTok; } int kv_chunks() { return g_kv.h.size(); } int kv_free_chunks() { return g_kv.free.size(); } int kv_need(int n) { return g_kv.need(n); } int kv_free_tokens() { return g_kv.tokens(g_kv.free.size()); }
int kv_missing(int s, int n) { return std::max(0, g_kv.need(n) - held(s)) - (int)g_kv.free.size(); }
bool kv_ensure(int s, int n) { if (n > C || kv_missing(s, n) > 0) return false; for (auto& r : KV[s]) { const size_t c = g_kv.per(n, r.k); while (r.ch.size() < c) { const int x = g_kv.free.back(); g_kv.free.pop_back(); g_kv.map(r.p + r.ch.size() * g_kv.gran, x); r.ch.push_back(x); } } return true; }
void kv_use(int, int) {} void kv_balance() {} void residency(Residency* r) { *r = {M.nl, 0, PoolTok, 0, 0, 0, 0, 0, 0}; } void kv_slot_bytes(int s, long long* v, long long* r) { *v = held(s) * (long long)g_kv.gran; *r = 0; } Table table() { return {0, 0, true, true}; }
int resume_pos(int src, int common, int len) { if (!S[src].ok) return 0; if (common >= len) return len; int b = 0; for (auto& x : SN[src]) if (x->pos <= common) b = std::max(b, x->pos); return b; }
void resume(int d, int s, int pos) { CK(cudaStreamSynchronize(W.s0)); CK(cudaStreamSynchronize(W.s1)); Seq &D = S[d], &Q = S[s];
    if (pos == 0) { unmap(d, 0); reset(D, W.s0); D.hash.resize(1); SN[d].clear(); return; } if (d == s && D.ok && pos == D.pos) return;   // the live state
    if (d != s && (int)KV[d][0].ch.size() < g_kv.per(pos, 0)) { fprintf(stderr, "resume: slot %d has no room for %d tokens\n", d, pos); abort(); } std::shared_ptr<Shot> sn; for (auto& x : SN[s]) if (x->pos == pos) sn = x; if (!sn && (!Q.ok || pos != Q.pos)) { fprintf(stderr, "resume: no snapshot at %d\n", pos); abort(); }
    if (d != s) { for (size_t i = 0; i < KV[d].size(); i++) for (size_t o = 0, b = (size_t)pos * BPT[KV[d][i].k]; o < b; o += g_kv.gran) CK(cudaMemcpyAsync((void*)(KV[d][i].p + o), (const void*)(KV[s][i].p + o), std::min(g_kv.gran, b - o), cudaMemcpyDeviceToDevice, W.s0)); SN[d].clear(); for (auto& x : SN[s]) if (x->pos <= pos) SN[d].push_back(x); }
    if (sn) { SW.wait(); memcpy(stage, sn->d.data(), rec_bytes); size_t o = 0; parts(D, [&](void* p, size_t n) { CK(cudaMemcpyAsync(p, stage + o, n, cudaMemcpyHostToDevice, W.s0)); o += n; }); }
    else { std::vector<void*> b; parts(Q, [&](void* p, size_t) { b.push_back(p); }); size_t i = 0; parts(D, [&](void* p, size_t n) { CK(cudaMemcpyAsync(p, b[i++], n, cudaMemcpyDeviceToDevice, W.s0)); }); }
    CK(cudaStreamSynchronize(W.s0)); if (d == s) unmap(d, pos); else D.hash.assign(Q.hash.begin(), Q.hash.begin() + pos + 1); D.hash.resize(pos + 1); D.pos = pos; D.ok = true; auto& v = SN[d]; v.erase(std::remove_if(v.begin(), v.end(), [&](auto& x) { return x->pos > pos; }), v.end()); }
int kv_evict(int s, int chunks) { const int h = held(s); int pos = 0; for (auto& x : SN[s]) if (g_kv.need(x->pos) <= h - chunks) pos = std::max(pos, x->pos); if (pos >= S[s].pos) pos = 0; resume(s, s, pos); return pos; }   // cut to the latest restore point that is short enough, or empty it
void snapshot(int s) { const int pos = S[s].pos; if (!pos || !S[s].ok) return; auto& v = SN[s]; for (auto& x : v) if (x->pos == pos) return;
    if (v.size() >= MAXSN) { std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a->pos < b->pos; }); size_t k = 0; int g = 1 << 30; for (size_t i = 0; i + 2 < v.size(); i++) { const int w = v[i + 1]->pos - (i ? v[i - 1]->pos : 0); if (w < g) { g = w; k = i; } } v.erase(v.begin() + k); }   // drop the densest one, keep the last two
    SW.wait(); size_t o = 0; parts(S[s], [&](void* p, size_t n) { CK(cudaMemcpyAsync(dstage + o, p, n, cudaMemcpyDeviceToDevice, W.s0)); o += n; }); CK(cudaStreamSynchronize(W.s0)); auto x = std::make_shared<Shot>(); x->pos = pos; v.push_back(x);
    SW.th = std::thread([x] { cpu::rest(); CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(stage, dstage, rec_bytes, cudaMemcpyDeviceToHost, snst)); CK(cudaStreamSynchronize(snst)); x->d.assign(stage, stage + rec_bytes); }); }
static void top(int nc, float* v, int* i) { k_topk<<<nc, 1024, 0, W.s0>>>(W.logits, M.nv, dv, di); CK(cudaMemcpyAsync(hv, dv, nc * NTK * 4, cudaMemcpyDeviceToHost, W.s0)); CK(cudaMemcpyAsync(hi, di, nc * NTK * 4, cudaMemcpyDeviceToHost, W.s0)); CK(cudaStreamSynchronize(W.s0)); CK(cudaGetLastError()); memcpy(v, hv, nc * NTK * 4); memcpy(i, hi, nc * NTK * 4); }
static void counted(uint64_t uses, uint64_t miss, int tokens) { std::lock_guard<std::mutex> g(g_use_mu); g_uses += uses; g_miss += miss; g_aged += tokens; if (g_aged >= 65536) { M.x.age(0.5f); g_aged = 0; } }
// one decode step; experts that were missing in the last one move to the card first, so that its tokens were not delayed by that
static void step(Seq* const* q, const int* t, int nc) { if (g_promote && !g_missed.empty()) { std::lock_guard<std::mutex> g(g_use_mu); M.x.promote(g_missed, g_promote, W.s0); g_missed.clear(); } const int miss = decode(M, W, q, t, nc, 0, nullptr, nullptr, &g_missed); counted((uint64_t)nc * NU * M.x.L.size(), miss, nc); }
static void run(int s, const int* t, int n, int p0) { Seq* q = &S[s]; if (q->pos != p0) { fprintf(stderr, "prefill: slot %d is at %d, not %d\n", s, q->pos, p0); abort(); } if (n <= FEW) { for (int k = 0; k < n; k++) step(&q, t + k, 1); return; }
    const uint64_t a = W.n_hit, all = (uint64_t)n * NU * M.x.L.size(); prefill(M, W, *q, t, n); counted(all, all - (W.n_hit - a), n); }
void prefill(int s, const int* t, int n, int p0) { run(s, t, n, p0); }
// image tokens have ordinary positions, one after the other, so `rel` is not needed
void prefill_image(int s, const float* emb, const int*, int n, int p0) { Seq& q = S[s]; if (q.pos != p0) { fprintf(stderr, "prefill_image: slot %d is at %d, not %d\n", s, q.pos, p0); abort(); } const std::vector<int> id = image_ids(emb, n);
    for (int a = 0; a < n; a += W.B) { const int t = std::min(W.B, n - a); const uint64_t h = W.n_hit, all = (uint64_t)t * NU * M.x.L.size(); prefill(M, W, q, id.data() + a, t, emb + (size_t)a * E); counted(all, all - (W.n_hit - h), t); } }
void fetch_logits(int row, float* out) { CK(cudaMemcpy(out, W.logits + (size_t)row * M.nv, (size_t)M.nv * 4, cudaMemcpyDeviceToHost)); }
void prefill_topk(int s, const int* t, int n, int p0, float* v, int* i) { run(s, t, n, p0); top(1, v, i); }
void decode_topk(int nc, const int* sl, const int* t, const int* pos, float* v, int* i) { Seq* q[MAXSEQ]; for (int c = 0; c < nc; c++) { q[c] = &S[sl[c]]; if (q[c]->pos != pos[c]) { fprintf(stderr, "decode: slot %d is at %d, not %d\n", sl[c], q[c]->pos, pos[c]); abort(); } } step(q, t, nc); top(nc, v, i); }
}
