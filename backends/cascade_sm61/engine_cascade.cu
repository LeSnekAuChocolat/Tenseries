/* SPDX-License-Identifier: MPL-2.0 */ // engine_cascade.cu - the pe:: engine API on top of cascade.cu
#define CQ_NO_MAIN
#include "cascade.cu"
#include "engine_api.h"
#include <cuda.h>
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "CU %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
// exact top-NTK of the logits, one block of 1024 threads per sequence: radix select on order-preserving integers; ties at the edge: any
enum { NTK = 256 };
__global__ void k_topk(const float* __restrict__ l, int n, float* __restrict__ ov, int* __restrict__ oi) { l += (size_t)blockIdx.x * n; ov += blockIdx.x * NTK; oi += blockIdx.x * NTK; __shared__ int hist[256]; __shared__ int cnt, tie; const int t = threadIdx.x; uint32_t pre = 0; int need = NTK;
    auto key = [&](int i) { const int b = __float_as_int(l[i]); return (uint32_t)(b ^ ((b >> 31) | 0x80000000)); };
    NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { if (t < 256) hist[t] = 0; __syncthreads();
        NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = key(i); if (sh == 24 || (v >> (sh + 8)) == pre) atomicAdd(&hist[(v >> sh) & 255], 1); }
        __syncthreads(); int d = 255, r = need; NOUNROLL while (d > 0 && hist[d] < r) { r -= hist[d]; d--; } need = r; pre = pre << 8 | d; __syncthreads(); }
    if (t == 0) { cnt = 0; tie = 0; } __syncthreads();
    NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t v = key(i); if (v > pre || (v == pre && atomicAdd(&tie, 1) < need)) { const int o = atomicAdd(&cnt, 1); ov[o] = l[i]; oi[o] = i; } } }
// ---- KV pool: 2 MB chunks of card memory shared by all slots, mapped into a slot's address ranges as its sequence grows. Per attention layer one range for keys and one
// for values, 512 bytes per token each. Whoever unmaps must have no kernel running on the slot
static struct Pool { size_t gran = 0; int na = 0, dev = 0; std::vector<CUmemGenericAllocationHandle> h; std::vector<int> free;
    int per(size_t n) const { return (int)((n * 512 + gran - 1) / gran); } int need(size_t n) const { return 2 * na * per(n); } int tokens(int c) const { return (int)std::min<size_t>((size_t)(c / (2 * na)) * (gran / 512), 1 << 30); }
    void init(int layers, size_t tok) { na = layers; CK(cudaGetDevice(&dev)); CK(cudaFree(0)); CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev; DK(cuMemGetAllocationGranularity(&gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); h.resize(need(tok));
        for (size_t i = 0; i < h.size(); i++) { if (cuMemCreate(&h[i], gran, &p, 0) != CUDA_SUCCESS) throw std::runtime_error("not enough card memory for a KV pool of " + std::to_string(tok) + " tokens"); free.push_back((int)(h.size() - 1 - i)); } }
    void map(CUdeviceptr p, int x) { DK(cuMemMap(p, gran, 0, h[x], 0)); CUmemAccessDesc a = {}; a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; DK(cuMemSetAccess(p, gran, &a, 1)); } } g_kv;
struct Range { CUdeviceptr p; std::vector<int> ch; };
namespace pe {
struct Snap { int pos; std::vector<uint8_t> d; };
// a snapshot is copied to dstage on the card first; this thread brings it to host memory. Whoever reads a snapshot or uses the stages waits for it first
static struct SnapWorker { std::thread th; void wait() { if (th.joinable()) th.join(); } ~SnapWorker() { wait(); } } SW; static uint8_t *dstage, *stage; static size_t snap_bytes; static cudaStream_t st, snst;
static Model M; static Work W; static std::vector<Slot> S; static std::vector<std::vector<Range>> KV; static std::vector<std::vector<int>> TK; static std::vector<std::vector<std::shared_ptr<Snap>>> SN; static int C = 0, PoolTok = 0; static float *hv, *dv; static int *hi, *di; static std::unique_ptr<gguf::File> F1; static std::string name;
int n_vocab() { return M.nvocab; } int max_slots() { return S.size(); } int n_ctx() { return C; } int prefill_batch() { return W.Tmax; } int topk_count() { return NTK; } const char* model_name() { return name.c_str(); } int n_embd() { return E; }
template <class Fn> static void parts(Slot& s, Fn f) { for (auto& l : s.L) if (l.S) { f(l.hist, 3 * XBC * 4); f(l.S, (size_t)NHS * DST * HD * 4); } }   // recurrent state: every part that is not indexed by position
bool init(const char* path, int pool_tokens, int slot_ctx, int slots) try {
    CK(cudaSetDevice(0)); if (slots < 1 || slots > MAXS) throw std::runtime_error("1 to 4 slots"); F1.reset(new gguf::File(path)); init_tables(); M = load(*F1); int na = 0; for (auto& l : M.L) na += l.kind == ATTN; g_kv.init(na, pool_tokens); PoolTok = g_kv.tokens(g_kv.h.size()); C = std::min(slot_ctx > 0 ? std::min(slot_ctx, PoolTok) : PoolTok, 1 << 20);
    for (int i = 0; i < slots; i++) { Slot s; s.n_ctx = C; std::vector<Range> kv; auto range = [&] { Range r; DK(cuMemAddressReserve(&r.p, (size_t)g_kv.per(C) * g_kv.gran, g_kv.gran, 0, 0)); kv.push_back(r); return (__half*)r.p; };
        for (auto& l : M.L) { SLayer x; if (l.kind == MAMBA) { x.hist = smalloc<float>(3 * XBC); x.S = smalloc<float>((size_t)NHS * DST * HD); } else if (l.kind == ATTN) { x.k = range(); x.v = range(); } s.L.push_back(x); } reset(s); S.push_back(s); KV.push_back(kv); }
    TK.resize(slots); SN.resize(slots); W = new_work(M, getenv("PE_BATCH") ? std::min(8192, std::max(256, atoi(getenv("PE_BATCH")))) : 4096); g_help.init(na, W.Tmax); CK(cudaStreamCreate(&st)); CK(cudaStreamCreate(&snst)); CK(cudaMallocHost(&hv, MAXS * NTK * 4)); CK(cudaMallocHost(&hi, MAXS * NTK * 4)); dv = dmalloc<float>(MAXS * NTK); di = dmalloc<int>(MAXS * NTK);
    snap_bytes = 0; parts(S[0], [&](void*, size_t n) { snap_bytes += n; }); CK(cudaMallocHost(&stage, snap_bytes)); dstage = dmalloc<uint8_t>(snap_bytes); name = getenv("PE_MODEL_NAME") ? getenv("PE_MODEL_NAME") : "cascade-3-30b-a3b"; F1->release(M.emb, M.emb_rb * M.nvocab);   // the token embeddings are read from the file for every token
    size_t fr, tot; cudaMemGetInfo(&fr, &tot); fprintf(stderr, "engine: weights %.2f GB, KV pool of %d tokens %.2f GB (%zu chunks), up to %d per slot, %d slots, state %.2f GB, work %.2f GB, free %.2f GB, snapshot %.0f MB (host)\n", g_wbytes / 1e9, PoolTok, g_kv.h.size() * g_kv.gran / 1e9, g_kv.h.size(), C, slots, g_sbytes / 1e9, W.bytes / 1e9, fr / 1e9, snap_bytes / 1e6); return true;
} catch (const std::exception& e) { fprintf(stderr, "engine: %s\n", e.what()); return false; }
static int held(int s) { int k = 0; for (auto& r : KV[s]) k += r.ch.size(); return k; }
static void unmap(int s, int n) { const size_t c = n ? g_kv.per(n) : 0; for (auto& r : KV[s]) while (r.ch.size() > c) { DK(cuMemUnmap(r.p + (r.ch.size() - 1) * g_kv.gran, g_kv.gran)); g_kv.free.push_back(r.ch.back()); r.ch.pop_back(); } }
int kv_pool_tokens() { return PoolTok; } int kv_chunks() { return g_kv.h.size(); } int kv_free_chunks() { return g_kv.free.size(); } int kv_need(int n) { return g_kv.need(n); } int kv_free_tokens() { return g_kv.tokens(g_kv.free.size()); }
int kv_missing(int s, int n) { return std::max(0, g_kv.need(n) - held(s)) - (int)g_kv.free.size(); }
bool kv_ensure(int s, int n) { if (n > C || kv_missing(s, n) > 0) return false; const size_t c = g_kv.per(n); for (auto& r : KV[s]) while (r.ch.size() < c) { const int x = g_kv.free.back(); g_kv.free.pop_back(); g_kv.map(r.p + r.ch.size() * g_kv.gran, x); r.ch.push_back(x); } return true; }
void kv_use(int, int) {} void kv_balance() {} void residency(Residency* r) { *r = {M.nl, 0, PoolTok, 0, 0, 0, 0, 0, 0}; } void kv_slot_bytes(int s, long long* v, long long* r) { *v = held(s) * (long long)g_kv.gran; *r = 0; } Table table() { return {0, 0, true, true}; }
int resume_pos(int src, int common, int len) { if (common >= len) return len; int b = 0; for (auto& x : SN[src]) if (x->pos <= common) b = std::max(b, x->pos); return b; }
void resume(int d, int s, int pos) {
    CK(cudaStreamSynchronize(st)); if (pos == 0) { unmap(d, 0); reset(S[d]); SN[d].clear(); TK[d].clear(); return; } if (d == s && pos == (int)TK[d].size()) return;   // the live state
    if (d != s && (int)KV[d][0].ch.size() < g_kv.per(pos)) { fprintf(stderr, "resume: slot %d has no room for %d tokens\n", d, pos); abort(); } std::shared_ptr<Snap> sn; for (auto& x : SN[s]) if (x->pos == pos) sn = x; if (!sn && pos != (int)TK[s].size()) { fprintf(stderr, "resume: no snapshot at %d\n", pos); abort(); }
    if (d != s) { g_help.cut(&S[d], 0); for (size_t i = 0; i < KV[d].size(); i++) for (size_t o = 0, b = (size_t)pos * 512; o < b; o += g_kv.gran) CK(cudaMemcpyAsync((void*)(KV[d][i].p + o), (const void*)(KV[s][i].p + o), std::min(g_kv.gran, b - o), cudaMemcpyDeviceToDevice, st));
        TK[d].assign(TK[s].begin(), TK[s].begin() + pos); SN[d].clear(); for (auto& x : SN[s]) if (x->pos <= pos) SN[d].push_back(x); }   // snapshots are immutable and shared
    if (sn) { SW.wait(); memcpy(stage, sn->d.data(), snap_bytes); size_t o = 0; parts(S[d], [&](void* p, size_t n) { CK(cudaMemcpyAsync(p, stage + o, n, cudaMemcpyHostToDevice, st)); o += n; }); }
    else { std::vector<void*> b; parts(S[s], [&](void* p, size_t) { b.push_back(p); }); size_t i = 0; parts(S[d], [&](void* p, size_t n) { CK(cudaMemcpyAsync(p, b[i++], n, cudaMemcpyDeviceToDevice, st)); }); }
    CK(cudaStreamSynchronize(st)); if (d == s) unmap(d, pos); TK[d].resize(pos); auto& v = SN[d]; v.erase(std::remove_if(v.begin(), v.end(), [&](auto& x) { return x->pos > pos; }), v.end()); }
int kv_evict(int s, int chunks) { const int h = held(s); int pos = 0; for (auto& x : SN[s]) if (g_kv.need(x->pos) <= h - chunks) pos = std::max(pos, x->pos); if (pos >= (int)TK[s].size()) pos = 0; resume(s, s, pos); return pos; }   // cut to the latest restore point that is short enough, or empty it
void snapshot(int s) { enum { MAXSN = 8 }; const int pos = TK[s].size(); if (!pos) return; auto& v = SN[s]; for (auto& x : v) if (x->pos == pos) return;
    if (v.size() >= MAXSN) { std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a->pos < b->pos; }); size_t k = 0; int g = 1 << 30; for (size_t i = 0; i + 2 < v.size(); i++) { const int w = v[i + 1]->pos - (i ? v[i - 1]->pos : 0); if (w < g) { g = w; k = i; } } v.erase(v.begin() + k); }   // drop the densest one, keep the last two
    SW.wait(); size_t o = 0; parts(S[s], [&](void* p, size_t n) { CK(cudaMemcpyAsync(dstage + o, p, n, cudaMemcpyDeviceToDevice, st)); o += n; }); CK(cudaStreamSynchronize(st)); auto x = std::make_shared<Snap>(); x->pos = pos; v.push_back(x);
    SW.th = std::thread([x] { cpu::rest(); CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(stage, dstage, snap_bytes, cudaMemcpyDeviceToHost, snst)); CK(cudaStreamSynchronize(snst)); x->d.assign(stage, stage + snap_bytes); }); }
static void top(int nc, float* v, int* i) { k_topk<<<nc, 1024, 0, st>>>(W.logits, M.nvocab, dv, di); CK(cudaMemcpyAsync(hv, dv, nc * NTK * 4, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync(hi, di, nc * NTK * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); CK(cudaGetLastError()); memcpy(v, hv, nc * NTK * 4); memcpy(i, hi, nc * NTK * 4); }
enum { FEW = 3 };   // up to FEW prompt tokens go through single decode steps
static void run(int s, const int* t, int n, int p0, bool last) { if ((int)TK[s].size() != p0) { fprintf(stderr, "prefill: slot %d is at %zu, not %d\n", s, TK[s].size(), p0); abort(); } TK[s].insert(TK[s].end(), t, t + n); Slot* sp = &S[s]; const int step = n <= FEW ? 1 : n;
    for (int k = 0; k < n; k += step) { const int pos = p0 + k; const bool need = last && k + step == n; int rows = step; const Res u = forward(M, W, &sp, &pos, 1, step, t + k, st, &rows, need); if (need) { finish(M, W, u, rows, st); gemv(M.out, Act{W.aE.q + (size_t)(rows - 1) * (E / 32) * 4, W.aE.s + (size_t)(rows - 1) * (E / 32)}, W.logits, st); } CK(cudaStreamSynchronize(st)); } }
void prefill(int s, const int* t, int n, int p0) { run(s, t, n, p0, false); }
void prefill_image(int, const float*, const int*, int, int) { fprintf(stderr, "this model reads no images\n"); abort(); }
void fetch_logits(int row, float* out) { CK(cudaMemcpy(out, W.logits + (size_t)row * M.nvocab, (size_t)M.nvocab * 4, cudaMemcpyDeviceToHost)); }
void prefill_topk(int s, const int* t, int n, int p0, float* v, int* i) { run(s, t, n, p0, true); top(1, v, i); }
void decode_topk(int nc, const int* sl, const int* t, const int* pos, float* v, int* i) { Slot* sp[MAXS]; for (int c = 0; c < nc; c++) { auto& k = TK[sl[c]]; if ((int)k.size() != pos[c]) { fprintf(stderr, "decode: slot %d is at %zu, not %d\n", sl[c], k.size(), pos[c]); abort(); } k.push_back(t[c]); sp[c] = &S[sl[c]]; }
    const Res u = forward(M, W, sp, pos, nc, 1, t, st); finish(M, W, u, nc, st); gemv_nc(M.out, W.aE, W.logits, nc, st); top(nc, v, i); }
}
