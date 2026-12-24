/* SPDX-License-Identifier: MPL-2.0 */ // tiermem.hpp - card memory budget of the Muse engines, for sm_60 and sm_61: what goes to RAM when it does not fit (KV pages, whole layers), and nothing else.
// env: PE_LAYERS_RAM (layers in RAM; unset = automatic), PE_KV_RAM_GB (limit of the RAM part of the KV memory, default 8), PE_KV_VRAM_TOKENS (cap of the card part, tests),
//      PE_KV_MIN (tokens that must fit on the card before layers may stay there, default one page: a layer in RAM is read for every token, KV in RAM only as far as it is used),
//      PE_CKPT_RAM (1: restore points of the sliding-window rings in RAM; they are only copied, never computed on; default on cards below 14 GB), PE_VRAM_FREE_MB (left free, default 350), PE_VISION_MB (kept for the image encoder,
//      set by the server), PE_VRAM_LIMIT_MB (behave like a smaller card: the rest is blocked by an allocation, so every allocation of the process meets the limit)
#pragma once
#include "kvpager.hpp"
#include <algorithm>
namespace tier {
static inline int envi(const char* k, int d) { const char* v = getenv(k); return v && *v ? atoi(v) : d; }
static inline size_t free_mem() { size_t f, t; KVP_CK(cudaMemGetInfo(&f, &t)); return f; }
// call first on every card, before any other allocation. Returns the size of the card as the engine sees it
static inline size_t card_limit() {
    KVP_CK(cudaFree(0)); size_t f, t; KVP_CK(cudaMemGetInfo(&f, &t)); const size_t lim = (size_t)envi("PE_VRAM_LIMIT_MB", 0) << 20;
    if (lim && lim < t) { void* p; const size_t n = t - lim; if (cudaMalloc(&p, n) != cudaSuccess) { fprintf(stderr, "PE_VRAM_LIMIT_MB: cannot block %.0f MB\n", n / 1048576.0); exit(1); }
        fprintf(stderr, "PE_VRAM_LIMIT_MB: %.0f MB of card memory blocked, %.0f MB left to use\n", n / 1048576.0, free_mem() / 1048576.0); return lim; }
    return t; }
static inline bool ckpt_ram(size_t card) { return envi("PE_CKPT_RAM", card < 14e9 ? 1 : 0) != 0; }
static inline void* ckpt_alloc(size_t n, bool ram) { void* p; if (ram) KVP_CK(cudaHostAlloc(&p, n, cudaHostAllocDefault)); else KVP_CK(cudaMalloc(&p, n)); return p; }
static inline size_t keep_bytes(int later_mb = 128) { return ((size_t)envi("PE_VRAM_FREE_MB", 350) + envi("PE_VISION_MB", 0) + later_mb) << 20; }   // later_mb: cuBLAS, graphs, kernel stacks
// Fewer agent slots before any layer goes to RAM: every slot has its own sliding-window rings (ring bytes each). Fixed by PE_SLOTS; untouched when PE_LAYERS_RAM is set
static inline int plan_slots(int most, size_t ring, size_t weights, size_t page, size_t keep) {
    if (envi("PE_SLOTS", 0) > 0) return std::min(most, envi("PE_SLOTS", 0)); const char* f = getenv("PE_LAYERS_RAM"); if (f && *f) return most;
    int s = most; while (s > 1 && weights + keep + page + s * ring > free_mem()) s--;
    if (s < most) fprintf(stderr, "card memory: %d instead of %d agent slots, %.0f MB of rings each\n", s, most, ring / 1048576.0); return s; }
// One block for many buffers that live as long as the process: cudaMalloc rounds larger requests up to 2 MB each, which adds up to hundreds of MB
struct Arena { char* p = nullptr; size_t n = 0, used = 0;
    static size_t up(size_t b) { return (b + 255) & ~(size_t)255; }
    void init(size_t bytes) { n = up(bytes); used = 0; if (n) KVP_CK(cudaMalloc(&p, n)); }
    void* get(size_t b) { b = up(b); if (p && used + b <= n) { void* r = p + used; used += b; return r; } void* r; KVP_CK(cudaMalloc(&r, b)); return r; } };   // block full: an allocation of its own
// number of layers (from the end) that stay in RAM. lb: bytes per layer, rest: bytes of the other weights, page: bytes of a KV page. -1: not enough RAM
static inline int plan_layers(const std::vector<size_t>& lb, size_t rest, size_t page, int ptok, int pool_tokens, size_t keep) {
    const int n = (int)lb.size(); int r = 0; size_t need = rest + keep + (size_t)std::max(1, (std::min(pool_tokens, envi("PE_KV_MIN", 1)) + ptok - 1) / ptok) * page; for (auto b : lb) need += b;
    const size_t fr = free_mem(), all = need; const char* f = getenv("PE_LAYERS_RAM"); const bool set = f && *f;
    if (set) r = std::max(0, std::min(n, atoi(f))); else while (need > fr && r < n) need -= lb[n - 1 - r++];
    double rb = 0; for (int i = 0; i < r; i++) rb += lb[n - 1 - i]; if (rb && kvp::mem_available() - rb < envi("PE_RAM_KEEP_GB", 6) * 1e9) { fprintf(stderr, "not enough free RAM for %d layers (%.1f GB)\n", r, rb / 1e9); return -1; }
    fprintf(stderr, "card memory: %.2f GB free, %.2f GB wanted (weights, smallest KV memory, reserve): %d of %d layers in VRAM%s\n", fr / 1e9, all / 1e9, n - r, n, set ? " (set by PE_LAYERS_RAM)" : ""); return r; }
// KV pager over the given cards: as many pages as fit on every card, the rest in RAM up to the limit. keep[i]: bytes left free on card devs[i]
static inline bool make_pager(kvp::Pager& pg, size_t gran, int ptok, int slots, int n_ctx, const std::vector<kvp::Pager::Arr>& arr, int pool_tokens, const std::vector<int>& devs, const std::vector<size_t>& keep) {
    const int want = std::max(1, (pool_tokens + ptok - 1) / ptok); int nv = want, d0; KVP_CK(cudaGetDevice(&d0));
    for (size_t i = 0; i < devs.size(); i++) { size_t pb = 0; for (auto& a : arr) pb += a.dev == devs[i] ? gran : 0; KVP_CK(cudaSetDevice(devs[i])); const size_t f = free_mem(); nv = std::min(nv, f > keep[i] ? (int)std::min<size_t>(want, (f - keep[i]) / pb) : 0); }
    KVP_CK(cudaSetDevice(d0)); if (const int c = envi("PE_KV_VRAM_TOKENS", 0)) nv = std::min(nv, std::max(1, c / ptok));
    const char* g = getenv("PE_KV_RAM_GB"); const int nr = std::min(want - nv, (int)((g && *g ? atof(g) : 8) * 1e9 / (gran * arr.size())));
    if (nv + nr < 1) { fprintf(stderr, "no memory for the KV cache\n"); return false; }
    if (!pg.init(gran, ptok, slots, n_ctx, arr, nv, nr)) { fprintf(stderr, "not enough card memory for the KV cache\n"); return false; }
    fprintf(stderr, "KV pool: %d tokens on the card%s, up to %d more in RAM, pages of %d (%.0f MB), up to %d tokens per slot; %.0f MB of card memory free\n", nv * ptok, devs.size() > 1 ? "s" : "", nr * ptok, ptok, pg.page_bytes() / 1e6, n_ctx, free_mem() / 1048576.0);
    return true; }
}
// The KV part of engine_api.h on top of a pager; inside namespace pe
#define TIER_KV_API(PG, LAYERS, LAYERS_RAM) \
    bool kv_ensure(int s, int n) { return PG.ensure(s, n); } \
    int kv_trim(int s, int n) { PG.trim(s, n); return std::min(n, (int)PG.sp[s].size() * PG.ptok); } \
    int kv_free_tokens() { return PG.free_tokens(); } \
    int kv_page_tokens() { return PG.ptok; } \
    int kv_pool_tokens() { return PG.pool_tokens(); } \
    void kv_use(int s, int r) { PG.use(s, r); } \
    void kv_balance() { PG.balance(); } \
    void residency(Residency* r) { const long long pb = PG.page_bytes(); *r = {LAYERS, LAYERS_RAM, PG.vram_tokens(), PG.ram_max * PG.ptok, PG.ram_live * pb, PG.in_pages * pb, PG.out_pages * pb, PG.swap_us, PG.ptok}; } \
    void kv_slot_pages(int s, int* v, int* r) { *v = PG.n_v[s]; *r = PG.n_r[s]; }
