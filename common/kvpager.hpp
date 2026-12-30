/* SPDX-License-Identifier: MPL-2.0 */ // kvpager.hpp - paged KV memory in two tiers: card memory first, and only what does not fit there in pinned RAM.
// Every slot owns address ranges ("arrays", e.g. keys of layer 3 on card 0). Page i of a slot = chunk i (2 MB) of all its arrays. A chunk is card
// memory or host memory mapped at the same address (CUDA virtual memory), so kernels see plain arrays either way; RAM chunks are read over PCIe.
// Order: slots have a rank (0 idle, 1 reading a prompt, 2 writing) and a time of last use. A slot may only push out pages of slots with a LOWER rank,
// least recently used first, from the end of the sequence. Equal ranks never displace each other, so pages cannot bounce between two active slots.
// All calls come from the scheduler thread, with no kernel running (every engine call ends with a stream synchronize). Statistics are atomics.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>
namespace kvp {
#define KVP_DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "KV pager: %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
#define KVP_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "KV pager: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static inline double mem_available() {   // bytes
    FILE* f = fopen("/proc/meminfo", "r"); if (!f) return 0; char l[128]; double kb = 0;
    while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %lf", &kb) == 1) break;
    fclose(f); return kb * 1024; }
static inline CUmemAllocationProp prop(int dev, bool host) { CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = host ? CU_MEM_LOCATION_TYPE_HOST : CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = host ? 0 : dev; return p; }
static inline size_t granularity(int dev) { size_t g = 0; const auto p = prop(dev, false); KVP_DK(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); return g; }

struct Page { bool ram; int id; };
struct Pager {
    struct Arr { int dev; std::vector<CUdeviceptr> va; };                                        // va[slot]
    struct Phys { std::vector<CUmemGenericAllocationHandle> h; bool live = false; };             // one chunk per array
    size_t gran = 0; int ptok = 0, nslot = 0, nctx = 0;
    std::vector<Arr> arr; std::vector<int> devs;
    std::vector<Phys> phys[2]; std::vector<CUdeviceptr> home[2];                                 // [0] card, [1] RAM; home: a second, fixed address of every chunk, for copies
    std::vector<int> free_[2], unborn;                                                           // unborn: RAM pages without memory yet
    std::vector<std::vector<Page>> sp; std::vector<int> rank; std::vector<uint64_t> used; uint64_t tick = 0;
    std::vector<std::vector<unsigned char>> flags;                                               // flags[slot][page] = 1: in RAM
    std::function<void()> on_release;                                                            // a RAM page was given back to the system: its address may get other memory later
    std::function<void(int, int)> on_unmap;                                                      // (slot, page): a second view of the page must go too (kvstage.hpp)
    int ram_max = 0; double reserve = 6e9;
    std::unique_ptr<std::atomic<int>[]> n_v, n_r; std::atomic<int> ram_live{0}; std::atomic<int64_t> in_pages{0}, out_pages{0}, swap_us{0};

    size_t page_bytes() const { return gran * arr.size(); }
    static size_t vbytes(int n_ctx, size_t row, size_t gran) { return ((size_t)n_ctx * row + gran - 1) / gran * gran; }
    void access(int dev, CUdeviceptr p, size_t n) { CUmemAccessDesc a = {}; a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; KVP_DK(cuMemSetAccess(p, n, &a, 1)); }
    // vram_pages: card memory, taken now; ram_pages: upper limit, taken when needed. Returns false if the card memory is not there.
    bool init(size_t g, int page_tokens, int slots, int n_ctx, std::vector<Arr> a, int vram_pages, int ram_pages) {
        gran = g; ptok = page_tokens; nslot = slots; nctx = n_ctx; arr = std::move(a); ram_max = ram_pages;
        if (const char* e = getenv("PE_RAM_KEEP_GB")) reserve = atof(e) * 1e9;
        for (auto& x : arr) { bool seen = false; for (int d : devs) seen |= d == x.dev; if (!seen) devs.push_back(x.dev); }
        sp.resize(slots); rank.assign(slots, 0); used.assign(slots, 0); flags.resize(slots);
        for (auto& f : flags) f.assign((n_ctx + ptok - 1) / ptok + 1, 0);
        n_v.reset(new std::atomic<int>[slots]); n_r.reset(new std::atomic<int>[slots]); for (int i = 0; i < slots; i++) n_v[i] = n_r[i] = 0;
        const int n[2] = {vram_pages, ram_pages ? ram_pages + 1 : 0};                            // one RAM page more than allowed for content: room for an exchange
        for (int t = 0; t < 2; t++) { phys[t].resize(n[t]); home[t].resize(arr.size()); if (n[t]) for (size_t k = 0; k < arr.size(); k++) KVP_DK(cuMemAddressReserve(&home[t][k], (size_t)n[t] * gran, gran, 0, 0)); }
        for (int i = n[0] - 1; i >= 0; i--) { if (!create(0, i)) return false; free_[0].push_back(i); }
        for (int i = n[1] - 1; i >= 0; i--) unborn.push_back(i);
        return true; }
    bool create(int t, int id) {
        Phys& p = phys[t][id]; p.h.clear();
        for (size_t k = 0; k < arr.size(); k++) { const auto pr = prop(arr[k].dev, t == 1); CUmemGenericAllocationHandle h; if (cuMemCreate(&h, gran, &pr, 0) != CUDA_SUCCESS) { undo(t, id); return false; }
            p.h.push_back(h); const CUdeviceptr a = home[t][k] + (size_t)id * gran; KVP_DK(cuMemMap(a, gran, 0, h, 0)); access(arr[k].dev, a, gran); }
        p.live = true; if (t) ram_live++; return true; }
    void undo(int t, int id) { Phys& p = phys[t][id]; for (size_t k = 0; k < p.h.size(); k++) { KVP_DK(cuMemUnmap(home[t][k] + (size_t)id * gran, gran)); KVP_DK(cuMemRelease(p.h[k])); } p.h.clear(); if (p.live && t) { ram_live--; if (on_release) on_release(); } p.live = false; }
    // a RAM page; `spare`: the caller gives one back right away (exchange), so the extra page may be used
    int get_ram(bool spare) {
        int inuse = 0; for (auto& s : sp) for (auto& p : s) inuse += p.ram;
        if (!ram_max || inuse >= ram_max + (spare ? 1 : 0)) return -1;
        if (!free_[1].empty()) { const int i = free_[1].back(); free_[1].pop_back(); return i; }
        if (unborn.empty() || mem_available() - (double)page_bytes() < reserve) return -1;
        const int i = unborn.back(); if (!create(1, i)) return -1; unborn.pop_back(); return i; }
    void put(const Page& p) { if (p.ram && free_[1].size() >= 4) { undo(1, p.id); unborn.push_back(p.id); } else free_[p.ram].push_back(p.id); }
    void count(int s) { int v = 0, r = 0; for (size_t i = 0; i < sp[s].size(); i++) { flags[s][i] = sp[s][i].ram; (sp[s][i].ram ? r : v)++; } n_v[s] = v; n_r[s] = r; }
    void map(int s, int i, const Page& p) { for (size_t k = 0; k < arr.size(); k++) { const CUdeviceptr a = arr[k].va[s] + (size_t)i * gran; KVP_DK(cuMemMap(a, gran, 0, phys[p.ram][p.id].h[k], 0)); access(arr[k].dev, a, gran); } }
    void unmap(int s, int i) { if (on_unmap) on_unmap(s, i); for (auto& x : arr) KVP_DK(cuMemUnmap(x.va[s] + (size_t)i * gran, gran)); }
    void sync() { int d0; KVP_CK(cudaGetDevice(&d0)); for (int d : devs) { KVP_CK(cudaSetDevice(d)); KVP_CK(cudaDeviceSynchronize()); } KVP_CK(cudaSetDevice(d0)); }
    void copy_home(const Page& to, const Page& from) { int d0; KVP_CK(cudaGetDevice(&d0));
        for (size_t k = 0; k < arr.size(); k++) { KVP_CK(cudaSetDevice(arr[k].dev)); KVP_CK(cudaMemcpyAsync((void*)(home[to.ram][k] + (size_t)to.id * gran), (void*)(home[from.ram][k] + (size_t)from.id * gran), gran, cudaMemcpyDefault, 0)); }
        KVP_CK(cudaSetDevice(d0)); }
    // move page i of slot s into physical page `to`; its old physical page is given back
    void move(int s, int i, const Page& to) {
        const auto t0 = std::chrono::steady_clock::now(); const Page old = sp[s][i];
        sync(); copy_home(to, old); sync(); unmap(s, i); map(s, i, to); sp[s][i] = to; put(old); count(s);
        (to.ram ? out_pages : in_pages)++; swap_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); }
    // slot whose card pages may be taken by a slot of rank r (-1: none)
    int victim(int r) const { int v = -1; for (int s = 0; s < nslot; s++) if (rank[s] < r && n_v[s] > 0 && (v < 0 || rank[s] < rank[v] || (rank[s] == rank[v] && used[s] < used[v]))) v = s; return v; }
    int last_card_page(int s) const { for (int i = (int)sp[s].size() - 1; i >= 0; i--) if (!sp[s][i].ram) return i; return -1; }

    void use(int s, int r) { rank[s] = r; used[s] = ++tick; }
    bool ensure(int s, int ntok) {
        if (ntok > nctx) return false;
        const int need = (ntok + ptok - 1) / ptok;
        while ((int)sp[s].size() < need) {
            Page p{false, -1};
            if (free_[0].empty()) { const int v = victim(std::max(1, rank[s])); if (v >= 0 && v != s) { const int r = get_ram(false); if (r < 0) return false; move(v, last_card_page(v), Page{true, r}); } }
            if (!free_[0].empty()) { p.id = free_[0].back(); free_[0].pop_back(); }
            else { p = Page{true, get_ram(false)}; if (p.id < 0) return false; }
            sp[s].push_back(p); map(s, (int)sp[s].size() - 1, p); count(s); }
        return true; }
    void trim(int s, int ntok) {
        const int keep = (ntok + ptok - 1) / ptok; if ((int)sp[s].size() <= keep) return;
        sync(); while ((int)sp[s].size() > keep) { unmap(s, (int)sp[s].size() - 1); const Page p = sp[s].back(); sp[s].pop_back(); put(p); }
        count(s); }
    // bring pages of active slots back to the card: into free card pages, or in exchange with a slot of lower rank
    void balance() {
        for (int r = 2; r >= 1; r--) for (int s = 0; s < nslot; s++) if (rank[s] == r && n_r[s] > 0)
            for (size_t i = 0; i < sp[s].size(); i++) if (sp[s][i].ram) {
                if (free_[0].empty()) { const int v = victim(r); if (v < 0) break; const int x = get_ram(true); if (x < 0) break; move(v, last_card_page(v), Page{true, x}); }
                const int c = free_[0].back(); free_[0].pop_back(); move(s, (int)i, Page{false, c}); } }
    // copy the first ntok tokens of slot src to dst (dst holds them already: ensure); page by page, because one copy must not span two kinds of memory
    void copy(int dst, int src, int ntok) {
        const int n = (ntok + ptok - 1) / ptok; for (int i = 0; i < n; i++) copy_home(sp[dst][i], sp[src][i]); sync(); }
    int vram_tokens() const { return (int)phys[0].size() * ptok; }
    int pool_tokens() const { return ((int)phys[0].size() + ram_max) * ptok; }
    int free_tokens() const { int n = 0; for (int s = 0; s < nslot; s++) n += n_v[s] + n_r[s]; return pool_tokens() - n * ptok; }
    const unsigned char* ram_flags(int s) const { return n_r[s] > 0 ? flags[s].data() : nullptr; }
};
}
