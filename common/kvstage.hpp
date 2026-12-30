/* SPDX-License-Identifier: MPL-2.0 */ // kvstage.hpp - context pages that lie in RAM are read through a small buffer on the card. Every slot gets a second address range per array (`alt`): pages on the card are mapped
// there too, pages in RAM are replaced by a page of the buffer, into which a plain copy brings them shortly before the layer needs them. The attention kernels read `alt`; new keys and
// values are written to both. So a page crosses the bus once per step, however many rows read it, and while the layers before are computing. Same bytes, so the same bits.
// Two buffers in turn (number of the global layer & 1). Pages for which there is no room in the buffer are mapped as before and read over the bus. env PE_KV_STAGE: pages per buffer (tiermem.hpp).
// Order of the pager's arrays: card, global layer, keys / values. A step may have more rows than slots, and several rows of one slot.
#pragma once
#include "kvpager.hpp"
#include <algorithm>
#include <map>
#include <tuple>
namespace kvp {
struct Stage {
    struct Copy { int slot, page, idx, rows; bool operator<(const Copy& o) const { return std::tie(slot, page, idx, rows) < std::tie(o.slot, o.page, o.idx, o.rows); } };
    struct Lane { cudaStream_t cs; cudaEvent_t ev_0; std::vector<cudaEvent_t> ev_c, ev_u; void** tab = nullptr; std::vector<void*> tab_h; };   // per card: copy stream, "copied" and "buffer free again" per global layer, table of the read addresses
    struct Map { int kind = 0, id = -1; };                                                       // what alt shows at a page: 0 nothing, 1 the card page id, 2 the RAM page id, 3 the buffer page id
    Pager* pg = nullptr; int np = 0, ngl = 0, stride = 0; std::vector<Lane> lane; std::vector<int> gl;   // np: pages per buffer, 0 = off; gl[layer]: number of the global layer, -1 = sliding window
    std::vector<std::vector<CUdeviceptr>> alt; std::vector<std::vector<Map>> cur; std::vector<int> owner;   // alt[array][slot]; owner[buffer page] = slot, -1 free
    std::vector<std::vector<CUmemGenericAllocationHandle>> h[4]; std::vector<CUdeviceptr> home[4];   // [layer & 1, keys / values][card][page]
    std::vector<Copy> copies; bool active = false;                                               // of the step that runs or is captured now
    enum { KEEP = 6, KEEP_MB = 54 };                                                             // graphs kept: 6 to 9 MB of card memory each (measured), new ones take 7 to 18 ms
    struct Kept { cudaGraphExec_t e; long used; }; std::map<std::pair<int, std::vector<Copy>>, Kept> graphs; long built = 0, tick = 0;   // the one not used for longest goes; all go when a RAM page is given back to the system

    int narr() const { return 2 * ngl; }                                                         // arrays per card
    // is_global[layer]; rows: stride of the pointer tables. false: no card memory for the buffer, everything stays as without it
    bool init(Pager& p, int pages, const std::vector<bool>& is_global, int rows) {
        pg = &p; const int nd = p.devs.size(); stride = rows; if (pages <= 0 || !p.ram_max) return true; for (bool g : is_global) gl.push_back(g ? ngl++ : -1);
        bool ok = (int)p.arr.size() == nd * narr(); for (int b = 0; b < 4; b++) { h[b].resize(nd); home[b].resize(nd); for (int d = 0; d < nd; d++) { KVP_DK(cuMemAddressReserve(&home[b][d], (size_t)pages * p.gran, p.gran, 0, 0));
            for (int i = 0; i < pages && ok; i++) { const auto pr = Pager_prop(d); CUmemGenericAllocationHandle x; if (cuMemCreate(&x, p.gran, &pr, 0) != CUDA_SUCCESS) { ok = false; break; } h[b][d].push_back(x); KVP_DK(cuMemMap(home[b][d] + i * p.gran, p.gran, 0, x, 0)); p.access(p.devs[d], home[b][d] + i * p.gran, p.gran); } } }
        if (!ok) { for (int b = 0; b < 4; b++) for (int d = 0; d < nd; d++) { for (size_t i = 0; i < h[b][d].size(); i++) { KVP_DK(cuMemUnmap(home[b][d] + i * p.gran, p.gran)); KVP_DK(cuMemRelease(h[b][d][i])); } h[b][d].clear(); } fprintf(stderr, "context in RAM: no buffer on the card\n"); return false; }
        alt.resize(p.arr.size()); for (auto& a : alt) { a.resize(p.nslot); for (auto& v : a) KVP_DK(cuMemAddressReserve(&v, Pager::vbytes(p.nctx, p.gran / p.ptok, p.gran), p.gran, 0, 0)); }
        cur.assign(p.nslot, std::vector<Map>((size_t)(p.nctx + p.ptok - 1) / p.ptok + 1)); owner.assign(pages, -1); int d0; KVP_CK(cudaGetDevice(&d0)); lane.resize(nd);
        for (int d = 0; d < nd; d++) { Lane& l = lane[d]; KVP_CK(cudaSetDevice(p.devs[d])); KVP_CK(cudaStreamCreateWithFlags(&l.cs, cudaStreamNonBlocking)); auto ev = [](cudaEvent_t& e) { KVP_CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); }; ev(l.ev_0); l.ev_c.resize(ngl); l.ev_u.resize(ngl); for (int g = 0; g < ngl; g++) { ev(l.ev_c[g]); ev(l.ev_u[g]); }
            l.tab_h.assign((size_t)2 * ngl * rows, nullptr); KVP_CK(cudaMalloc(&l.tab, l.tab_h.size() * sizeof(void*))); }
        KVP_CK(cudaSetDevice(d0)); np = pages; p.on_unmap = [this](int s, int i) { drop(s, i); }; p.on_release = [this] { clear(); };
        fprintf(stderr, "context in RAM is read through a buffer on the card: %d tokens, %.0f MB%s\n", np * p.ptok, np * 4 * p.gran / 1e6, nd > 1 ? " per card" : ""); return true; }
    CUmemAllocationProp Pager_prop(int d) const { return prop(pg->devs[d], false); }
    int card(int k) const { return k / narr(); } int buf(int k) const { return k % narr() & 3; }   // arrays of a card: layer 0 keys, values, layer 1 keys, values, ...
    void drop(int s, int i) { Map& m = cur[s][i]; if (!m.kind) return; if (m.kind == 3) owner[m.id] = -1; for (auto& a : alt) KVP_DK(cuMemUnmap(a[s] + (size_t)i * pg->gran, pg->gran)); m = Map(); }
    void show(int s, int i, Map w) { Map& m = cur[s][i]; if (m.kind == w.kind && m.id == w.id) return; drop(s, i); if (w.kind == 3) owner[w.id] = s;
        for (size_t k = 0; k < alt.size(); k++) { const CUdeviceptr a = alt[k][s] + (size_t)i * pg->gran; KVP_DK(cuMemMap(a, pg->gran, 0, w.kind == 3 ? h[buf(k)][card(k)][w.id] : pg->phys[w.kind == 2][w.id].h[k], 0)); pg->access(pg->arr[k].dev, a, pg->gran); } m = w; }
    // before a step, with no kernel running: slot and position of every row. Sets `active` and `copies` (rows: how much of a page is in use, rounded up)
    void prepare(int nc, const int* slots, const int* pos) {
        active = false; copies.clear(); if (!np) return; std::vector<int> top(pg->nslot, -1); bool ram = false; for (int c = 0; c < nc; c++) { top[slots[c]] = std::max(top[slots[c]], pos[c]); ram |= pg->n_r[slots[c]] > 0; } if (!ram) return;
        auto room = [&]() -> int { for (int q = 0; q < np; q++) if (owner[q] < 0) return q;      // free, else from a slot that is not in this step (its mapping stays as long as nobody needs the room: a new one costs milliseconds)
            for (int s = 0; s < pg->nslot; s++) if (top[s] < 0) for (int i = (int)cur[s].size() - 1; i >= 0; i--) if (cur[s][i].kind == 3) { const int q = cur[s][i].id; drop(s, i); return q; } return -1; };
        for (int s = 0; s < pg->nslot; s++) if (top[s] >= 0) for (int i = 0; i < (int)pg->sp[s].size(); i++) { const Page& p = pg->sp[s][i]; Map w{p.ram ? 2 : 1, p.id};
            if (p.ram && i * pg->ptok <= top[s]) { int x = cur[s][i].kind == 3 ? cur[s][i].id : -1; if (x < 0) x = room(); if (x >= 0) { w = Map{3, x}; copies.push_back({s, p.id, x, std::min(pg->ptok, (top[s] + 1 - i * pg->ptok + 1023) / 1024 * 1024)}); } } show(s, i, w); }
        if (copies.empty()) return; active = true; int d0; KVP_CK(cudaGetDevice(&d0));
        for (size_t d = 0; d < lane.size(); d++) { Lane& l = lane[d]; bool ch = false; for (int k = 0; k < narr(); k++) for (int c = 0; c < nc; c++) { void* a = (void*)alt[d * narr() + k][slots[c]]; auto& q = l.tab_h[(size_t)k * stride + c]; ch |= q != a; q = a; }
            if (ch) { KVP_CK(cudaSetDevice(pg->devs[d])); KVP_CK(cudaMemcpy(l.tab, l.tab_h.data(), l.tab_h.size() * sizeof(void*), cudaMemcpyHostToDevice)); } }
        KVP_CK(cudaSetDevice(d0)); }
    // while a step is captured; st: the main stream of card d, which is the current device
    void copy(int d, int g) { Lane& l = lane[d]; KVP_CK(cudaStreamWaitEvent(l.cs, g >= 2 ? l.ev_u[g - 2] : l.ev_0, 0));
        for (auto& c : copies) for (int kv = 0; kv < 2; kv++) { const int k = d * narr() + 2 * g + kv; KVP_CK(cudaMemcpyAsync((void*)(home[buf(k)][d] + (size_t)c.idx * pg->gran), (void*)(pg->home[1][k] + (size_t)c.page * pg->gran), (size_t)c.rows * (pg->gran / pg->ptok), cudaMemcpyDefault, l.cs)); }
        KVP_CK(cudaEventRecord(l.ev_c[g], l.cs)); }
    void begin(int d, cudaStream_t st) { if (!active) return; KVP_CK(cudaEventRecord(lane[d].ev_0, st)); for (int g = 0; g < std::min(2, ngl); g++) copy(d, g); }
    bool uses(int il) const { return active && gl[il] >= 0; }
    void before(int d, int il, cudaStream_t st) { if (uses(il)) KVP_CK(cudaStreamWaitEvent(st, lane[d].ev_c[gl[il]], 0)); }
    void after(int d, int il, cudaStream_t st) { if (!uses(il)) return; const int g = gl[il]; KVP_CK(cudaEventRecord(lane[d].ev_u[g], st)); if (g + 2 < ngl) copy(d, g + 2); }
    template <class T> T** table(int d, int il, int kv) const { return uses(il) ? (T**)(lane[d].tab + (size_t)(2 * gl[il] + kv) * stride) : nullptr; }   // read addresses by row; null: read where it is written
    // steps with copies have graphs of their own, by the graph key of the engine and the copies
    cudaGraphExec_t find(int key) { auto i = graphs.find({key, copies}); if (i == graphs.end()) return nullptr; i->second.used = ++tick; return i->second.e; }
    // captured graph -> executable; without memory for it once more after the kept graphs are gone. nullptr: this step runs without a graph (env PE_NO_GRAPH=1: always, for tests)
    cudaGraphExec_t build(cudaGraph_t g) { static const bool none = getenv("PE_NO_GRAPH") && atoi(getenv("PE_NO_GRAPH")); static bool said = false; cudaGraphExec_t e = nullptr; cudaError_t r = none ? cudaErrorMemoryAllocation : cudaGraphInstantiate(&e, g, nullptr, nullptr, 0);
        if (r != cudaSuccess && !none) { cudaGetLastError(); clear(); r = cudaGraphInstantiate(&e, g, nullptr, nullptr, 0); if (r != cudaSuccess) cudaGetLastError(); } KVP_CK(cudaGraphDestroy(g)); if (r == cudaSuccess) return e;
        if (!said) { said = true; fprintf(stderr, "decode step without a graph: %s\n", cudaGetErrorString(r)); } return nullptr; }
    void clear() { for (auto& x : graphs) KVP_CK(cudaGraphExecDestroy(x.second.e)); graphs.clear(); }   // no step may be running
    void keep(int key, cudaGraphExec_t g) { built++; if (graphs.size() >= KEEP) { auto o = graphs.begin(); for (auto i = graphs.begin(); i != graphs.end(); ++i) if (i->second.used < o->second.used) o = i; KVP_CK(cudaGraphExecDestroy(o->second.e)); graphs.erase(o); } graphs[{key, copies}] = {g, ++tick}; }
};
}
