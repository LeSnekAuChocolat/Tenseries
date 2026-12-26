/* SPDX-License-Identifier: MPL-2.0 */ // select.cuh - the exact top `want` of many index scores with the whole card instead of one block per token (b_select in batch.cuh). Same positions in the same order.
// Most scores are 0 and the others share few exponents, so in b_select 1024 threads count into the same few bins, one after the other. Here:
//   k_sel_hist   the positions in up to SG parts, one block each: histogram of the top 12 bits of the keys (2048 bins, all scores are >= 0); zeros are not counted
//   k_sel_cut    the bin that holds the threshold, and how many candidates (that bin and above) each part has
//   k_sel_gather each part writes its candidates, ascending positions, to its place in the list
//   k_sel_fin    exact selection among the candidates, usually a few thousand
#pragma once
#include "batch.cuh"
enum { SG = 60, SBIN = 2048 };
PGB_D int sel_part(int n, int g) { return ((n + g * 256 - 1) / (g * 256)) * 256; }
__global__ void k_sel_hist(const float* __restrict__ sc, int n, uint32_t* __restrict__ h) { __shared__ uint32_t hist[SBIN]; const int t = threadIdx.x, g = blockIdx.x, ps = sel_part(n, gridDim.x), a = g * ps, b = min(n, a + ps);
    NOUNROLL for (int i = t; i < SBIN; i += 256) hist[i] = 0; __syncthreads(); NOUNROLL for (int i = a + t; i < b; i += 256) { const float v = sc[i]; if (v > 0.f) atomicAdd(&hist[fkey(v) >> 20 & (SBIN - 1)], 1u); } __syncthreads(); NOUNROLL for (int i = t; i < SBIN; i += 256) h[g * SBIN + i] = hist[i]; }
// off[g] = candidates before part g, off[G] = all, off[G + 1] = lowest bin taken. One block of 1024
__global__ void k_sel_cut(const uint32_t* __restrict__ h, int G, int want, int* __restrict__ off) { __shared__ uint32_t tot[SBIN]; __shared__ int grp[64], cnt[SG], T; const int t = threadIdx.x; if (t < 64) grp[t] = 0; if (t < SG) cnt[t] = 0; __syncthreads();
    NOUNROLL for (int i = t; i < SBIN; i += 1024) { uint32_t s = 0; NOUNROLL for (int g = 0; g < G; g++) s += h[g * SBIN + i]; tot[i] = s; if (s) atomicAdd(&grp[i >> 5], (int)s); } __syncthreads();
    if (t == 0) { int left = want, k = 63; NOUNROLL while (k > 0 && grp[k] < left) left -= grp[k--]; int b = k * 32 + 31; NOUNROLL while (b > k * 32 && (int)tot[b] < left) left -= tot[b--]; T = b; } __syncthreads();   // too few above 0: bin 0, everything
    if (T > 0) { NOUNROLL for (int g = 0; g < G; g++) { float s = 0.f; NOUNROLL for (int i = t; i < SBIN; i += 1024) if (i >= T) s += (float)h[g * SBIN + i]; s = wsum(s); if (!(t & 31)) atomicAdd(&cnt[g], (int)s); } } __syncthreads();
    if (t == 0) { int a = 0; NOUNROLL for (int g = 0; g < G; g++) { off[g] = a; a += cnt[g]; } off[G] = a; off[G + 1] = T; } }
__global__ void k_sel_gather(const float* __restrict__ sc, int n, const int* __restrict__ off, float* __restrict__ ls, int* __restrict__ li) { __shared__ int wc[8], base; const int t = threadIdx.x, w = t >> 5, g = blockIdx.x, G = gridDim.x, ps = sel_part(n, G), a = g * ps, T = off[G + 1]; const uint32_t lm = (1u << (t & 31)) - 1; if (T == 0) return; if (t == 0) base = off[g]; __syncthreads();
    NOUNROLL for (int i0 = a; i0 < a + ps; i0 += 256) { const int i = i0 + t; const float v = i < n ? sc[i] : 0.f; const bool in = v > 0.f && (int)(fkey(v) >> 20 & (SBIN - 1)) >= T; const uint32_t mi = __ballot_sync(0xffffffff, in); if (!(t & 31)) wc[w] = __popc(mi); __syncthreads();
        int o = base + __popc(mi & lm); NOUNROLL for (int j = 0; j < w; j++) o += wc[j]; if (in) { ls[o] = v; li[o] = i; } __syncthreads(); if (t == 0) NOUNROLL for (int j = 0; j < 8; j++) base += wc[j]; __syncthreads(); } }
// as b_select for one token; in the first pass, where a warp has two or three different digits, each warp adds a digit once
PGB_D void sel_count(uint32_t* hist, uint32_t d, bool in) { uint32_t todo = __ballot_sync(0xffffffff, in); NOUNROLL while (todo) { const int f = __clz(todo & (0u - todo)) ^ 31;
        const uint32_t v = (uint32_t)__shfl_sync(0xffffffff, (int)d, f), me = __ballot_sync(0xffffffff, in && d == v); if ((int)(threadIdx.x & 31) == f) atomicAdd(&hist[v], (uint32_t)__popc(me)); todo &= ~me; } }
__global__ void k_sel_fin(const float* __restrict__ sc0, int n0, const int* __restrict__ off, int G, const float* __restrict__ ls, const int* __restrict__ li, int want, int* __restrict__ sel) {
    __shared__ uint32_t hist[256], pre; __shared__ int left, wc[32], wt[32], base, tb; const int t = threadIdx.x, w = t >> 5; const uint32_t lm = (1u << (t & 31)) - 1; const bool all = off[G + 1] == 0; const int n = all ? n0 : off[G]; const float* sc = all ? sc0 : ls; if (t == 0) { left = want; pre = 0; base = 0; tb = 0; }
    NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { __syncthreads(); if (t < 256) hist[t] = 0; __syncthreads(); const uint32_t hi = pre;
        NOUNROLL for (int i0 = 0; i0 < n; i0 += 1024) { const int i = i0 + t; const uint32_t k = i < n ? fkey(sc[i]) : 0; if (sh == 24) sel_count(hist, k >> 24, i < n); else if (i < n && (k >> (sh + 8)) == hi) atomicAdd(&hist[(k >> sh) & 255], 1u); }
        __syncthreads(); if (t == 0) { int a = left, b = 255; NOUNROLL while (a > (int)hist[b]) { a -= hist[b]; b--; } left = a; pre = (hi << 8) | b; } }
    __syncthreads();
    NOUNROLL for (int i0 = 0; i0 < n; i0 += 1024) { const int i = i0 + t; const uint32_t k = i < n ? fkey(sc[i]) : 0; const bool eq = i < n && k == pre; const uint32_t me = __ballot_sync(0xffffffff, eq); if (!(t & 31)) wt[w] = __popc(me); __syncthreads();
        int r = tb + __popc(me & lm); NOUNROLL for (int j = 0; j < w; j++) r += wt[j]; const bool in = i < n && (k > pre || (eq && r < left)); const uint32_t mi = __ballot_sync(0xffffffff, in); if (!(t & 31)) wc[w] = __popc(mi); __syncthreads();
        int o = base + __popc(mi & lm); NOUNROLL for (int j = 0; j < w; j++) o += wc[j]; if (in) sel[o] = all ? i : li[i]; __syncthreads(); if (t == 0) { NOUNROLL for (int j = 0; j < 32; j++) { base += wc[j]; tb += wt[j]; } } __syncthreads(); } }
struct SelBuf { uint32_t* h; int *off, *li; float* ls; }; static SelBuf new_selbuf(int n) { return {dmalloc<uint32_t>(SG * SBIN), dmalloc<int>(SG + 2), dmalloc<int>(n), dmalloc<float>(n)}; }
static void select_wide(const SelBuf& b, const float* sc, int n, int want, int* sel, cudaStream_t st) { const int G = std::min({(int)SG, 2 * g_nsm, (n + 255) / 256});
    k_sel_hist<<<G, 256, 0, st>>>(sc, n, b.h); k_sel_cut<<<1, 1024, 0, st>>>(b.h, G, want, b.off); k_sel_gather<<<G, 256, 0, st>>>(sc, n, b.off, b.ls, b.li); k_sel_fin<<<1, 1024, 0, st>>>(sc, n, b.off, G, b.ls, b.li, want, sel); }
