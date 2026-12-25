/* SPDX-License-Identifier: MPL-2.0 */ // qsa.cuh - pool scoring and top-pool selection of the sparse attention
#pragma once
enum { STKP = 16 };   // tokens per scoring block
// scores[c][p] = sum_h max(0, iq[c][h] . pk[p]). Block = STK tokens x SPB pools, 256 threads; warp = 2 tokens (8 queries), lane = 8 pools. tm[c][tile] = tile maximum
template <int STK, int ST> __global__ void __launch_bounds__(STK * 16) p_score16(const float* __restrict__ iq, const __half* __restrict__ pk, int nl, int np, int T, float* __restrict__ sc, int stride, float* __restrict__ tm) {
    enum { NT = STK * 16 }; __shared__ float4 sp[ST][SPB], sq[STK / 2][2 * IH][ST]; const int t = threadIdx.x, l = t & 31, w = t >> 5; const int npb = (np + SPB - 1) / SPB, t0 = blockIdx.x / npb * STK, pb = blockIdx.x % npb; float s[8][2 * IH]; static_assert(SPB == PKT, "a block scores one tile"); pk += (size_t)pb * PKT * nl * IDIM;
#pragma unroll
    for (int i = 0; i < 16 * IH; i++) s[i / (2 * IH)][i % (2 * IH)] = 0.f;
    NOUNROLL for (int d0 = 0; d0 < IDIM / 4; d0 += ST) { __syncthreads();
        NOUNROLL for (int i = t; i < SPB * ST / 2; i += NT) { const int p = i / (ST / 2), e = i % (ST / 2) * 2; uint4 r = make_uint4(0, 0, 0, 0); if (pb * SPB + p < np) r = *(const uint4*)(pk + (size_t)p * IDIM + (d0 + e) * 4); const __half2* h = (const __half2*)&r;
            const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]); sp[e][(p + 8 * (e >> 1)) & (SPB - 1)] = make_float4(a.x, a.y, b.x, b.y); sp[e + 1][(p + 8 * (e >> 1)) & (SPB - 1)] = make_float4(c.x, c.y, d.x, d.y); }   // rotated: no bank conflicts
        NOUNROLL for (int i = t; i < STK * IH * ST; i += NT) { const int q = i / ST; if (t0 + q / IH < T) ((float4*)sq)[i] = ((const float4*)iq)[((size_t)t0 * IH + q) * (IDIM / 4) + d0 + i % ST]; }
        __syncthreads();
        NOUNROLL for (int e = 0; e < ST; e++) { float4 q[2 * IH];
#pragma unroll
            for (int h = 0; h < 2 * IH; h++) q[h] = sq[w][h][e];
#pragma unroll
            for (int k = 0; k < 8; k++) { const float4 a = sp[e][(l + 32 * k + 8 * (e >> 1)) & (SPB - 1)];
#pragma unroll
                for (int h = 0; h < 2 * IH; h++) s[k][h] = fmaf(a.w, q[h].w, fmaf(a.z, q[h].z, fmaf(a.y, q[h].y, fmaf(a.x, q[h].x, s[k][h])))); } } }
    float mx[2] = {0.f, 0.f};
#pragma unroll
    for (int c = 0; c < 2; c++) for (int k = 0; k < 8; k++) { const int tk = t0 + w * 2 + c, p = pb * SPB + l + 32 * k; float v = 0.f;
#pragma unroll
        for (int h = 0; h < IH; h++) v += fmaxf(s[k][c * IH + h], 0.f);
        if (tk < T && p < np) { sc[(size_t)tk * stride + p] = v; mx[c] = fmaxf(mx[c], v); } }
#pragma unroll
    for (int c = 0; c < 2; c++) { const float m = wmax(mx[c]); if (l == 0 && t0 + w * 2 + c < T) tm[(t0 + w * 2 + c) * npb + pb] = m; } }
// one butterfly step of p_score1 with a compile-time width, so that s stays in registers
template <int M> __device__ __forceinline__ void bfly1(float* v, int l) { const bool up = l & M;
#pragma unroll
    for (int i = 0; i < M; i++) { const float keep = up ? v[i + M] : v[i], give = up ? v[i] : v[i + M]; v[i] = keep + __shfl_xor_sync(0xffffffff, give, M); } }
// decode: one token per slot. A warp takes 4 pools at a time, lane = 4 dims of the key; the queries stay in registers. Grid = slots x blocks, tiles as above
__global__ void __launch_bounds__(256) p_score1(const float* __restrict__ iq, ARows A, int np, float* __restrict__ sc, int stride, float* __restrict__ tm) {   // np = pools of the longest slot; block = one tile of 256 pools
    const int t = threadIdx.x, l = t & 31, w = t >> 5, npb = (np + SPB - 1) / SPB, c = blockIdx.x / npb, pb = blockIdx.x % npb, n = min(np, (A.at(c) + 1) / KPOOL); const __half* pk = A.cache(c).pk + (size_t)pb * PKT * A.cache(c).nl * IDIM; float4 q[IH]; float mx = 0.f;
#pragma unroll
    for (int h = 0; h < IH; h++) q[h] = ((const float4*)iq)[((size_t)c * IH + h) * (IDIM / 4) + l];
    NOUNROLL for (int g = 0; g < SPB / 32; g++) { float s[4][IH];   // pools pb * 256 + g * 32 + w * 4 + j
#pragma unroll
        for (int j = 0; j < 4; j++) { const int p = pb * SPB + g * 32 + w * 4 + j; const uint2 r = p < n ? ((const uint2*)(pk + (size_t)(p - pb * SPB) * IDIM))[l] : make_uint2(0, 0); const float2 a = __half22float2(((const __half2*)&r)[0]), b = __half22float2(((const __half2*)&r)[1]);
#pragma unroll
            for (int h = 0; h < IH; h++) s[j][h] = a.x * q[h].x + a.y * q[h].y + b.x * q[h].z + b.y * q[h].w; }
        // 16 sums at once: every step halves the number of values per lane; lane l ends with value l & 15
        float* v = &s[0][0]; bfly1<8>(v, l); bfly1<4>(v, l); bfly1<2>(v, l); bfly1<1>(v, l);   // (a runtime-bound inner loop was not unrolled: s lived in local memory)
        float x = fmaxf(v[0] + __shfl_xor_sync(0xffffffff, v[0], 16), 0.f); x += __shfl_xor_sync(0xffffffff, x, 1); x += __shfl_xor_sync(0xffffffff, x, 2);   // value l & 15 = pool (l >> 2) & 3, head l & 3
        const int p = pb * SPB + g * 32 + w * 4 + (l >> 2); if (l < 16 && !(l & 3) && p < np) sc[(size_t)c * stride + p] = p < n ? x : 0.f; mx = fmaxf(mx, x); }
    mx = wmax(mx); __shared__ float red[8]; if (l == 0) red[w] = mx; __syncthreads(); if (t == 0) { for (int i = 1; i < 8; i++) mx = fmaxf(mx, red[i]); tm[c * npb + pb] = mx; } }
// top `want` pools of token c among its first (pos + 1) / KPOOL, ties by lower index, output in index order (same result as p_select, 2 instead of 5
// passes over the scores): a histogram of the float bits below the maximum (1024 bins per factor of 2, 4 factors) finds the bin of the
// last selected score, the scores in this bin are ranked directly. Scores further down or too many equal ones: digit by digit as in p_select.
// The selected indices are gathered in a list and sorted by counting: no bitmap over the pools, so any context length fits.
#ifndef QSLOW
#define QSLOW 0   // 1: test build, always digit by digit
#endif
enum { HB = 4096, EQM = 1024 };
__global__ void __launch_bounds__(1024) p_select2(const float* __restrict__ sc, int stride, const float* __restrict__ tm, int ntm, ARows A, int want, int* __restrict__ sel, int maxw) {
    __shared__ int hist[HB], hs[HB / 32], ei[EQM], li[TOPK / KPOOL]; __shared__ uint32_t ek[EQM]; __shared__ int ne, nl; const int t = threadIdx.x, np = (A.at(blockIdx.x) + 1) / KPOOL; const uint32_t* b = (const uint32_t*)sc + (size_t)blockIdx.x * stride;
    float mf = 0.f; NOUNROLL for (int i = LANE; i < ntm; i += 32) mf = fmaxf(mf, tm[(size_t)blockIdx.x * ntm + i]); const uint32_t top = __float_as_uint(wmax(mf)); enum { SH = 13 };
    NOUNROLL for (int i = t; i < HB; i += 1024) hist[i] = 0; ne = 0; nl = 0; __syncthreads();
    auto bin = [&](uint32_t v) { const uint32_t d = (top - v) >> SH; return v > top ? 0 : d < HB ? (int)d : (int)HB; };   // bin 0 = the largest
    NOUNROLL for (int i = t; i < np; i += 1024) { const int d = bin(b[i]); if (d < HB) atomicAdd(&hist[d], 1); }
    __syncthreads();
    { NOUNROLL for (int i = t & ~31; i < HB; i += 1024) { int y = hist[i + LANE];
#pragma unroll
            for (int o = 16; o; o >>= 1) y += __shfl_xor_sync(0xffffffff, y, o); if (LANE == 0) hs[i >> 5] = y; } }   // sums of 32 bins
    __syncthreads(); int g = 0, need = want; NOUNROLL while (g < HB / 32 && hs[g] < need) { need -= hs[g]; g++; } int d = g * 32; if (g < HB / 32) NOUNROLL while (hist[d] < need) { need -= hist[d]; d++; }
    bool slow = g == HB / 32 || hist[d] > EQM || QSLOW; __syncthreads();
    if (!slow) {
        NOUNROLL for (int i = t; i < np; i += 1024) { const uint32_t v = b[i]; const int x = bin(v); if (x < d) li[atomicAdd(&nl, 1)] = i; else if (x == d) { const int o = atomicAdd(&ne, 1); ek[o] = v; ei[o] = i; } }
        __syncthreads(); const int n = ne; if (t < n) { const uint32_t k = ek[t], x = ei[t]; int r = 0; NOUNROLL for (int j = 0; j < n; j++) r += ek[j] > k || (ek[j] == k && ei[j] < x); if (r < need) li[atomicAdd(&nl, 1)] = x; }
        __syncthreads(); }
    else { uint32_t pre = 0; need = want;
        NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { if (t < 256) hist[t] = 0; __syncthreads();
            NOUNROLL for (int i = t; i < np; i += 1024) { const uint32_t v = b[i]; if (sh == 24 || (v >> (sh + 8)) == pre) atomicAdd(&hist[(v >> sh) & 255], 1); }
            __syncthreads(); int e = 255, n = need; NOUNROLL while (e > 0 && hist[e] < n) { n -= hist[e]; e--; } need = n; pre = pre << 8 | e; __syncthreads(); }
        // all above the last score, then the first `need` equal to it: windows of 32768 pools in index order, each with a bitmap and its prefix sums
        uint32_t* eq = (uint32_t*)hist; int *c0 = hist + 1024, *c1 = hist + 2048; int got = 0;
        NOUNROLL for (int w0 = 0; w0 < np; w0 += 32768) { 
            NOUNROLL for (int j = t; j < 32768; j += 1024) { const int x = w0 + j; const uint32_t u = x < np ? b[x] : 0; if (x < np && u > pre) li[atomicAdd(&nl, 1)] = x; const uint32_t m = __ballot_sync(0xffffffff, x < np && u == pre); if (LANE == 0) eq[j >> 5] = m; }
            __syncthreads(); c0[t] = __popc(eq[t]); __syncthreads(); int *a = c0, *z = c1; NOUNROLL for (int o = 1; o < 1024; o <<= 1) { z[t] = a[t] + (t >= o ? a[t - o] : 0); __syncthreads(); int* y = a; a = z; z = y; }
            uint32_t m = eq[t]; int r = got + a[t] - __popc(m); NOUNROLL while (m && r < need) { li[atomicAdd(&nl, 1)] = w0 + t * 32 + __ffs(m) - 1; m &= m - 1; r++; }
            got += a[1023]; __syncthreads(); } }
    const int n = nl; if (t < n) { const int x = li[t]; int r = 0; NOUNROLL for (int j = 0; j < n; j++) r += li[j] < x; if (r < want) sel[(size_t)blockIdx.x * maxw + r] = x; } }
