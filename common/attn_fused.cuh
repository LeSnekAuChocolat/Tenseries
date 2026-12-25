/* SPDX-License-Identifier: MPL-2.0 */ // attn_fused.cuh - prompt attention for sm_60 in one kernel: scores, softmax and P V per tile of 128 query rows x 64 keys, nothing but the result leaves the SM.
// fp16 sums over 64 dims (scores) and 64 keys (P V), everything longer in fp32. Online softmax: running max / sum per query row, output rescaled when the max grows.
// One block = 128 rows (8 tokens x 16 heads) x one key segment; segments are merged by k_fused_merge. Threads: kt = id & 15 (4 keys, later 8 dims), qt = id >> 4 (8 rows).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#define AF_U _Pragma("unroll")
namespace eng { namespace af {
#ifndef AF_ST
#define AF_ST 32
#endif
#ifndef AF_SEG
#define AF_SEG 2048
#endif
static constexpr int ST = AF_ST, SQ = ST / 16;   // dims / keys staged at once
#ifndef AF_S0
#define AF_S0 512
#endif
#ifndef AF_Z0
#define AF_Z0 8192
#endif
// Segments (keys per block) lie at fixed key positions: S0 keys each below Z0 (more blocks for short contexts and small batches), SEG above. They must never depend on the batch size
// or on where a batch starts: then the result of a token has the same bits however its prompt was split.
static constexpr int SEG = AF_SEG, S0 = AF_S0, Z0 = AF_Z0, SW = 512;   // SW: sliding-window layers
static inline int seg_at(int k) { return k <= Z0 ? (k + S0 - 1) / S0 : Z0 / S0 + (k - Z0 + SEG - 1) / SEG; }   // segments that begin before key k
__device__ __forceinline__ half2 h2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t u2(half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ half2 lo(half2 b) { return __half2half2(__low2half(b)); }
__device__ __forceinline__ half2 hi(half2 b) { return __half2half2(__high2half(b)); }
// q[t][nhk * 16][128] -> QT[d][t * 16 + j] (scaled); Mq rows, block = 128 rows
__global__ void k_qT(const float* __restrict__ q, int nhk, int kh, int Mq, float scale, __half* __restrict__ QT) {
    for (int u = blockIdx.x; u < Mq / 128 * 4; u += gridDim.x) { const int m0 = u / 4 * 128, d0 = u % 4 * 32, l = threadIdx.x & 31, m = m0 + (threadIdx.x >> 5) * 8;   // 512 threads: 8 rows x 1 dim each
        __half v[8]; AF_U for (int i = 0; i < 8; i++) { const int r = m + i; v[i] = __float2half(q[(size_t)(((r >> 4) * nhk + kh) * 16 + (r & 15)) * 128 + d0 + l] * scale); }
        *(uint4*)(QT + (size_t)(d0 + l) * Mq + m) = make_uint4(u2(__halves2half2(v[0], v[1])), u2(__halves2half2(v[2], v[3])), u2(__halves2half2(v[4], v[5])), u2(__halves2half2(v[6], v[7]))); } }
// low0: row m sees keys >= low0 + m / 16 only (sliding window; very negative: no window); seg: keys per block.
// kc / vc: row stride hs halves. Keys k0 .. k0 + nk - 1 of the tile (nk <= segments * SEG); row m may see keys < seen0 + m / 16 + 1 of it. part[seg][m][128], pm / pr[seg][m] = max, sum
// S32: scores accumulated in fp32 (about 1.5x the time of a tile, for spans where the installed path was more exact than fp16 sums)
template <bool S32> __global__ void __launch_bounds__(256, 2) k_fused(const __half* __restrict__ QT, const __half* __restrict__ kc, const __half* __restrict__ vc, int hs, int Mq, int nk, int seen0, int low0, int seg, float* __restrict__ part, float* __restrict__ pm, float* __restrict__ pr) {
    __shared__ uint4 KP[64][16];   // keys as [d][k] (128 x 64 halves), then P as [k][row]
    __shared__ uint4 QV[ST][16];   // 16 dims x 128 rows, then 16 keys x 128 dims
    __shared__ __align__(8) float sM[128], sR[128], sF[128], sG[128];
    const int id = threadIdx.x, kt = id & 15, qt = id >> 4, m0 = blockIdx.x * 128, k0 = blockIdx.y * seg, kend = min(nk, k0 + seg), t0 = m0 >> 4; __half* KT = (__half*)KP;
    float2 O[4][8]; AF_U for (int i = 0; i < 4; i++) AF_U for (int j = 0; j < 8; j++) O[i][j] = make_float2(0.f, 0.f);
    if (kt == 0) AF_U for (int i = 0; i < 8; i++) { sM[qt * 8 + i] = -INFINITY; sR[qt * 8 + i] = 0.f; }
    const uint4* q0 = (const uint4*)(QT + (size_t)qt * Mq + m0) + kt;   // stage: thread = (dim row qt, 8 rows kt)
    for (int kb = k0; kb < kend; kb += 64) { const int n = min(64, kend - kb); if (kb >= seen0 + t0 + 8) break; if (kb + 64 <= low0 + t0) continue;
        // keys, transposed: thread = 1 key of 64 x 32 dims (4 x 8)
        { const int key = id & 63, ds = (id >> 6) * 32; __syncthreads(); if (key < n) { const uint4* s = (const uint4*)(kc + (size_t)(kb + key) * hs + ds);
            AF_U for (int g = 0; g < 4; g++) { const uint4 v = s[g]; const uint32_t w[4] = {v.x, v.y, v.z, v.w}; AF_U for (int e = 0; e < 4; e++) { KT[(ds + g * 8 + e * 2) * 64 + key] = __low2half(h2(w[e])); KT[(ds + g * 8 + e * 2 + 1) * 64 + key] = __high2half(h2(w[e])); } } }
          else AF_U for (int d = 0; d < 32; d++) KT[(ds + d) * 64 + key] = __float2half(0.f); }
        half2 A[2][4][4]; float B[8][4];
        if constexpr (!S32) {
        uint4 st[SQ]; const size_t row = (size_t)Mq / 8; AF_U for (int g = 0; g < SQ; g++) st[g] = q0[g * 16 * row];
        AF_U for (int z = 0; z < 2; z++) { AF_U for (int i = 0; i < 4; i++) AF_U for (int j = 0; j < 4; j++) A[z][i][j] = h2(0);
            _Pragma("unroll 1") for (int b = 0; b < 64 / ST; b++) { const int d = z * 64 + b * ST; __syncthreads(); AF_U for (int g = 0; g < SQ; g++) QV[g * 16 + qt][kt] = st[g]; __syncthreads(); if (d + ST < 128) AF_U for (int g = 0; g < SQ; g++) st[g] = q0[(d + ST + g * 16) * row];
                AF_U for (int e = 0; e < ST; e++) { const uint4 a = QV[e][qt]; const uint2 k = ((const uint2*)(KT + (d + e) * 64))[kt]; const half2 x[4] = {h2(a.x), h2(a.y), h2(a.z), h2(a.w)}, y[2] = {h2(k.x), h2(k.y)};
                    AF_U for (int j = 0; j < 2; j++) { AF_U for (int i = 0; i < 4; i++) A[z][i][2 * j] = __hfma2(x[i], lo(y[j]), A[z][i][2 * j]); AF_U for (int i = 0; i < 4; i++) A[z][i][2 * j + 1] = __hfma2(x[i], hi(y[j]), A[z][i][2 * j + 1]); } } } }
        } else { const size_t row = (size_t)Mq / 8; uint4 st = q0[0]; float4 (*QF)[32] = (float4 (*)[32])QV;   // 16 dims x 128 rows as fp32 in the same 8 KB
            AF_U for (int i = 0; i < 8; i++) AF_U for (int j = 0; j < 4; j++) B[i][j] = 0.f;
            _Pragma("unroll 1") for (int d = 0; d < 128; d += 16) { __syncthreads(); { const float2 a = __half22float2(h2(st.x)), b = __half22float2(h2(st.y)), c = __half22float2(h2(st.z)), e = __half22float2(h2(st.w)); QF[qt][2 * kt] = make_float4(a.x, a.y, b.x, b.y); QF[qt][2 * kt + 1] = make_float4(c.x, c.y, e.x, e.y); } __syncthreads(); if (d < 112) st = q0[(d + 16) * row];
                AF_U for (int e = 0; e < 16; e++) { const float4 a = QF[e][2 * qt], c = QF[e][2 * qt + 1]; const uint2 k = ((const uint2*)(KT + (d + e) * 64))[kt]; const float2 y0 = __half22float2(h2(k.x)), y1 = __half22float2(h2(k.y)); const float x[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w}, y[4] = {y0.x, y0.y, y1.x, y1.y};
                    AF_U for (int j = 0; j < 4; j++) AF_U for (int i = 0; i < 8; i++) B[i][j] = fmaf(x[i], y[j], B[i][j]); } } }
        // softmax over the 64 keys (16 lanes x 4), per row
        const bool edge = kb + 64 > seen0 + t0; const int low = low0 + t0 + (qt >> 1) - kb; __syncthreads();
        AF_U for (int i = 0; i < 4; i++) { float2 s[4]; float2 mx = make_float2(-INFINITY, -INFINITY);
            const int see = min(n, edge ? seen0 + t0 + (qt >> 1) + 1 - kb : 64);   // rows of one thread: 8 heads of one token
            AF_U for (int j = 0; j < 4; j++) { if constexpr (S32) s[j] = make_float2(B[2 * i][j], B[2 * i + 1][j]); else { const float2 a = __half22float2(A[0][i][j]), b = __half22float2(A[1][i][j]); s[j] = make_float2(a.x + b.x, a.y + b.y); } if (kt * 4 + j >= see || kt * 4 + j < low) s[j] = make_float2(-INFINITY, -INFINITY); mx.x = fmaxf(mx.x, s[j].x); mx.y = fmaxf(mx.y, s[j].y); }
            AF_U for (int o = 8; o; o >>= 1) { mx.x = fmaxf(mx.x, __shfl_xor_sync(0xffffffff, mx.x, o)); mx.y = fmaxf(mx.y, __shfl_xor_sync(0xffffffff, mx.y, o)); }
            float2 su = make_float2(0.f, 0.f); AF_U for (int j = 0; j < 4; j++) { const float2 e = make_float2(s[j].x == -INFINITY ? 0.f : __expf(s[j].x - mx.x), s[j].y == -INFINITY ? 0.f : __expf(s[j].y - mx.y)); su.x += e.x; su.y += e.y; ((half2*)&KP[kt * 4 + j][qt])[i] = __float22half2_rn(e); }
            AF_U for (int o = 8; o; o >>= 1) { su.x += __shfl_xor_sync(0xffffffff, su.x, o); su.y += __shfl_xor_sync(0xffffffff, su.y, o); }
            if (kt < 2) { const int r = qt * 8 + 2 * i + kt; const float c = kt ? mx.y : mx.x, M = sM[r], N = fmaxf(M, c), f0 = M == -INFINITY ? 0.f : __expf(M - N), f1 = c == -INFINITY ? 0.f : __expf(c - N); sF[r] = f0; sG[r] = f1; sM[r] = N; sR[r] = sR[r] * f0 + (kt ? su.y : su.x) * f1; } }
        // P V: rows qt x dims kt
        half2 C[4][8]; AF_U for (int i = 0; i < 4; i++) AF_U for (int j = 0; j < 8; j++) C[i][j] = h2(0);
        _Pragma("unroll 1") for (int b = 0; b < 64 / ST && b * ST < n; b++) { uint4 v[SQ]; AF_U for (int g = 0; g < SQ; g++) { const int key = b * ST + g * 16 + qt; v[g] = key < n ? ((const uint4*)(vc + (size_t)(kb + key) * hs))[kt] : make_uint4(0, 0, 0, 0); } __syncthreads(); AF_U for (int g = 0; g < SQ; g++) QV[g * 16 + qt][kt] = v[g]; __syncthreads();
            AF_U for (int e = 0; e < ST; e++) { const uint4 a = KP[b * ST + e][qt], w = QV[e][kt]; const half2 x[4] = {h2(a.x), h2(a.y), h2(a.z), h2(a.w)}, y[4] = {h2(w.x), h2(w.y), h2(w.z), h2(w.w)};
                AF_U for (int j = 0; j < 4; j++) { AF_U for (int i = 0; i < 4; i++) C[i][2 * j] = __hfma2(x[i], lo(y[j]), C[i][2 * j]); AF_U for (int i = 0; i < 4; i++) C[i][2 * j + 1] = __hfma2(x[i], hi(y[j]), C[i][2 * j + 1]); } } }
        AF_U for (int i = 0; i < 4; i++) { const float2 f0 = ((const float2*)sF)[qt * 4 + i], f1 = ((const float2*)sG)[qt * 4 + i]; AF_U for (int j = 0; j < 8; j++) { const float2 c = __half22float2(C[i][j]); O[i][j].x = fmaf(c.x, f1.x, O[i][j].x * f0.x); O[i][j].y = fmaf(c.y, f1.y, O[i][j].y * f0.y); } }
    }
    __syncthreads(); const size_t g = (size_t)blockIdx.y * Mq + m0 + qt * 8;
    if (kt == 0) AF_U for (int i = 0; i < 8; i++) { pm[g + i] = sM[qt * 8 + i]; pr[g + i] = sR[qt * 8 + i]; }
    AF_U for (int i = 0; i < 4; i++) { float4* a = (float4*)(part + (g + 2 * i) * 128 + kt * 8), *b = (float4*)(part + (g + 2 * i + 1) * 128 + kt * 8); a[0] = make_float4(O[i][0].x, O[i][1].x, O[i][2].x, O[i][3].x); a[1] = make_float4(O[i][4].x, O[i][5].x, O[i][6].x, O[i][7].x); b[0] = make_float4(O[i][0].y, O[i][1].y, O[i][2].y, O[i][3].y); b[1] = make_float4(O[i][4].y, O[i][5].y, O[i][6].y, O[i][7].y); } }
// out = running result over all segments; M / R[m] running max and sum. Strictly one segment after the other, so the bits do not depend on how many are merged per call
__global__ void k_fused_merge(const float* __restrict__ part, const float* __restrict__ pm, const float* __restrict__ pr, int Mq, int ns, bool begin, bool end, float* __restrict__ M, float* __restrict__ R, float* __restrict__ O, int nhk, int kh) {   // 32 threads per row, 4 dims each
    for (int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); u < Mq; u += gridDim.x * (blockDim.x >> 5)) { const int l = threadIdx.x & 31;
        float4* o = (float4*)(O + (size_t)(((u >> 4) * nhk + kh) * 16 + (u & 15)) * 128) + l; float4 a = make_float4(0.f, 0.f, 0.f, 0.f); float sum = 0.f, mx = -INFINITY; if (!begin) { a = *o; sum = R[u]; mx = M[u]; }
        for (int s = 0; s < ns; s++) { const float x = pm[(size_t)s * Mq + u]; if (x == -INFINITY) continue; const float N = fmaxf(mx, x), g = mx == -INFINITY ? 0.f : __expf(mx - N), f = __expf(x - N); mx = N; sum = fmaf(f, pr[(size_t)s * Mq + u], sum * g); const float4 v = ((const float4*)(part + ((size_t)s * Mq + u) * 128))[l];
            a.x = fmaf(v.x, f, a.x * g); a.y = fmaf(v.y, f, a.y * g); a.z = fmaf(v.z, f, a.z * g); a.w = fmaf(v.w, f, a.w * g); }
        if (end) { const float r = 1.f / sum; a.x *= r; a.y *= r; a.z *= r; a.w *= r; } *o = a; if (l == 0) { M[u] = mx; R[u] = sum; } } }
} }
