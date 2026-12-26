/* SPDX-License-Identifier: MPL-2.0 */ // ops.cuh - NemoChonk kernels for sm_61, one token at a time (everything that is not a quantized matrix product)
#pragma once
#include "types_b.cuh"
#include "pgb.cuh"
#include "cpuexp.hpp"
using namespace pgb;
enum { E = 3072, HC = 3, GH = 24, SD = 128, SV = 64, RH = 3, QKV = GH * (SD + RH * (SD + SV)), GV = GH * SV, AH = 16, HD = 256, IH = 4, IDIM = 128, TOPK = 2048, PEND = RH * (SD + SV) };
#define NOUNROLL _Pragma("unroll 1")
PGB_D float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v; }
PGB_D float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v; }
PGB_D float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
PGB_D float silu(float x) { return x * sigm(x); }
PGB_D float softplus(float x) { return log1pf(__expf(-fabsf(x))) + fmaxf(x, 0.f); }
template <class U> struct Quad; template <> struct Quad<uint16_t> { typedef uint2 T; }; template <> struct Quad<float> { typedef float4 T; };
PGB_D float4 qf(uint2 v) { return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)); }
PGB_D float4 qf(float4 v) { return v; }
template <class U> __global__ void k_fgemv(const U* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int K, int N) {   // 128 threads
    __shared__ float red[4]; typedef typename Quad<U>::T Q; const float4* xv = (const float4*)x;
    NOUNROLL for (int r = blockIdx.x; r < N; r += gridDim.x) { const Q* w = (const Q*)(W + (size_t)r * K); float a = 0.f;
        NOUNROLL for (int i = threadIdx.x; i < K / 4; i += 256) { Q v[2]; float4 u[2];
#pragma unroll
            for (int j = 0; j < 2; j++) { v[j] = __ldg(w + i + j * 128); u[j] = __ldg(xv + i + j * 128); }
#pragma unroll
            for (int j = 0; j < 2; j++) { const float4 p = qf(v[j]); a = fmaf(p.x, u[j].x, a); a = fmaf(p.y, u[j].y, a); a = fmaf(p.z, u[j].z, a); a = fmaf(p.w, u[j].w, a); } }
        a = wsum(a); __syncthreads(); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = a; __syncthreads(); if (threadIdx.x == 0) y[r] = red[0] + red[1] + red[2] + red[3]; __syncthreads(); } }
// Hyper-connections: X = mix * X + w * (u0 + u1), then up to two reads sum_s rd[s] X[s] -> RMS norm * gamma -> activations (and floats)
struct HcArg { float mix[9], w[3], rd[2][3]; const float *u0, *u1, *gamma[2]; uint4* q[2]; float *qs[2], *xf[2]; float eps; int upd, nr; };
// Delta-net, one block of 256 per head. State S[head][key 128][value 64]; the last token's three updates (keys, deltas) are pending and
// are applied when the state is next read, so S is read and written once per token.
struct GdpSeq { const float* h[4]; float *S, *pend; }; struct GdpArg { GdpSeq s[4]; };   // h[0] = this token's inputs (then the gate), h[1..3] = the tokens before
__global__ void k_gdp(const GdpArg A, const float4* __restrict__ cw,
        const float* __restrict__ ab, const float* __restrict__ dtb, const float* __restrict__ sa, float dmin, const float* __restrict__ nw, float eps, uint4* __restrict__ q, float* __restrict__ qs) {   // blocks: 24 heads per sequence
    __shared__ float k[4][SD], sv[RH][SV], kp[RH][SD], part[4][4][SV], red[6][4]; const int t = threadIdx.x, sq = blockIdx.x / GH, hk = blockIdx.x % GH, j = t & 63, g4 = t >> 6, w4 = (t >> 5) & 3;   // k[0..2] = keys, k[3] = query
    const float* __restrict__ h0 = A.s[sq].h[0]; const float* __restrict__ h1 = A.s[sq].h[1]; const float* __restrict__ h2 = A.s[sq].h[2]; const float* __restrict__ h3 = A.s[sq].h[3]; float* __restrict__ S = A.s[sq].S + (size_t)hk * SD * SV; float* __restrict__ pend = A.s[sq].pend + hk * PEND; ab += sq * 4 * GH;
    auto conv = [&](int c) { const float4 w = cw[c]; return silu(h3[c] * w.x + h2[c] * w.y + h1[c] * w.z + h0[c] * w.w); };
    float x[4] = {0.f, 0.f, 0.f, 0.f};
    if (t < SD) {
#pragma unroll
        for (int r = 0; r < 4; r++) { x[r] = conv(((r == 3 ? 0 : GH * (1 + r)) + hk) * SD + t); const float a = wsum(x[r] * x[r]); if (!(t & 31)) red[r][w4] = a; } }
    else { const int u = t - SD;
#pragma unroll
        for (int r = 0; r < RH; r++) { kp[r][u] = pend[r * SD + u]; if (u < SV) sv[r][u] = conv(GH * SD * 4 + (r * GH + hk) * SV + u); } }
    __syncthreads();
    if (t < SD) {
#pragma unroll
        for (int r = 0; r < 4; r++) { x[r] *= rsqrtf(red[r][0] + red[r][1] + red[r][2] + red[r][3] + 1e-6f); k[r][t] = x[r]; } }
    __syncthreads();
    if (t < SD) { const float g[6] = {x[0] * x[1], x[0] * x[2], x[1] * x[2], x[0] * x[3], x[1] * x[3], x[2] * x[3]};
#pragma unroll
        for (int i = 0; i < 6; i++) { const float a = wsum(g[i]); if (!(t & 31)) red[i][w4] = a; } }
    float lg = softplus(ab[hk] + dtb[hk]) * sa[hk]; if (dmin < 0.f) lg = fminf(fmaxf(lg, dmin), 0.f); const float gate = __expf(lg);
    float dp[RH], p[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int r = 0; r < RH; r++) dp[r] = pend[RH * SD + r * SV + j];
    NOUNROLL for (int i = g4 * 32; i < g4 * 32 + 32; i += 4) { float z[4];
#pragma unroll
        for (int u = 0; u < 4; u++) z[u] = S[(i + u) * SV + j];
#pragma unroll
        for (int u = 0; u < 4; u++) { float y = z[u];
#pragma unroll
            for (int r = 0; r < RH; r++) y = fmaf(kp[r][i + u], dp[r], y);
            y *= gate; S[(i + u) * SV + j] = y;
#pragma unroll
            for (int r = 0; r < 4; r++) p[r] = fmaf(y, k[r][i + u], p[r]); } }
#pragma unroll
    for (int r = 0; r < 4; r++) part[g4][r][j] = p[r];
    __syncthreads();
    if (t < SD) {
#pragma unroll
        for (int r = 0; r < RH; r++) pend[r * SD + t] = x[r]; }
    float o = 0.f;
    if (t < SV) { float g[6];
#pragma unroll
        for (int i = 0; i < 6; i++) g[i] = red[i][0] + red[i][1] + red[i][2] + red[i][3];
#pragma unroll
        for (int r = 0; r < 4; r++) p[r] = part[0][r][j] + part[1][r][j] + part[2][r][j] + part[3][r][j];
        const float d0 = (sv[0][j] - p[0]) * sigm(ab[GH + hk]), d1 = (sv[1][j] - p[1] - d0 * g[0]) * sigm(ab[2 * GH + hk]), d2 = (sv[2][j] - p[2] - d0 * g[1] - d1 * g[2]) * sigm(ab[3 * GH + hk]);
        pend[RH * SD + j] = d0; pend[RH * SD + SV + j] = d1; pend[RH * SD + 2 * SV + j] = d2;
        o = (p[3] + d0 * g[3] + d1 * g[4] + d2 * g[5]) * 0.08838834764831845f * silu(h0[QKV + hk * SV + j]); }
    __syncthreads();
    if (t < SV) { const float a = wsum(o * o); if (!(t & 31)) red[0][w4] = a; }
    __syncthreads();
    if (t < SV) act_store(o * rsqrtf((red[0][0] + red[0][1]) / SV + eps) * nw[hk * SV + j], q, qs, (sq * GV + hk * SV + j) >> 5); }
// ---- attention: one key/value head, 16 query heads, no rotary position; keys/values as fp16 ----
PGB_D uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return u & 0x80000000u ? ~u : u | 0x80000000u; }
// chunks of 32 positions per block; the staged value of (dimension d, position p) sits in bank (p + d) & 31, so writes along d and reads along p or d are conflict-free
PGB_D void attn_core(const float* __restrict__ qv, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ sel, int n, int c0, int cs, float* __restrict__ part, float2* __restrict__ pm) {   // chunks c0, c0 + cs, ..; 512 threads: warp = query head
    __shared__ float sb[4096], sq[AH * HD], sw[AH][32]; const int t = threadIdx.x, l = t & 31, h = t >> 5; __syncthreads(); NOUNROLL for (int i = t; i < AH * HD; i += 512) sq[i] = qv[i];
    float m = -INFINITY, z = 0.f, o[8];
#pragma unroll
    for (int i = 0; i < 8; i++) o[i] = 0.f;
    auto stage = [&](const __half* src, int c, int d0) { NOUNROLL for (int k = 0; k < 2; k++) { const int p = h + 16 * k, i = c * 32 + p; const bool ok = i < n; const __half* r = ok ? src + (size_t)(sel ? sel[i] : i) * HD + d0 + l : nullptr;
#pragma unroll
            for (int j = 0; j < 4; j++) sb[(l + 32 * j) * 32 + ((p + l) & 31)] = ok ? __half2float(r[32 * j]) : 0.f; } };
    NOUNROLL for (int c = c0; c * 32 < n; c += cs) { float s = 0.f;
        NOUNROLL for (int d0 = 0; d0 < HD; d0 += 128) { __syncthreads(); stage(K, c, d0); __syncthreads(); const float* a = sq + h * HD + d0;
            NOUNROLL for (int d = 0; d < 128; d += 4) {
#pragma unroll
                for (int u = 0; u < 4; u++) s = fmaf(a[d + u], sb[(d + u) * 32 + ((l + d + u) & 31)], s); } }
        const bool ok = c * 32 + l < n; s = ok ? s * 0.0625f : -INFINITY; const float nm = fmaxf(m, wmax(s)), sc = m == -INFINITY ? 0.f : __expf(m - nm); const float w = ok ? __expf(s - nm) : 0.f; m = nm; sw[h][l] = w; z = z * sc + wsum(w);
#pragma unroll
        for (int i = 0; i < 8; i++) o[i] *= sc;
        NOUNROLL for (int d0 = 0; d0 < HD; d0 += 128) { __syncthreads(); stage(V, c, d0); __syncthreads(); float a[4] = {0.f, 0.f, 0.f, 0.f};
            NOUNROLL for (int p = 0; p < 32; p++) { const float wp = sw[h][p]; const int b = (p + l) & 31;
#pragma unroll
                for (int j = 0; j < 4; j++) a[j] = fmaf(wp, sb[(l + 32 * j) * 32 + b], a[j]); }
#pragma unroll
            for (int j = 0; j < 4; j++) o[(d0 >> 5) + j] += a[j]; } }
    part += h * HD + l; NOUNROLL for (int i = 0; i < 8; i++) part[32 * i] = o[i]; if (l == 0) pm[h] = make_float2(m, z); }
__global__ void k_attn(const float* __restrict__ qv, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ sel, int n, float* __restrict__ part, float2* __restrict__ pm) { attn_core(qv, K, V, sel, n, blockIdx.x, gridDim.x, part + (size_t)blockIdx.x * AH * HD, pm + blockIdx.x * AH); }
__global__ void k_attn_fin(const float* __restrict__ part, const float2* __restrict__ pm, int nb, uint4* __restrict__ q, float* __restrict__ qs) { const int h = blockIdx.x, t = threadIdx.x; float M = -INFINITY, z = 0.f, o = 0.f;
    NOUNROLL for (int b = 0; b < nb; b++) M = fmaxf(M, pm[b * AH + h].x);
    NOUNROLL for (int b = 0; b < nb; b++) { const float2 p = pm[b * AH + h]; const float s = __expf(p.x - M); z += p.y * s; o += part[((size_t)b * AH + h) * HD + t] * s; }
    act_store(o / z, q, qs, (h * HD + t) >> 5); }
// ---- mixture of experts ----
// one block per sequence. Host mailbox of one layer and sequence (pinned): the card writes ids, weights and the expert input, then `req`; the CPU answers with its share, then `ack`
__global__ void k_latent(const float* __restrict__ y, const int* __restrict__ ids, const float* __restrict__ w, uint4* __restrict__ q, float* __restrict__ qs, Mail* __restrict__ m, int input, uint32_t seq) { const int t = threadIdx.x, c = blockIdx.x; m += c; ids += c * NU; w += c * NU; const float v = y[c * LAT + t]; act_store(v, q, qs, c * (LAT / 32) + (t >> 5));
    if (t < NU) { m->ids[t] = ids[t]; m->w[t] = w[t]; } if (input) m->lat[t] = v; __threadfence_system(); __syncthreads(); if (t == 0) m->req = seq; }
// ReLU after the soft clamp 16 tanh(x / 16), squared. Blocks of 1024 values.
// cnt (optional): {values, exact zeros, groups of 8, groups of 8 that are all zero}; ids/pt: blocks of experts that are not on the card are not counted
__global__ void k_relu2(const float* __restrict__ y, uint4* __restrict__ q, float* __restrict__ qs, uint64_t* __restrict__ cnt, const int* __restrict__ ids, const uint8_t* const* __restrict__ pt) { const int i = blockIdx.x * 1024 + threadIdx.x; const float v = y[i]; const float z = v > 0.f ? 16.f * tanhf(v * 0.0625f) : 0.f, a = z * z; act_store(a, q, qs, i >> 5);
    if (cnt && (!ids || pt[ids[blockIdx.x / (XF / 1024)]])) { const uint32_t b = __ballot_sync(0xffffffff, a == 0.f); if (!(threadIdx.x & 31)) { int g = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) g += ((b >> (8 * k)) & 255) == 255; atomicAdd((unsigned long long*)cnt, 32ull); atomicAdd((unsigned long long*)cnt + 1, (unsigned long long)__popc(b)); atomicAdd((unsigned long long*)cnt + 2, 4ull); atomicAdd((unsigned long long*)cnt + 3, (unsigned long long)g); } } }
__global__ void k_moefin(const float* __restrict__ yd, const int* __restrict__ ids, const float* __restrict__ w, const uint8_t* const* __restrict__ pt, Mail* __restrict__ m, uint32_t seq, const float* __restrict__ gamma, float eps, uint4* __restrict__ q, float* __restrict__ qs) {   // seq = 0: nothing on the CPU
    __shared__ float red[24]; const int t = threadIdx.x, c = blockIdx.x; m += c; ids += c * NU; w += c * NU; yd += c * NU * LAT; float v = 0.f; NOUNROLL for (int k = 0; k < NU; k++) if (pt[ids[k]]) v += w[k] * yd[k * LAT + t];
    if (seq) { if (t == 0) { const long long c0 = clock64(); NOUNROLL while (m->ack != seq) if (clock64() - c0 > 6000000000ll) { m->late = seq; break; } } __syncthreads(); v += *(const volatile float*)&m->sum[t]; }
    const float a = wsum(v * v); if (!(t & 31)) red[t >> 5] = a; __syncthreads(); float s = 0.f; NOUNROLL for (int i = 0; i < 24; i++) s += red[i]; act_store(v * rsqrtf(s / LAT + eps) * gamma[t], q, qs, c * (LAT / 32) + (t >> 5)); }
