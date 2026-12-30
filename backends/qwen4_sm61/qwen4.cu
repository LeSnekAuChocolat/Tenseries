/* SPDX-License-Identifier: MPL-2.0 */ // qwen4.cu - tenseries, mode B (sm_61: P6000 / P40), Qwen4 (llama.cpp arch qwen4exp). Batched prefill, token-by-token decode, state per slot.
// usage: qe MODEL.gguf NGRAM.gguf REFDIR [n_generate]      REFDIR from tools/llref (tokens.bin, logits.bin, t_<name>.bin)
#include <algorithm>
#include <atomic>
#include <sys/mman.h>
#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "types_b.cuh"
#include "pgb.cuh"
#include "gemm.cuh"
#include "gemm2.cuh"
#include "dsel.hpp"
#include "gemvn.cuh"
#include "gx.cuh"
#include "gxs.cuh"
#include <cublas_v2.h>
#include <cuda.h>
#include "../../common/gguf.hpp"
#include "../../common/cpu.h"
#include <chrono>
#include <cmath>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include <atomic>
#include <numeric>
using namespace pgb;
#define CK PGB_CK
// ---- fixed shape of this model family (checked against the GGUF at load) ----
enum { E = 2048, HC = 4, HD = E * HC, LR = 256, NEXP = 256, NUSE = 8, FF = 512, NH = 16, NKV = 2, HDIM = 256, IDIM = 128, IH = 4, KPOOL = 4, TOPK = 2048,
       SD = 128, SHK = 16, SHV = 32, QKV = 8192, ZD = 4096, NROT = 64, ACELL = 64 };

// ================= device helpers =================
// code size matters more than unrolling here: see k_gemv in pgb.cuh
#define NOUNROLL _Pragma("unroll 1")
PGB_D float wsum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    return v; }
PGB_D float wmax(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    return v; }
PGB_D float bsum(float v, float* red) { v = wsum(v); const int w = threadIdx.x >> 5, nw = blockDim.x >> 5; __syncthreads(); if (!(threadIdx.x & 31)) red[w] = v; __syncthreads();
    v = 0.f; NOUNROLL for (int i = 0; i < nw; i++) v += red[i]; __syncthreads(); return v; }
PGB_D float bmax(float v, float* red) { v = wmax(v); const int w = threadIdx.x >> 5, nw = blockDim.x >> 5; __syncthreads(); if (!(threadIdx.x & 31)) red[w] = v; __syncthreads();
    v = red[0]; NOUNROLL for (int i = 1; i < nw; i++) v = fmaxf(v, red[i]); __syncthreads(); return v; }
PGB_D float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
PGB_D float silu(float x) { return x / (1.f + __expf(-x)); }
PGB_D float ropev(const float* b, int i, int3 p, float base) {   // value i after rotation (pairs i, i + NROT/2 in the first NROT dims); the pairs take time, row and column in turn (interleaved M-RoPE, sections 11 11 10)
    if (i >= NROT) return b[i];
    const int h = NROT / 2, j = i & (h - 1); float s, c; const float pos = (float)(j % 3 == 0 ? p.x : j % 3 == 1 ? p.y : p.z); sincosf(pos * powf(base, -2.f * j / NROT), &s, &c);
    return i < h ? b[j] * c - b[j + h] * s : b[j] * s + b[j + h] * c; }

// float matrix (bf16 or f32, row-major). One block per row, partial results reduced in the block.
template <class U> struct Quad; template <> struct Quad<uint16_t> { typedef uint2 T; }; template <> struct Quad<float> { typedef float4 T; };
PGB_D float4 qf(uint2 v) { return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)); }
PGB_D float4 qf(float4 v) { return v; }
template <class U> __global__ void k_fgemv(const U* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int K, int N, int nc, int xst) {   // nc input vectors, xst floats apart; y[c][N]
    __shared__ float red[8]; typedef typename Quad<U>::T Q;
    for (int u = blockIdx.x; u < N * nc; u += gridDim.x) { const int r = u / nc, c = u % nc;
        const Q* w = (const Q*)(W + (size_t)r * K); const float4* xv = (const float4*)(x + (size_t)c * xst); float a = 0.f;
        for (int i = threadIdx.x; i < K / 4; i += 4 * blockDim.x) {
            Q v[4]; float4 u[4];
#pragma unroll
            for (int j = 0; j < 4; j++) if (i + j * (int)blockDim.x < K / 4) { v[j] = __ldg(w + i + j * blockDim.x); u[j] = __ldg(xv + i + j * blockDim.x); }
#pragma unroll
            for (int j = 0; j < 4; j++) if (i + j * (int)blockDim.x < K / 4) { const float4 p = qf(v[j]); a = fmaf(p.x, u[j].x, a); a = fmaf(p.y, u[j].y, a); a = fmaf(p.z, u[j].z, a); a = fmaf(p.w, u[j].w, a); }
        }
        a = bsum(a, red); if (threadIdx.x == 0) y[c * N + r] = a;
    }
}
// residual update and grouped norm, one block per stream:
//   X[s] += 2 sigmoid(inject[s]) * out;   xn[s] = rmsnorm(X[s]) * gamma[s]  -> activations for the hc_down GEMV
struct Upd { const float* o; int ko; const float* wo; const float* o2; const float* g2; const float* inj; };   // out = sum_k o[k] (* wo[k]) + sigmoid(g2) * o2; inj[s] = scatter weight of stream s
__global__ void k_update_norm(float* __restrict__ X, Upd u, const float* __restrict__ gamma, float eps, float* __restrict__ xn, uint4* __restrict__ q, float* __restrict__ qs) {
    __shared__ float red[32]; const int s = blockIdx.x; float x[8]; const int n = E / blockDim.x; float inj = 0.f;
    if (u.o) inj = u.inj[s];
    const float g2 = u.o2 ? sigm(u.g2[0]) : 0.f; float a = 0.f;
    for (int j = 0; j < n; j++) { const int d = threadIdx.x + j * blockDim.x; x[j] = X[s * E + d];
        if (u.o) { float v = 0.f; for (int k = 0; k < u.ko; k++) v += u.o[k * E + d] * (u.wo ? u.wo[k] : 1.f); if (u.o2) v += g2 * u.o2[d]; x[j] += inj * v; X[s * E + d] = x[j]; }
        a += x[j] * x[j]; }
    if (!gamma) return;
    const float r = rsqrtf(bsum(a, red) / E + eps);
    for (int j = 0; j < n; j++) { const int d = threadIdx.x + j * blockDim.x; const float v = x[j] * r * gamma[s * E + d]; xn[s * E + d] = v; if (q) act_store(v, q, qs, (s * E + d) >> 5); }
}
// Same update for the layer mixers, without the norm: the RMS of a stream is one scalar, so gamma * X goes to the hc_down GEMV
// unnormalised and k_hcup applies the scalar r_s to the partial sums of stream s. No block-wide reduction, many small blocks.
// ss[warp] = partial sums of squares (64 per stream).
template <int KO> __global__ void k_update(float* __restrict__ X, Upd u, const float* __restrict__ gamma, uint4* __restrict__ q, float* __restrict__ qs, float* __restrict__ ss) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, s = i / E, d = i % E, c = s / HC; float x = X[i];   // row c: every array holds the rows of the sequences one behind the other
    if (KO) { float a[KO + 1], b[KO + 1]; const float y = u.o2 ? u.o2[c * E + d] : 0.f, g = u.o2 ? u.g2[c] : 0.f, j = u.inj[s];
#pragma unroll
        for (int k = 0; k < KO; k++) { a[k] = u.o[(c * KO + k) * E + d]; b[k] = u.wo ? u.wo[c * KO + k] : 1.f; }
        float v = u.o2 ? sigm(g) * y : 0.f;
#pragma unroll
        for (int k = 0; k < KO; k++) v = fmaf(a[k], b[k], v);
        x = fmaf(j, v, x); X[i] = x; }
    act_store(x * gamma[i % HD], q, qs, i >> 5); const float a = wsum(x * x); if (!(threadIdx.x & 31)) ss[i >> 5] = a; }
// hc_up GEMV (Q8_0, 256 -> 4 x 2048) fused with its input activation (sum of the hc_down parts, silu) and its consumer
// (sigmoid gate, mean over the streams, quantization). Rows are stored so that one chunk holds 4 values of d for the 4 streams
// (fold = stream); a block of 8 warps makes 32 consecutive values = one activation record.
__global__ void k_hcup(const uint8_t* __restrict__ W, const float* __restrict__ lo, const float* __restrict__ ss, const float* __restrict__ X, const float* __restrict__ gamma, float eps,
        float* __restrict__ inj, float* __restrict__ mix, uint4* __restrict__ q, float* __restrict__ qs) {
    const int c = blockIdx.x / (E / 32), bx = blockIdx.x % (E / 32); lo += c * 8 * (LR + HC); ss += c * (HD / 32); X += c * HD; inj += c * HC; mix += c * E; q += c * (E / 32) * 4; qs += c * (E / 32);   // row c, one behind the other
    __shared__ uint32_t ah[8][8], al[8][8]; __shared__ float as[8], rs[HC], md[32]; const int t = threadIdx.x, lane = t & 31, wp = t >> 5, f = lane >> 3, sb = lane & 7;
    Frag<Q80> fr; const int item = bx * 8 + wp; load<Q80>(fr, W + Lay<Q80>::off(item, 0, E / 4, 32), lane, 32);
    { float a = ss[t]; a = wsum(a); if (lane == 0) md[wp] = a; }                                    // 256 partial sums: 2 warps per stream
    __syncthreads(); if (t < HC) rs[t] = rsqrtf((md[2 * t] + md[2 * t + 1]) / E + eps); __syncthreads();
    { float p[8];
#pragma unroll
      for (int k = 0; k < 8; k++) p[k] = lo[k * (LR + HC) + t];
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < HC; k++) v += rs[k] * (p[2 * k] + p[2 * k + 1]);
      v = silu(v * (1.f / HC)); const float m = wmax(fabsf(v)); const int x = __float2int_rn(v * (m > 0.f ? 32639.f / m : 0.f)), l = (int)(int8_t)(x & 0xff);
      ((uint8_t*)ah[wp])[lane] = (uint8_t)((x - l) >> 8); ((uint8_t*)al[wp])[lane] = (uint8_t)l; if (lane == 0) as[wp] = m * (1.f / 32639.f); }
    if (bx == 0 && t < HC) { float v = 0.f; for (int k = 0; k < HC; k++) v += rs[k] * (lo[2 * k * (LR + HC) + LR + t] + lo[(2 * k + 1) * (LR + HC) + LR + t]); inj[t] = 2.f * sigm(v * (1.f / HC)); }
    __syncthreads();
    float o[R]; const float sc = as[sb];
#pragma unroll
    for (int r = 0; r < R; r++) { int h = 0, l = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) { h = __dp4a((int)fr.w[r][k], (int)ah[sb][k], h); l = __dp4a((int)fr.w[r][k], (int)al[sb][k], l); }
        float v = (float)((h << 8) + l) * sc * __half2float(fr.d[r][0]);
#pragma unroll
        for (int o = 4; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
        const int i = f * E + item * 4 + r; v = X[i] * gamma[i] * rs[f] * sigm(v); v += __shfl_xor_sync(0xffffffff, v, 8); v += __shfl_xor_sync(0xffffffff, v, 16); o[r] = v * (1.f / HC); }
    if (lane < R) md[wp * 4 + lane] = lane == 0 ? o[0] : lane == 1 ? o[1] : lane == 2 ? o[2] : o[3];
    __syncthreads(); if (t < 32) { const int d = bx * 32 + t; mix[d] = md[t]; act_store(md[t], q, qs, bx); } }
__global__ void k_lo(const float* __restrict__ lo, int ks, int stride, float* __restrict__ out, uint4* __restrict__ q, float* __restrict__ qs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; float v = 0.f; for (int k = 0; k < ks; k++) v += lo[k * stride + i];
    v = silu(v * (1.f / HC)); if (out) out[i] = v; if (q) act_store(v, q, qs, i >> 5); }
__global__ void k_mix(const float* __restrict__ xn, const float* __restrict__ gate, float* __restrict__ m, uint4* __restrict__ q, float* __restrict__ qs) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x; float v = 0.f;
#pragma unroll
    for (int s = 0; s < HC; s++) v += xn[s * E + d] * sigm(gate[s * E + d]);
    v *= 1.f / HC; m[d] = v; act_store(v, q, qs, d >> 5); }

// linear attention (gated delta net), one block of 512 threads per value head. h[0..3]: qkv inputs at t, t-1, t-2, t-3.
// The rank-1 update of token t is kept pending (kp, dp) and folded into the state when token t+1 reads it: one pass over the state.
struct GSlot { const float* h[4]; float *S, *pend, *So, *pendo; };   // h[0..3]: qkv inputs at t, t-1, t-2, t-3 of this sequence
struct GSlots { GSlot s[4]; };
__global__ void k_gdn(GSlots G, const float* __restrict__ cw, const float* __restrict__ ba, const float* __restrict__ dtb, const float* __restrict__ sa, const float* __restrict__ nw,
        float eps, uint4* __restrict__ q, float* __restrict__ qs) {   // blocks: 32 heads per slot
    const int slot = blockIdx.x / SHV; const GSlot H = G.s[slot]; const float* S = H.S; const float* pend = H.pend; float* So = H.So; float* pendo = H.pendo; ba += slot * 64; q += slot * (ZD / 32) * 4; qs += slot * (ZD / 32);
    __shared__ float red[32], sq[SD], sk[SD], sv[SD], skp[SD], pa[4][SD], pb[4][SD];
    const int v = blockIdx.x % SHV, j = threadIdx.x & 127, g4 = threadIdx.x >> 7, hk = v % SHK;
    auto conv = [&](int c) { const float4 w = ((const float4*)cw)[c]; return silu(H.h[3][c] * w.x + H.h[2][c] * w.y + H.h[1][c] * w.z + H.h[0][c] * w.w); };
    float x = 0.f;
    if (g4 == 0) x = conv(hk * SD + j); else if (g4 == 1) x = conv((SHK + hk) * SD + j); else if (g4 == 2) sv[j] = conv((2 * SHK + v) * SD + j); else skp[j] = pend[v * 2 * SD + j];
    float a = wsum(x * x); __syncthreads(); if (!(threadIdx.x & 31)) red[threadIdx.x >> 5] = a; __syncthreads();
    if (g4 < 2) { const float* p = red + 4 * g4; (g4 ? sk : sq)[j] = x * rsqrtf(p[0] + p[1] + p[2] + p[3] + eps); }
    __syncthreads();
    const float gate = __expf(log1pf(__expf(-fabsf(ba[SHV + v] + dtb[v]))) * sa[v] + fmaxf(ba[SHV + v] + dtb[v], 0.f) * sa[v]);   // exp(softplus(alpha + b) * a)
    const float beta = sigm(ba[v]), dp = pend[v * 2 * SD + SD + j];
    float s1 = 0.f, s2 = 0.f; const float* Sv = S + (size_t)v * SD * SD; float* Svo = So + (size_t)v * SD * SD;
    for (int i = g4 * 32; i < g4 * 32 + 32; i += 8) { float t[8];
#pragma unroll
        for (int u = 0; u < 8; u++) t[u] = Sv[(i + u) * SD + j];
#pragma unroll
        for (int u = 0; u < 8; u++) { const float z = fmaf(skp[i + u], dp, t[u]) * gate; Svo[(i + u) * SD + j] = z; s1 = fmaf(z, sk[i + u], s1); s2 = fmaf(z, sq[i + u], s2); } }
    pa[g4][j] = s1; pb[g4][j] = s2;
    float kq = bsum(g4 == 0 ? sk[j] * sq[j] : 0.f, red);
    if (g4 == 0) {
        const float del = (sv[j] - (pa[0][j] + pa[1][j] + pa[2][j] + pa[3][j])) * beta;
        float o = (pb[0][j] + pb[1][j] + pb[2][j] + pb[3][j] + del * kq) * 0.08838834764831845f;
        pendo[v * 2 * SD + j] = sk[j]; pendo[v * 2 * SD + SD + j] = del;
        x = o; a = wsum(o * o); if (!(j & 31)) red[16 + (j >> 5)] = a; }
    __syncthreads();
    if (g4 == 0) { x *= rsqrtf((red[16] + red[17] + red[18] + red[19]) / SD + eps) * nw[j] * sigm(H.h[0][QKV + v * SD + j]); act_store(x, q, qs, (v * SD + j) >> 5); }
}
// router: top 8 of the softmax, weights renormalised over the 8 (= softmax over the 8). One pass: every value counts how many
// others beat it (ties: lower index first) and rank < 8 is selected.
__global__ void k_route(const float* __restrict__ l, int* __restrict__ ids, float* __restrict__ w) { l += (size_t)blockIdx.x * NEXP; ids += blockIdx.x * NUSE; w += blockIdx.x * NUSE;   // 1024 threads: value i & 255 against quarter i >> 8 (short dependent chains)
    __shared__ float4 sv[64]; __shared__ float tv[8]; __shared__ int cnt[4][256]; const int t = threadIdx.x, i = t & 255, q = t >> 8; if (t < 64) sv[t] = ((const float4*)l)[t]; __syncthreads();
    const float v = ((float*)sv)[i]; int r = 0;
    NOUNROLL for (int j = q * 16; j < q * 16 + 16; j++) { const float4 a = sv[j]; const int k = 4 * j; r += ((a.x > v || (a.x == v && k < i)) + (a.y > v || (a.y == v && k + 1 < i))) + ((a.z > v || (a.z == v && k + 2 < i)) + (a.w > v || (a.w == v && k + 3 < i))); }
    cnt[q][i] = r; __syncthreads(); if (t >= 256) return;
    r = (cnt[0][i] + cnt[1][i]) + (cnt[2][i] + cnt[3][i]); if (r < NUSE) { ids[r] = i; tv[r] = v; } __syncthreads();
    if (i < NUSE) { float s = 0.f; NOUNROLL for (int k = 0; k < NUSE; k++) s += __expf(tv[k] - tv[0]); w[i] = __expf(tv[i] - tv[0]) / s; } }
// swiglu for the 8 experts (y[m][gate | up]) and the shared expert; block m
__global__ void k_ffact(const float* __restrict__ y, const float* __restrict__ sg, int ksg, int sst, const float* __restrict__ su, int ksu, const float* __restrict__ mix, const float* __restrict__ gsh, float* __restrict__ gout,
        uint4* __restrict__ q, float* __restrict__ qs) {
    const int m = blockIdx.x, i = threadIdx.x; float g = 0.f, u = 0.f;
    if (m < NUSE) { g = y[m * 2 * FF + i]; u = y[m * 2 * FF + FF + i]; }
    else { NOUNROLL for (int k = 0; k < ksg; k++) g += sg[k * sst + i]; NOUNROLL for (int k = 0; k < ksu; k++) u += su[k * sst + i];
        __shared__ float red[16]; float a = 0.f; NOUNROLL for (int d = i; d < E; d += FF) a += mix[d] * gsh[d]; a = bsum(a, red); if (i == 0) gout[0] = a; }
    act_store(silu(g) * u, q, qs, (m * FF + i) >> 5);
}
__global__ void k_dot(const float* __restrict__ mix, const float* __restrict__ gsh, float* __restrict__ gout) {   // block of FF threads per sequence: the gate of the shared expert, summed as in k_ffact
    __shared__ float red[16]; const float* x = mix + blockIdx.x * E; float a = 0.f; NOUNROLL for (int d = threadIdx.x; d < E; d += FF) a += x[d] * gsh[d]; a = bsum(a, red); if (threadIdx.x == 0) gout[blockIdx.x] = a; }
// ---- PLE (n-gram embedding) block: kv = [key HD | value E]; hist ring of 16 normalized rows ----
__global__ void k_ple(float* __restrict__ X, const float* __restrict__ kv, const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc, const float* __restrict__ cw, float* __restrict__ hist, int pos, float eps) {
    __shared__ float red[32]; const int s = blockIdx.x; enum { n = E / 512 }; float k[n], x[n], a = 0.f, b = 0.f;
    for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; k[j] = kv[d]; x[j] = X[d]; a += k[j] * k[j]; b += x[j] * x[j]; }
    const float ra = rsqrtf(bsum(a, red) / E + eps), rb = rsqrtf(bsum(b, red) / E + eps); a = 0.f;
    for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; a += k[j] * ra * nk[d] * x[j] * rb * nq[d]; }
    a = bsum(a, red) / sqrtf((float)E); const float g = sigm((a > 0.f ? 1.f : a < 0.f ? -1.f : 0.f) * sqrtf(fmaxf(fabsf(a), 1e-6f))); b = 0.f;
    for (int j = 0; j < n; j++) { k[j] = kv[HD + threadIdx.x + j * 512] * g; b += k[j] * k[j]; }
    const float r = rsqrtf(bsum(b, red) / E + eps);
    for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; const float v = k[j] * r * nc[d]; hist[(pos & 15) * HD + d] = v; float o = v * cw[d * 4 + 3];
        for (int u = 1; u < 4; u++) if (pos >= 3 * u) o += hist[((pos - 3 * u) & 15) * HD + d] * cw[d * 4 + 3 - u]; X[d] = x[j] + k[j] + silu(o); } }
__global__ void k_embed(const float* __restrict__ e, float* __restrict__ X) { const int i = blockIdx.x * blockDim.x + threadIdx.x; X[i] = e[i % E]; }
__global__ void k_argmax(const float* __restrict__ l, int n, float* __restrict__ pv, int* __restrict__ out) {   // 256 blocks then block-free finish on the host side of pv
    const int per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = min(n, lo + per); __shared__ float red[8]; __shared__ int who; float m = -INFINITY; int id = 1 << 30;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) if (l[i] > m) { m = l[i]; id = i; } const float b = bmax(m, red); who = 1 << 30; __syncthreads(); if (m == b) atomicMin(&who, id); __syncthreads(); if (threadIdx.x == 0) { pv[blockIdx.x] = b; out[blockIdx.x] = who; } }

#include "prefill.cuh"
#include "attn_group.cuh"
#include "qsa.cuh"

// ================= host side =================
struct QM { uint32_t type = 0; int K = 0, N = 0, F = 1, M = 1, ks = 1; uint8_t* w = nullptr; size_t stride = 0; };
static std::map<uint32_t, uint4*> g_tab; static size_t g_wbytes = 0; static int g_nsm = 0;
template <class T> static T* dmalloc(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
static void init_tables() { cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0);
    for (uint32_t t : {21u, 18u, 16u, 17u, 22u, 29u, 23u, 12u, 13u, 14u, 8u}) visit(t, [&](auto tr) { typedef decltype(tr) T; std::vector<uint8_t> h(T::TAB); T::table(h.data()); g_tab[t] = (uint4*)dmalloc<uint8_t>(T::TAB); CK(cudaMemcpy(g_tab[t], h.data(), T::TAB, cudaMemcpyHostToDevice)); }); }
template <class Fn> static void parfor(int n, Fn f) { std::atomic<int> c{0}; std::vector<std::thread> th; for (int i = 0; i < 16; i++) th.emplace_back([&] { cpu::rest(); for (int j; (j = c++) < n;) f(j); }); for (auto& t : th) t.join(); }
// one or more tensors with equal K and type, concatenated along the rows, per expert
static QM up_q(const std::vector<const gguf::Tensor*>& ts) {
    QM m; m.type = ts[0]->type; m.K = ts[0]->ne[0]; m.M = ts[0]->ne[2]; m.F = fold_of(m.K); for (auto t : ts) { if (t->type != m.type || t->ne[0] != m.K) throw std::runtime_error("cannot merge " + t->name); m.N += t->ne[1]; }
    const bool ok = visit(m.type, [&](auto tr) { typedef decltype(tr) T; if (m.N % (R * m.F) || m.K % T::BW) throw std::runtime_error("shape " + ts[0]->name);
        const size_t rb = (size_t)(m.K / T::BW) * T::BB; m.stride = Lay<T>::mat_bytes(m.N / (R * m.F), m.K / 32 * m.F); std::vector<uint8_t> h(m.stride * m.M);
        const int ng = m.N / (R * m.F), sl = m.M == 1 ? 64 : 1, per = (ng + sl - 1) / sl;
        parfor(m.M * sl, [&](int j) { const int e = j / sl, g0 = j % sl * per; if (ts.size() == 1) repack<T>(ts[0]->data + rb * m.N * e, m.K, m.N, h.data() + m.stride * e, g0, g0 + per);
            else { std::vector<uint8_t> c(rb * m.N); size_t o = 0; for (auto t : ts) { memcpy(&c[o], t->data + rb * t->ne[1] * e, rb * t->ne[1]); o += rb * t->ne[1]; } repack<T>(c.data(), m.K, m.N, h.data() + m.stride * e, g0, g0 + per); } });
        m.w = dmalloc<uint8_t>(h.size()); CK(cudaMemcpy(m.w, h.data(), h.size(), cudaMemcpyHostToDevice)); g_wbytes += h.size(); });
    if (!ok) throw std::runtime_error("unsupported type for " + ts[0]->name);
    if (m.M == 1 && m.N / (R * m.F) < 600) m.ks = (m.K / 32 * m.F + 31) / 32; return m; }
static void gemv(const QM& m, const Act& a, float* y, cudaStream_t st, const int* ids = nullptr, int nm = 1, int per_mat = 0) {
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_gemv<T, 128>, 128, 0));
        const int need = (nm * (m.N / (R * m.F)) * m.ks + 3) / 4; launch_gemv<T, 128>(std::min(need, occ * g_nsm), st, m.w, m.stride, ids, nm, a.q, a.s, per_mat, g_tab[m.type], y, m.K, m.N, m.ks); }); }
struct FM { void* w = nullptr; int K = 0, N = 0; bool bf = true; };
static FM up_f(const std::vector<const gguf::Tensor*>& ts) { FM m; m.K = ts[0]->ne[0]; size_t n = 0; std::vector<uint32_t> h;
    for (auto t : ts) { if ((t->type != 30 && t->type != 0) || t->ne[0] != m.K) throw std::runtime_error("float matrix " + t->name); m.N += t->ne[1]; n = (size_t)m.K * m.N; const size_t o = h.size(); h.resize(n); if (t->type == 0) memcpy(&h[o], t->data, (n - o) * 4); else for (size_t i = o; i < n; i++) h[i] = (uint32_t)((const uint16_t*)t->data)[i - o] << 16; }
    m.bf = std::all_of(h.begin(), h.end(), [](uint32_t v) { return !(v & 0xffff); }); std::vector<uint16_t> c; if (m.bf) { c.resize(n); for (size_t i = 0; i < n; i++) c[i] = h[i] >> 16; }
    const size_t b = n * (m.bf ? 2 : 4); m.w = dmalloc<uint8_t>(b); CK(cudaMemcpy(m.w, m.bf ? (const void*)c.data() : h.data(), b, cudaMemcpyHostToDevice)); g_wbytes += b; return m; }
static void fgemv(const FM& m, const float* x, float* y, cudaStream_t st, int nc = 1, int xst = 0) { const int g = std::min(m.N * nc, g_nsm * 16); if (m.bf) k_fgemv<uint16_t><<<g, 128, 0, st>>>((const uint16_t*)m.w, x, y, m.K, m.N, nc, xst); else k_fgemv<float><<<g, 128, 0, st>>>((const float*)m.w, x, y, m.K, m.N, nc, xst); }

struct HCW { float* gamma; QM down; uint8_t* up; float4* wi; };   // wi: the last 4 rows of `down` as floats, [8192] x 4 (prefill)
static float4* up_wi(const gguf::Tensor& t) { std::vector<float> r(HD), o(HD * 4); for (int k = 0; k < 4; k++) { ggml_get_type_traits((ggml_type)t.type)->to_float(t.data + (size_t)(LR + k) * (HD / 32 * 34), r.data(), HD); for (int i = 0; i < HD; i++) o[i * 4 + k] = r[i]; } float4* p = dmalloc<float4>(HD); CK(cudaMemcpy(p, o.data(), HD * 16, cudaMemcpyHostToDevice)); g_wbytes += HD * 16; return p; }
static uint8_t* up_hcup(const gguf::Tensor& t) { if (t.type != 8 || t.ne[0] != LR || t.ne[1] != HD) throw std::runtime_error(t.name + ": expected Q8_0 256 x 8192"); const size_t rb = LR / 32 * 34; std::vector<uint8_t> c(rb * HD), h(Lay<Q80>::mat_bytes(E / 4, 32));
    for (int d = 0; d < E; d++) for (int s = 0; s < HC; s++) memcpy(&c[((d >> 2) * 16 + s * 4 + (d & 3)) * rb], t.data + ((size_t)s * E + d) * rb, rb);
    repack<Q80>(c.data(), LR, HD, h.data()); uint8_t* p = dmalloc<uint8_t>(h.size()); CK(cudaMemcpy(p, h.data(), h.size(), cudaMemcpyHostToDevice)); g_wbytes += h.size(); return p; }
struct Layer { bool rec; HCW ha, hf; QM qkvz, out, q; FM ba, kvi; float *cw, *dtb, *sa, *nw; AttnW an; FM router; QM gu, dn, sg, su, sd; bool smerge; float* gsh; };
struct SLayer { float *hist = nullptr, *S = nullptr, *pend = nullptr; AttnC c{}; }; struct KvArr { CUdeviceptr p; int kind; std::vector<int> ch; CUdeviceptr alt = 0; std::vector<int> av; };   // alt, av: second view for reading prompts (KvPool::view), av[chunk] = what is mapped there, -1 nothing
     // address range and the chunks mapped so far. kind 0: keys or values of a layer, 1: scales, 2: pooled keys
struct Slot { std::vector<SLayer> L; float* phist; int n_ctx; std::vector<int3> rp; std::vector<KvArr> kv; int cap = 0; };   // cap: tokens the mapped chunks can hold.   // rp: rotary position {time, row, column} of every token; empty while the sequence is text only (then = cell number)
struct Model { int nl; float eps, base; std::vector<Layer> L; float* hgamma; FM hdown, hup; QM out; FM ple; float *pnk, *pnq, *pnc, *pcw; int ple_il; const uint16_t* emb; const uint8_t* ng; uint64_t mul[3]; std::vector<uint64_t> off, voc; int eos, nvocab, img; };
static float* up_v(const gguf::Tensor& t) { size_t n = 1; for (int d = 0; d < t.ndim; d++) n *= t.ne[d]; std::vector<float> h(n); if (t.type == 0) memcpy(h.data(), t.data, n * 4); else if (t.type == 30) for (size_t i = 0; i < n; i++) { uint32_t v = (uint32_t)((const uint16_t*)t.data)[i] << 16; memcpy(&h[i], &v, 4); } else throw std::runtime_error("vector " + t.name);
    float* p = dmalloc<float>(n); CK(cudaMemcpy(p, h.data(), n * 4, cudaMemcpyHostToDevice)); return p; }
// arrays of exact uint64 (the shared reader keeps doubles: values below 2^53 are exact, these are ~2^45)
static Model load(const gguf::File& f, const gguf::File& ng) {
    Model m; const std::string a = "qwen4exp."; auto req = [&](const char* k, double v) { if (f.num(a + k) != v) throw std::runtime_error(std::string("unexpected ") + k); };
    req("embedding_length", E); req("hyper_connection.count", HC); req("hyper_connection.low_rank", LR); req("expert_count", NEXP); req("expert_used_count", NUSE); req("expert_feed_forward_length", FF); req("attention.head_count", NH); req("attention.head_count_kv", NKV);
    req("attention.key_length", HDIM); req("attention.indexer.head_count", IH); req("attention.indexer.key_length", IDIM); req("attention.indexer.top_k", TOPK); req("ssm.state_size", SD); req("ssm.group_count", SHK); req("ssm.time_step_rank", SHV); req("rope.dimension_count", NROT); req("ple.ngram_size", 3); req("ple.conv_kernel", 4);
    m.nl = (int)f.num(a + "block_count") - (int)f.num(a + "nextn_predict_layers", 0); m.eps = f.num(a + "attention.layer_norm_rms_epsilon"); m.base = f.num(a + "rope.freq_base"); m.ple_il = (int)f.val(a + "ple.layers").arr[0]; m.eos = (int)f.num(a + "ple.eos_token_id"); m.img = (int)f.num(a + "ple.image_token_id", m.eos); { const auto r = f.val(a + "rope.dimension_sections").arr; if (r.size() < 3 || r[0] != 11 || r[1] != 11 || r[2] != 10) throw std::runtime_error("rope sections"); }
    for (int i = 0; i < 3; i++) m.mul[i] = (uint64_t)f.val(a + "ple.layer_multipliers").arr[i]; for (double v : f.val(a + "ple.head_offsets").arr) m.off.push_back((uint64_t)v); for (double v : f.val(a + "ple.head_vocab_sizes").arr) m.voc.push_back((uint64_t)v);
    auto T = [&](const std::string& n) { return &f.tensor(n); }; m.emb = (const uint16_t*)T("token_embd.weight")->data; m.nvocab = T("token_embd.weight")->ne[1]; m.ng = ng.tensor("per_layer_token_embd.weight").data;
    m.hgamma = up_v(*T("output_hc_norm.weight")); m.hdown = up_f({T("output_hc_down.weight")}); m.hup = up_f({T("output_hc_up.weight")}); m.out = up_q({T("output.weight")});
    for (int il = 0; il < m.nl; il++) { const std::string b = "blk." + std::to_string(il) + "."; auto t = [&](const char* n) { return T(b + n + std::string(".weight")); }; Layer l;
        l.ha = {up_v(*t("hc_attn_norm")), up_q({t("hc_attn_down_inject")}), up_hcup(*t("hc_attn_up")), up_wi(*t("hc_attn_down_inject"))}; l.hf = {up_v(*t("hc_ffn_norm")), up_q({t("hc_ffn_down_inject")}), up_hcup(*t("hc_ffn_up")), up_wi(*t("hc_ffn_down_inject"))};
        l.rec = f.has(b + "attn_qkv_gate.weight");
        if (l.rec) { l.qkvz = up_q({t("attn_qkv_gate")}); l.out = up_q({t("ssm_out")}); l.ba = up_f({t("ssm_beta_alpha")}); l.cw = up_v(*t("ssm_conv1d")); l.dtb = up_v(*T(b + "ssm_dt.bias")); l.sa = up_v(*T(b + "ssm_a")); l.nw = up_v(*t("ssm_norm")); }
        else { l.q = up_q({t("attn_q")}); l.out = up_q({t("attn_output")}); l.kvi = up_f({t("attn_k"), t("attn_v"), t("indexer.q_proj"), t("indexer.k_proj")}); l.an = {up_v(*t("attn_q_norm")), up_v(*t("attn_k_norm")), up_v(*t("indexer.q_norm")), up_v(*t("indexer.k_norm"))}; }
        l.router = up_f({t("ffn_gate_inp")}); l.gu = up_q({t("ffn_gate_exps"), t("ffn_up_exps")}); l.dn = up_q({t("ffn_down_exps")}); l.smerge = t("ffn_gate_shexp")->type == t("ffn_up_shexp")->type; if (l.smerge) l.sg = up_q({t("ffn_gate_shexp"), t("ffn_up_shexp")}); else { l.sg = up_q({t("ffn_gate_shexp")}); l.su = up_q({t("ffn_up_shexp")}); } l.sd = up_q({t("ffn_down_shexp")}); l.gsh = up_v(*t("ffn_gate_inp_shexp")); m.L.push_back(l); }
    const std::string b = "blk." + std::to_string(m.ple_il) + "."; auto t = [&](const char* n) { return T(b + n + std::string(".weight")); };
    m.ple = up_f({t("ple_key"), t("ple_value")}); m.pnk = up_v(*t("ple_norm_key")); m.pnq = up_v(*t("ple_norm_query")); m.pnc = up_v(*t("ple_norm_conv")); m.pcw = up_v(*t("ple_conv1d"));
    return m; }
static size_t g_sbytes = 0; template <class T> static T* smalloc(size_t n) { g_sbytes += n * sizeof(T); return dmalloc<T>(n); }
// ---- KV pool: 2 MB chunks of card memory shared by all slots. Every slot has address ranges for n_ctx tokens; chunks are mapped into them as its
// sequence grows (CUDA virtual memory), so the kernels see plain arrays. Per attention layer: keys and values, 512 bytes per token each; per slot: the
// scales and the pooled keys of all layers interleaved (prefill.cuh). Whoever unmaps must have no kernel running on the slot.
#define DK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* m_ = nullptr; cuGetErrorString(r_, &m_); fprintf(stderr, "CU %s @%d: %s\n", #x, __LINE__, m_ ? m_ : "?"); exit(1); } } while (0)
// Two tiers: card memory first; what does not fit there goes to pinned RAM, chunk by chunk (mapped at the same address, read over PCIe). Slots have a rank (0 idle,
// 1 reading a prompt, 2 writing): a slot may only push out chunks of slots with a lower rank, least recently used first, so chunks cannot bounce between active slots.
// Within a slot keys and values (kind 0) go first: attention reads only the selected tokens there, but scans the pooled keys and scales of the whole context.
enum { RAMC = 1 << 24, BUFC = 1 << 25 };   // chunk number + RAMC: a chunk in RAM, + BUFC: a chunk of the buffer (view)
static double kvp_mem_available() { FILE* f = fopen("/proc/meminfo", "r"); if (!f) return 0; char l[128]; double kb = 0; while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %lf", &kb) == 1) break; fclose(f); return kb * 1024; }
static struct KvPool { size_t gran = 0; int nl = 0, dev = 0; std::vector<CUmemGenericAllocationHandle> h, rh; std::vector<int> free, rfree, unborn; CUdeviceptr home = 0, rhome = 0; int ram_max = 0, ram_used = 0; bool idle_only = false;   // idle_only: only idle slots may lie in RAM
   
    std::vector<Slot>* slots = nullptr; int rank[4] = {}; int busy = -1; uint64_t used[4] = {}, tick = 0; double reserve = 6e9; std::atomic<int> nv[4], nr[4], ram_live{0}; std::atomic<int64_t> in{0}, out{0}, us{0};   // in / out: chunks moved RAM -> card / card -> RAM
    size_t bytes(int kind, size_t n) const { const size_t np = (n + KPOOL - 1) / KPOOL; return kind == 0 ? np * KPOOL * NKV * HDIM : kind == 1 ? np * KPOOL * NKV * 2 * 4 * nl : (np + PKT - 1) / PKT * PKT * nl * IDIM * 2; }
    int chunks(int kind, size_t n) const { return (int)((bytes(kind, n) + gran - 1) / gran); }
    int need(size_t n) const { return n ? 2 * nl * chunks(0, n) + chunks(1, n) + chunks(2, n) : 0; }
    // tokens that one sequence can hold in c chunks
    int tokens(int c) const { size_t lo = 0, hi = (size_t)1 << 24; while (lo + KPOOL < hi) { const size_t m = (lo + hi) / 2 & ~(size_t)(KPOOL - 1); if (need(m) <= c) lo = m; else hi = m; } return (int)lo; }
    void access(CUdeviceptr p, size_t n) { CUmemAccessDesc a = {}; a.location.type = CU_MEM_LOCATION_TYPE_DEVICE; a.location.id = dev; a.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; DK(cuMemSetAccess(p, n, &a, 1)); }
    bool create(int x) { const bool r = x >= RAMC; CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = r ? CU_MEM_LOCATION_TYPE_HOST : CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = r ? 0 : dev; if (cuMemCreate(&handle(x), gran, &p, 0) != CUDA_SUCCESS) return false; DK(cuMemMap(at(x), gran, 0, handle(x), 0)); access(at(x), gran); if (r) ram_live++; return true; }
    CUmemGenericAllocationHandle& handle(int x) { return x >= BUFC ? bh[x - BUFC] : x >= RAMC ? rh[x - RAMC] : h[x]; }
    // Reading a prompt with keys and values in RAM: every group of tokens would fetch its pools over the bus again. Instead the chunks of a layer that lie in RAM are copied to a buffer on the card once per batch,
    // and the attention reads a second address range in which these chunks show the buffer. The buffer is the work memory for partial sums (Pre::gpart), which no matrix product uses during the attention
    std::vector<CUmemGenericAllocationHandle> bh; CUdeviceptr bhome = 0; struct Cp { int buf, x; };
    float* buffer(size_t bytes) { const int n = (int)((bytes + gran - 1) / gran); DK(cuMemAddressReserve(&bhome, (size_t)n * gran, gran, 0, 0)); CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev; bh.resize(n);
        for (int i = 0; i < n; i++) { if (cuMemCreate(&bh[i], gran, &p, 0) != CUDA_SUCCESS) throw std::runtime_error("not enough card memory for the work buffers"); map(bhome + (size_t)i * gran, BUFC + i); } return (float*)bhome; }
    void hide(KvArr& a, int c) { if (c < (int)a.av.size() && a.av[c] >= 0) { DK(cuMemUnmap(a.alt + (size_t)c * gran, gran)); a.av[c] = -1; } }
    // the second view of keys (k) and values of a layer for the first n tokens; cp: what has to be copied before it is read. No kernel may be running if `test` finds a change
    bool view(KvArr& k, KvArr& v, int n, int n_ctx, std::vector<Cp>& cp, bool test) { int b = 0; bool ch = false; cp.clear(); for (KvArr* a : {&k, &v}) for (int c = 0; c < chunks(0, n); c++) { const int x = a->ch[c], w = x >= RAMC && b < (int)bh.size() ? BUFC + b++ : x; if (w >= BUFC) cp.push_back({w - BUFC, x});
            if (c < (int)a->av.size() && a->av[c] == w) continue; ch = true; if (test) continue; if (!a->alt) { DK(cuMemAddressReserve(&a->alt, (size_t)chunks(0, n_ctx) * gran, gran, 0, 0)); a->av.assign(chunks(0, n_ctx), -1); } hide(*a, c); map(a->alt + (size_t)c * gran, w); a->av[c] = w; }
        return ch; }
    CUdeviceptr at(int x) const { return x >= BUFC ? bhome + (size_t)(x - BUFC) * gran : x >= RAMC ? rhome + (size_t)(x - RAMC) * gran : home + (size_t)x * gran; }   // second, fixed address of a chunk, for copies
    void init(int layers, size_t pool_tokens, double ram_gb = 0, int copies = 1) { nl = layers; CK(cudaGetDevice(&dev)); CK(cudaFree(0)); CUmemAllocationProp p = {}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; p.location.id = dev;
        DK(cuMemGetAllocationGranularity(&gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); const int n = need(pool_tokens) * copies; h.resize(n); for (int i = 0; i < 4; i++) nv[i] = nr[i] = 0; DK(cuMemAddressReserve(&home, (size_t)n * gran, gran, 0, 0)); if (const char* e = getenv("PE_RAM_KEEP_GB")) reserve = atof(e) * 1e9;
        for (int i = 0; i < n; i++) { if (!create(i)) throw std::runtime_error("not enough card memory for a KV pool of " + std::to_string(pool_tokens) + " tokens"); free.push_back(n - 1 - i); }
        ram_max = (int)(ram_gb * 1e9 / gran); if (ram_max > 0) { rh.resize(ram_max + 64); DK(cuMemAddressReserve(&rhome, rh.size() * gran, gran, 0, 0)); for (int i = (int)rh.size() - 1; i >= 0; i--) unborn.push_back(RAMC + i); } }   // 64 more than allowed for content: room for exchanges
    int ram_room() const { return std::max(0, ram_max - ram_used); }
    int get_ram(bool spare = false) { if (ram_used >= ram_max + (spare ? 64 : 0)) return -1; int x; if (!rfree.empty()) { x = rfree.back(); rfree.pop_back(); } else { if (unborn.empty() || (ram_live % 64 == 0 && kvp_mem_available() - 64.0 * gran < reserve)) return -1; x = unborn.back(); if (!create(x)) return -1; unborn.pop_back(); } ram_used++; return x; }
    void put(int x) { if (x < RAMC) { free.push_back(x); return; } ram_used--; if (rfree.size() < 128) { rfree.push_back(x); return; } DK(cuMemUnmap(at(x), gran)); DK(cuMemRelease(handle(x))); ram_live--; unborn.push_back(x); }
    void map(CUdeviceptr p, int x) { DK(cuMemMap(p, gran, 0, handle(x), 0)); access(p, gran); }
    void count(int s) { int v = 0, r = 0; for (auto& a : (*slots)[s].kv) for (int x : a.ch) (x >= RAMC ? r : v)++; nv[s] = v; nr[s] = r; }
    struct Mv { int s, a, c, to; };
    void move(const std::vector<Mv>& m) { if (m.empty()) return; const auto t0 = std::chrono::steady_clock::now(); CK(cudaDeviceSynchronize());
        for (auto& v : m) CK(cudaMemcpyAsync((void*)at(v.to), (void*)at((*slots)[v.s].kv[v.a].ch[v.c]), gran, cudaMemcpyDefault, 0)); CK(cudaDeviceSynchronize());
        for (auto& v : m) { auto& a = (*slots)[v.s].kv[v.a]; const CUdeviceptr p = a.p + (size_t)v.c * gran; hide(a, v.c); DK(cuMemUnmap(p, gran)); map(p, v.to); put(a.ch[v.c]); a.ch[v.c] = v.to; (v.to >= RAMC ? out : in)++; }
        for (auto& v : m) count(v.s); us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count(); }
    // move up to n chunks of slots with rank < r from the card to RAM; own >= 0: also keys and values of that slot
    int push_out(int n, int r, bool spare, int own = -1) { if (!slots) return 0; std::vector<int> o; for (int i = 0; i < (int)slots->size(); i++) if (rank[i] < r && i != own && i != busy) o.push_back(i); std::sort(o.begin(), o.end(), [&](int a, int b) { return rank[a] != rank[b] ? rank[a] < rank[b] : used[a] < used[b]; }); if (own >= 0) o.push_back(own);
        std::vector<Mv> m; auto take = [&](int s, int a) { auto& c = (*slots)[s].kv[a].ch; for (int i = (int)c.size() - 1; i >= 0 && (int)m.size() < n; i--) if (c[i] < RAMC) { const int x = get_ram(spare); if (x < 0) return false; m.push_back({s, a, i, x}); } return true; };
        bool ok = true; for (int s : o) { auto& kv = (*slots)[s].kv; for (int k = 0; k < (s == own ? 1 : 2) && ok; k++) for (int a = 0; a < (int)kv.size() && ok; a++) if ((kv[a].kind != 0) == (k == 1)) ok = take(s, a); if (!ok || (int)m.size() >= n) break; }
        move(m); return (int)m.size(); }
    void use(int s, int r) { rank[s] = r; used[s] = ++tick; }
    // chunks of active slots back to the card: into free chunks, or in exchange with slots of lower rank; pooled keys and scales also against the slot's own keys and values
    void balance() { for (int r = 2; r >= 1; r--) for (int s = 0; s < (int)slots->size(); s++) if (rank[s] == r && nr[s] > 0) for (int k = 1; k >= 0; k--) for (;;) {
        std::vector<Mv> m; auto& kv = (*slots)[s].kv; for (int a = 0; a < (int)kv.size(); a++) if ((kv[a].kind != 0) == (k == 1)) for (int c = 0; c < (int)kv[a].ch.size() && m.size() < 48; c++) if (kv[a].ch[c] >= RAMC) m.push_back({s, a, c, 0});
        if (m.empty()) break; if (free.size() < m.size()) push_out((int)(m.size() - free.size()), r, true, k ? s : -1); if (free.size() < m.size()) m.resize(free.size()); if (m.empty()) break; for (auto& v : m) { v.to = free.back(); free.pop_back(); } move(m); } }
} g_kv;
static void reset(Slot& s) { for (auto& l : s.L) if (l.S) { CK(cudaMemset(l.hist, 0, 4 * (QKV + ZD) * 4)); CK(cudaMemset(l.S, 0, SHV * SD * SD * 4)); CK(cudaMemset(l.pend, 0, SHV * 2 * SD * 4)); } CK(cudaMemset(s.phist, 0, 16 * HD * 4)); }
static Slot new_slot(const Model& m, int n_ctx) { Slot s; s.n_ctx = n_ctx; s.phist = smalloc<float>(16 * HD); const int nl = g_kv.nl; int a = 0;
    auto range = [&](int kind) { CUdeviceptr p; DK(cuMemAddressReserve(&p, (size_t)g_kv.chunks(kind, n_ctx) * g_kv.gran, g_kv.gran, 0, 0)); s.kv.push_back({p, kind, {}, 0, {}}); return p; }; float* sc = (float*)range(1); __half* pk = (__half*)range(2);
    for (auto& l : m.L) { SLayer x; if (l.rec) { x.hist = smalloc<float>(4 * (QKV + ZD)); x.S = smalloc<float>(SHV * SD * SD); x.pend = smalloc<float>(SHV * 2 * SD); }
        else { int8_t *k = (int8_t*)range(0), *v = (int8_t*)range(0); x.c = {k, v, sc + a * 16, sc + a * 16 + 8, smalloc<float>(KPOOL * IDIM), pk + (size_t)a * PKT * IDIM, nl}; a++; } s.L.push_back(x); } return s; }
// map chunks so that the slot can hold n tokens; false (and nothing changed) if the pool has too few
static bool kv_map(Slot& s, int n) { if (n <= s.cap && !g_kv.idle_only) return true; if (n > s.n_ctx) return false; int miss = 0; for (auto& a : s.kv) miss += std::max(0, g_kv.chunks(a.kind, n) - (int)a.ch.size()); int me = -1; if (g_kv.slots) for (int i = 0; i < (int)g_kv.slots->size(); i++) if (&(*g_kv.slots)[i] == &s) me = i;
    if (g_kv.idle_only && me >= 0) {   // room on the card for what is missing and for the slot's own chunks in RAM; only idle slots make way. false: the caller cuts idle caches or waits
        const int own = g_kv.nr[me], want = miss + own; if (!want) { s.cap = std::max(s.cap, n); return true; } if (want > (int)g_kv.free.size()) { g_kv.busy = me; g_kv.push_out(want - (int)g_kv.free.size(), 1, false); g_kv.busy = -1; } if (want > (int)g_kv.free.size()) return false;
        if (own) { std::vector<KvPool::Mv> m; for (int a = 0; a < (int)s.kv.size(); a++) for (int c = 0; c < (int)s.kv[a].ch.size(); c++) if (s.kv[a].ch[c] >= RAMC) { m.push_back({me, a, c, g_kv.free.back()}); g_kv.free.pop_back(); } g_kv.move(m); }
        if (n <= s.cap) return true; }
    int fr = (int)g_kv.free.size(); if (miss > fr + g_kv.ram_room()) return false; if (miss > fr && me >= 0) { g_kv.push_out(miss - fr, std::max(1, g_kv.rank[me]), false); fr = (int)g_kv.free.size(); }
    std::vector<int> x; while ((int)x.size() < miss) { int c; if (!g_kv.free.empty()) { c = g_kv.free.back(); g_kv.free.pop_back(); } else c = g_kv.get_ram(); if (c < 0) { for (int y : x) g_kv.put(y); return false; } x.push_back(c); }
    size_t k = 0; for (int pass = 1; pass >= 0; pass--) for (auto& a : s.kv) if ((a.kind != 0) == (pass == 1)) for (int c1 = g_kv.chunks(a.kind, n); (int)a.ch.size() < c1; k++) { g_kv.map(a.p + a.ch.size() * g_kv.gran, x[k]); a.ch.push_back(x[k]); }   // card chunks come first in x: pooled keys and scales get them
    s.cap = n; if (me >= 0) g_kv.count(me); return true; }
// give back the chunks beyond n tokens
static void kv_unmap(Slot& s, int n) { for (auto& a : s.kv) { const size_t c = n ? g_kv.chunks(a.kind, n) : 0; while (a.ch.size() > c) { g_kv.hide(a, (int)a.ch.size() - 1); DK(cuMemUnmap(a.p + (a.ch.size() - 1) * g_kv.gran, g_kv.gran)); g_kv.put(a.ch.back()); a.ch.pop_back(); } } s.cap = std::min(s.cap, n); if (g_kv.slots) for (int i = 0; i < (int)g_kv.slots->size(); i++) if (&(*g_kv.slots)[i] == &s) g_kv.count(i); }
// the first n tokens of slot s into slot d (which holds room for them); chunk by chunk, because one copy must not span two kinds of memory
static void kv_dup(Slot& d, const Slot& s, int n, cudaStream_t st) { for (size_t i = 0; i < d.kv.size(); i++) { const size_t b = g_kv.bytes(d.kv[i].kind, n); for (size_t o = 0; o < b; o += g_kv.gran) CK(cudaMemcpyAsync((void*)(d.kv[i].p + o), (const void*)(s.kv[i].p + o), std::min(g_kv.gran, b - o), cudaMemcpyDefault, st)); } }

struct Work { float* tm; uint8_t* q; float *emb, *X, *xn, *lo, *gate, *mix, *y, *ba, *qg, *kvi, *qs, *iq, *sc, *part, *pm, *rl, *wE, *ysg, *ysu, *ysd, *gsh, *yd, *yo, *kv, *los, *logits; int *sel, *ids; Act aH, aL, aM, aO, aF; float *ss, *inj; float* pv; int *pi, *ident; };
static Act act_alloc(int K) { return {dmalloc<uint4>(K / 32 * 4), dmalloc<float>(K / 32)}; }
static std::map<std::string, std::vector<float>> g_dump; static bool g_dumping = false;
static void dump(const std::string& n, const float* p, size_t c) { if (!g_dumping) return; std::vector<float> h(c); CK(cudaMemcpy(h.data(), p, c * 4, cudaMemcpyDeviceToHost)); g_dump[n] = h; }
static bool g_prof = false; static std::vector<std::pair<const char*, cudaEvent_t>> g_ev;
static void P(const char* l, cudaStream_t st) { if (!g_prof) return; cudaEvent_t e; cudaEventCreate(&e); cudaEventRecord(e, st); g_ev.push_back({l, e}); }
// host: token embedding and n-gram rows -> [E | 16*128] floats
// g_cold: the n-gram table may still be on disk; then host_embed(.., nullptr) first asks for all rows at once (o == nullptr: hints only)
static std::atomic<bool> g_cold{false};
static void host_embed(const Model& m, const std::vector<int>& tk, int pos, float* o) {
    if (o) { const uint16_t* e = m.emb + (size_t)tk[pos] * E; for (int i = 0; i < E; i++) { const uint32_t v = (uint32_t)e[i] << 16; memcpy(o + i, &v, 4); } }
    int c[3] = {tk[pos], m.eos, m.eos}; bool cut = false; for (int s = 1; s < 3; s++) { const int t = cut || pos < s ? -1 : tk[pos - s]; cut = cut || t < 0 || t == m.eos; c[s] = cut ? m.eos : t; }
    for (int n = 2; n <= 3; n++) { uint64_t x = 0; for (int j = 0; j < n; j++) x ^= (uint64_t)c[j] * m.mul[j]; for (int g = 0; g < 8; g++) { const int h = (n - 2) * 8 + g; const uint8_t* r = m.ng + (x % m.voc[h] + m.off[h]) * (128 / 32 * 34);
        if (!o) { const uintptr_t a = (uintptr_t)r & ~(uintptr_t)4095; madvise((void*)a, (uintptr_t)r + 136 - a, MADV_WILLNEED); continue; }
        for (int b = 0; b < 4; b++, r += 34) { uint16_t d; memcpy(&d, r, 2); const float s = ggml_fp16_to_fp32(d); for (int i = 0; i < 32; i++) o[E + h * 128 + b * 32 + i] = s * (int8_t)r[2 + i]; } } } }
static cudaStream_t g_side[2]; static cudaEvent_t g_e[64]; static int g_ei = 0; static bool g_serial = false;
static void init_side() { for (auto& x : g_side) CK(cudaStreamCreate(&x)); for (auto& e : g_e) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); g_serial = getenv("CONCURRENT") == nullptr; }   // measured: 11.9 ms serial, 13.0 ms with side streams
// side(i, st): stream i continues from the work queued so far on st; join(i, st): st waits for stream i
__attribute__((unused)) static cudaStream_t side(int i, cudaStream_t st) { if (g_serial || g_prof) return st; cudaEvent_t e = g_e[g_ei++ & 63]; CK(cudaEventRecord(e, st)); CK(cudaStreamWaitEvent(g_side[i], e, 0)); return g_side[i]; }
static void join(int i, cudaStream_t st) { if (g_serial || g_prof) return; cudaEvent_t e = g_e[g_ei++ & 63]; CK(cudaEventRecord(e, g_side[i])); CK(cudaStreamWaitEvent(st, e, 0)); }
static void hc_mix(Model& m, Work& w, const HCW& h, const Upd& u, float* inj, cudaStream_t st) {
    const int g = HD / 128; auto go = [&](auto k) { k_update<decltype(k)::value><<<g, 128, 0, st>>>(w.X, u, h.gamma, w.aH.q, w.aH.s, w.ss); };
    switch (u.o ? u.ko : 0) { case 0: go(std::integral_constant<int, 0>()); break; case 1: go(std::integral_constant<int, 1>()); break; case 2: go(std::integral_constant<int, 2>()); break; case 4: go(std::integral_constant<int, 4>()); break; case 8: go(std::integral_constant<int, 8>()); break; default: throw std::runtime_error("update parts"); }
    P("update", st); if (h.down.ks != 8) throw std::runtime_error("hc_down split"); gemv(h.down, w.aH, w.lo, st); P("hc_down", st);
    k_hcup<<<E / 32, 256, 0, st>>>(h.up, w.lo, w.ss, w.X, h.gamma, m.eps, inj, w.mix, w.aM.q, w.aM.s); P("hc_up+mix", st); }
struct Pre; template <int NC> static void hc_mix_n(Model& m, Pre& p, const HCW& h, const Upd& u, cudaStream_t st);
static void tail(Model& m, Work& w, const Upd& u, cudaStream_t st);
// decode: rotary positions of the token and of its pool, for a slot whose sequence holds an image (or beside one)
static void dec_rope(ARows& a, int c, const Slot& s, int pos) { if (s.rp.empty()) { const int q = pos & ~(KPOOL - 1); a.cur[c] = make_int3(pos, pos, pos); a.first[c] = make_int3(q, q, q); } else { a.cur[c] = s.rp.at(pos); a.first[c] = s.rp.at(pos & ~(KPOOL - 1)); } a.mp = 2; }
static void decode(Model& m, Work& w, Slot& sl, int pos, cudaStream_t st) {
    P("start", st); k_embed<<<HD / 256, 256, 0, st>>>(w.emb, w.X); P("embed", st); Upd none{}, u = none;
    for (int il = 0; il < m.nl; il++) { Layer& l = m.L[il]; SLayer& sy = sl.L[il]; const std::string s = "-" + std::to_string(il);
        if (il == m.ple_il) { k_update_norm<<<HC, 512, 0, st>>>(w.X, u, nullptr, m.eps, nullptr, nullptr, nullptr); u = none; fgemv(m.ple, w.emb + E, w.kv, st); k_ple<<<HC, 512, 0, st>>>(w.X, w.kv, m.pnk, m.pnq, m.pnc, m.pcw, sl.phist, pos, m.eps); P("ple", st); }
        hc_mix(m, w, l.ha, u, w.inj, st); if (g_dumping && il) dump("l_last-" + std::to_string(il - 1) + (il == m.ple_il ? "+ple" : ""), w.X + 3 * E, E);
        if (l.rec) { float* h[4]; for (int i = 0; i < 4; i++) h[i] = sy.hist + (size_t)((pos - i) & 3) * (QKV + ZD);
            auto sa = side(0, st); gemv(l.qkvz, w.aM, h[0], st); P("qkvz", st); fgemv(l.ba, w.mix, w.ba, sa); join(0, st); P("beta_alpha", st); dump("z" + s, h[0] + QKV, ZD);
            k_gdn<<<SHV, 512, 0, st>>>(GSlots{{{{h[0], h[1], h[2], h[3]}, sy.S, sy.pend, sy.S, sy.pend}}}, l.cw, w.ba, l.dtb, l.sa, l.nw, m.eps, w.aO.q, w.aO.s); P("gdn", st);
        } else {
            auto sa = side(0, st); gemv(l.q, w.aM, w.qg, st); P("attn_q", st); fgemv(l.kvi, w.mix, w.kvi, sa); join(0, st); P("attn_kv+idx", st);
            ARows ar{{sy.c}, {pos}, 0}; dec_rope(ar, 0, sl, pos); p_qk<<<NH + NKV, 256, 0, st>>>(w.qg, l.q.ks, w.kvi, l.an, ar, 1, m.eps, m.base, w.q, w.qs); p_idx<<<IH + 1, 128, 0, st>>>(w.kvi, l.an, ar, 1, m.eps, m.base, w.iq); p_ik<<<1, 128, 0, st>>>(w.kvi, ar, 1); P("qk+idx prep", st);
            const int np = (pos + 1) / KPOOL, ns = std::min(np, TOPK / KPOOL), nch = (ns + ((pos + 1) % KPOOL > 0) + 15) / 16;
            if (np > ns) { const int nt = (np + SPB - 1) / SPB; p_score1<<<nt, 256, 0, st>>>(w.iq, ar, np, w.sc, np, w.tm); P("qsa score", st); p_select2<<<1, 1024, 0, st>>>(w.sc, np, w.tm, nt, ar, ns, w.sel, TOPK / KPOOL); P("qsa select", st); }
            p_attn<<<nch * NKV, 256, 0, st>>>(w.q, w.qs, ar, w.sel, 1, 16, nch, w.part, w.pm); p_attn_fin<<<NH, 256, 0, st>>>(w.part, w.pm, nch, w.qg, l.q.ks, 1, w.aO.q, w.aO.s, 0); P("attention", st); }
        gemv(l.out, w.aO, w.yo, st); P("attn/ssm out", st); if (g_dumping) { std::vector<float> h(l.out.ks * E); CK(cudaMemcpy(h.data(), w.yo, h.size() * 4, cudaMemcpyDeviceToHost)); std::vector<float> o(E); for (size_t i = 0; i < h.size(); i++) o[i % E] += h[i]; g_dump[(l.rec ? "linear_attn_out" : "attn_output") + s] = o; }
        u = Upd{w.yo, l.out.ks, nullptr, nullptr, nullptr, w.inj}; hc_mix(m, w, l.hf, u, w.inj + 4, st); dump("hc_mixed" + s, w.mix, E);
        auto sb = side(1, st); fgemv(l.router, w.mix, w.rl, st); P("router gemv", st); p_route<<<1, 32, 0, st>>>(w.rl, 1, w.ids, w.wE); P("router top8", st);
        gemv(l.gu, w.aM, w.y, st, w.ids, NUSE, 0); P("experts gate+up", st); gemv(l.sg, w.aM, w.ysg, sb); if (!l.smerge) gemv(l.su, w.aM, w.ysu, sb); join(1, st); P("shexp gate,up", st);
        k_ffact<<<NUSE + 1, FF, 0, st>>>(w.y, w.ysg, l.sg.ks, l.smerge ? FF * 2 : FF, l.smerge ? w.ysg + FF : w.ysu, l.smerge ? l.sg.ks : l.su.ks, w.mix, l.gsh, w.gsh, w.aF.q, w.aF.s); P("ffn act", st);
        auto sd = side(0, st); gemv(l.dn, w.aF, w.yd, st, w.ids, NUSE, 1); P("experts down", st); gemv(l.sd, Act{w.aF.q + NUSE * FF / 32 * 4, w.aF.s + NUSE * FF / 32}, w.ysd, sd); join(0, st); P("shexp down", st);
        if (l.sd.ks != 1) throw std::runtime_error("shexp down split"); u = Upd{w.yd, NUSE, w.wE, w.ysd, w.gsh, w.inj + 4}; }
    tail(m, w, u, st); }
static void tail(Model& m, Work& w, const Upd& u, cudaStream_t st) {   // output norm, head mixer, logits
    k_update_norm<<<HC, 512, 0, st>>>(w.X, u, m.hgamma, m.eps, w.xn, nullptr, nullptr); dump("l_last-" + std::to_string(m.nl - 1), w.X + 3 * E, E);
    fgemv(m.hdown, w.xn, w.lo, st); k_lo<<<1, LR, 0, st>>>(w.lo, 1, LR, w.los, nullptr, nullptr); fgemv(m.hup, w.los, w.gate, st); k_mix<<<8, 256, 0, st>>>(w.xn, w.gate, w.mix, w.aM.q, w.aM.s); P("head mix", st); dump("result_norm", w.mix, E);
    gemv(m.out, w.aM, w.logits, st); P("lm_head", st); k_argmax<<<256, 256, 0, st>>>(w.logits, m.nvocab, w.pv, w.pi); P("argmax", st); }
// ---- batched prefill ----
struct Pre { const float* img = nullptr; int3 *rp, *h_rp; float* gpart; size_t npart; bool last_only = true, compact = false; int4* one; float* tm; int2* un; int* nun; int Tmax; bool a16; float *emb, *X, *ss, *rs, *lo, *inj, *gate, *mix, *Y, *cv, *kq, *o, *o2, *ba, *qg, *kvi, *qs, *iq, *sc, *part, *pm, *rl, *wE, *yg, *yd, *ysg, *ysu, *ysd, *gsh, *kv, *ph, *fw; uint8_t* q; int *ids, *sel, *slot, *perm; int4* items; float4 *pi, *ps; Act aH, aL, aM, aO, aF, aS;
    float *h_emb, *h_w; int *h_ids, *h_slot, *h_perm; int4* h_items; cublasHandle_t bl; size_t bytes = 0; };
enum { SCH = 256, SCF = SCH * 40960 };   // tokens per selection chunk (fewer beyond 163840 tokens of context, so that their scores fit in SCF floats)
static Pre new_pre(const Model& m, int T, int n_ctx) { Pre p; p.Tmax = T; { auto on = [](const char* k) { const char* v = getenv(k); return v && *v && atoi(v) != 0; }; p.a16 = !on("PE_ACT8") && !on("ACT8"); } auto F = [&](size_t n) { p.bytes += n * 4; return dmalloc<float>(n); }; auto A = [&](size_t K) { return Act{(uint4*)F(K / 2), F(K / 32)}; }; const size_t t = T, RW = QKV + ZD, sl = t * NUSE;
    p.emb = F(t * 2 * E); p.X = F(t * HD); p.ss = F(t * HC * 64); p.pi = (float4*)F(t * HC * 64 * 4); p.ps = (float4*)F(t * HC * 4); p.rs = F(t * HC); p.lo = F(t * (LR + HC)); p.inj = F(t * HC); p.gate = F(t * HD + 9 * HD); p.mix = F(t * E); p.Y = F((t + 3) * RW); p.cv = p.gate; p.kq = F(t * SHK); p.o = F(t * ZD); p.ba = F(std::max<size_t>(t * 64, 4 * LR)); p.o2 = F(4 * 4 * 8192);
    p.rp = dmalloc<int3>(t + KPOOL); CK(cudaMallocHost(&p.h_rp, (t + KPOOL) * sizeof(int3))); p.npart = 24u << 20; if (g_kv.ram_max > 0) { p.gpart = g_kv.buffer(p.npart * 4); p.bytes += p.npart * 4; } else p.gpart = F(p.npart); { p.one = (int4*)F(4); const int4 o = make_int4(0, 0, 1, 0); CK(cudaMemcpy(p.one, &o, 16, cudaMemcpyHostToDevice)); }
    const size_t nsc = std::min<size_t>(SCF, (size_t)SCH * (n_ctx / KPOOL)); if (n_ctx / KPOOL > SCF / STKP) throw std::runtime_error("context too long for the selection buffer"); p.un = (int2*)F(t * 2 * (TOPK / KPOOL + 8)); p.nun = (int*)F(t); p.tm = F(nsc / SPB + 2 * SCH);
    p.qg = p.Y; p.kvi = p.gate; p.q = (uint8_t*)F(t * NH * HDIM / 2); p.qs = F(t * NH); p.iq = F(std::max<size_t>(t, 32) * IH * IDIM); p.sc = F(nsc); p.part = p.o; p.pm = F(t * NH * 2); p.rl = F(t * NEXP); p.wE = F(sl); p.yd = F(sl * E); p.yg = p.yd; p.ysg = p.gate; p.ysu = p.gate + t * FF; p.ysd = F(t * E); p.gsh = F(t);
    p.kv = p.yd; p.ph = p.gate; p.fw = F((size_t)E * (HD + E)); p.ids = (int*)F(sl); p.sel = (int*)F(t * (TOPK / KPOOL)); p.slot = (int*)F(sl); p.perm = (int*)F(sl); p.items = (int4*)F((sl / 16 + 3 * NEXP) * 4); p.aH = A(t * HD); p.aL = A(t * LR); p.aM = A(t * E); p.aO = A(t * ZD); p.aF = A(sl * FF); p.aS = A(t * FF);
    CK(cudaMemset(p.ids, 0, sl * 4)); CK(cudaMemset(p.aM.q, 0, t * E * 2)); CK(cudaMemset(p.aM.s, 0, t * E / 8)); CK(cudaMemset(p.aF.q, 0, sl * FF * 2)); CK(cudaMemset(p.aF.s, 0, sl * FF / 8)); CK(cudaMallocHost(&p.h_emb, t * 2 * E * 4)); CK(cudaMallocHost(&p.h_ids, sl * 4)); CK(cudaMallocHost(&p.h_slot, sl * 4)); CK(cudaMallocHost(&p.h_perm, sl * 4)); CK(cudaMallocHost(&p.h_items, (sl / 16 + 3 * NEXP) * 16)); if (cublasCreate(&p.bl) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate"); return p; }
// core clock counter per SM, to separate cycles from the clock frequency (which moves with power and temperature)
__global__ void k_clk(long long* o) { uint32_t s; asm volatile("mov.u32 %0, %%smid;" : "=r"(s)); if (threadIdx.x == 0) o[s] = clock64(); }
static bool narrow(uint32_t type) { bool n = false; visit(type, [&](auto tr) { n = decltype(tr)::TAB > 8192; }); return n; }
// cols > 0: the items are the columns 0 .. cols - 1. If they fill less than half of the card, the work is also split along K (up to 2 blocks per SM) and the parts are added.
// g: 0 = tiles of 64 tokens, 1 = tiles of 32 (always for the types with a table over 8 KB), 2 = k_gemm2 (16 tokens per thread, tile 64; dsel.hpp)
// ksn > 0: decide the K split as for ksn items (the tile-64 item count), so that a tile-32 choice keeps the same partial sums
static int GPART = getenv("GPART") ? atoi(getenv("GPART")) : 120; static bool g_ksplit = getenv("NOKS") == nullptr;
static void gemm(const Pre& p, const QM& m, const Act& a, float* y, int nitems, const int4* items, const int* perm, cudaStream_t st, int cols = 0, int g = 0, int ksn = 0) { if (nitems <= 0) return; const int kn = ksn > 0 ? ksn : nitems; const int rt = m.N == LR + HC ? LR / GR : (m.N + GR - 1) / GR;   // hc_down: rows 256..259 are done by p_update
    int ks = 1, step = 0; float* o = y; const int chunks = m.K / 128; const size_t n = (size_t)cols * m.N; if (g_ksplit && cols && kn * rt * 2 <= GPART) { step = std::max(1, (chunks * kn * rt + GPART - 1) / GPART); ks = (chunks + step - 1) / step; step *= 4; if (ks > 1 && n * ks <= p.npart) o = p.gpart; else ks = 1; }
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; auto go = [&](auto g) { constexpr int G = decltype(g)::value; const int nb = nitems * rt * ks; if (p.a16) k_gemm<T, true, G><<<nb, 4 * G, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); else k_gemm<T, false, G><<<nb, 4 * G, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); };
        if constexpr (T::TAB > 8192) go(std::integral_constant<int, 32>()); else { if (g == 1) go(std::integral_constant<int, 32>()); else if (g == 2) { const int nb = nitems * rt * ks; if (p.a16) k_gemm2<T, true, 64, 16><<<nb, 128, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); else k_gemm2<T, false, 64, 16><<<nb, 128, 0, st>>>(m.w, m.stride, items, rt, perm, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, ks, step, n); } else go(std::integral_constant<int, 64>()); } });
    if (ks > 1) k_gsum<<<(int)std::min<size_t>(g_nsm * 8, (n + 255) / 256), 256, 0, st>>>(p.gpart, ks, n, n, y); }
// float matrices: widened to fp32 in a scratch buffer, then SGEMM
static void fgemm(const Pre& p, const FM& m, const float* x, int xst, int T, float* y, cudaStream_t st) { const float* w = (const float*)m.w; if (m.bf) { p_widen<<<g_nsm * 8, 256, 0, st>>>((const uint16_t*)m.w, p.fw, m.K * m.N); w = p.fw; }
    cublasSetStream(p.bl, st); const float one = 1.f, zero = 0.f; if (cublasSgemm(p.bl, CUBLAS_OP_T, CUBLAS_OP_N, m.N, T, m.K, &one, w, m.K, x, xst, &zero, y, m.N) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("sgemm"); }
// experts with few tokens (prompt path, gate+up): GEMV-style, the record's weights are decoded once and multiplied with the item's tokens (k_gemvx, gx.cuh).
// Same integer sums as k_gemm, other float order (relative 1.5e-7). n per type and activation mode = the measured break-even against the 32-token tiles.
// PE_GX: 1 (default) = 16-bit activations only, 2 = also with 8-bit activations (PE_ACT8; did not pass the paired-loss rule, so off by default), 0 = off
static int g_gx = [] { const char* v = getenv("PE_GX"); return v && *v ? atoi(v) : 1; }();
static int gx_n(const QM& m, bool a16) { if (g_gx <= 0 || m.F != 1 || (!a16 && g_gx < 2)) return 0; switch (m.type) {
    case 29: case 22: return 8; case 17: return a16 ? 8 : 5; case 16: case 21: return a16 ? 5 : 4; case 18: return a16 ? 5 : 3; case 12: return a16 ? 4 : 3; default: return 0; } }   // IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS / IQ3_S, IQ3_XXS, Q4_K
static void gemvx(const QM& m, const Act& a, float* y, int nitems, const int4* items, const int* perm, bool a16, cudaStream_t st) { if (nitems <= 0) return;
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; const int grid = std::min(nitems * (m.N / R) / 4 + 1, g_nsm * 8); if (a16) k_gemvx<T, 2, true><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N); else k_gemvx<T, 2, false><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N); }); }
// experts with 1..hi tokens (gate+up): k_gxs (gxs.cuh), block = 128 rows of one item, the item's tokens staged in shared memory; replaces gemvx where it applies.
// Same integer sums as k_gemm, other float order. PE_GXS: 1 (default) = 16-bit activations only, 2 = also 8-bit (PE_ACT8; run32: undecided, so off), 0 = off.
static int g_gxs = [] { const char* v = getenv("PE_GXS"); return v && *v ? atoi(v) : 1; }();
static int gxs_hi(const QM& m, bool a16) { if (g_gxs <= 0 || m.F != 1 || (!a16 && g_gxs < 2)) return 0; switch (m.type) {
    case 21: case 18: case 16: return a16 ? 12 : 8; case 17: return a16 ? 16 : 12; case 22: case 29: return 16; default: return 0; } }   // IQ3_S, IQ3_XXS, IQ2_XXS / IQ2_XS / IQ2_S, IQ1_M (run29, 2048 -> 1024)
static void gxs(const QM& m, const Act& a, float* y, int nitems, const int4* items, const int* perm, bool a16, int P, cudaStream_t st) { if (nitems <= 0) return;
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; if constexpr (!T::HAS_MIN) { const int grid = std::min(nitems * ((m.N / R + 31) / 32), g_nsm * 16);
        if (a16) { if (P == 8) k_gxs<T, 8, true><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N, nullptr, m.N); else k_gxs<T, 16, true><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N, nullptr, m.N); }
        else { if (P == 8) k_gxs<T, 8, false><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N, nullptr, m.N); else k_gxs<T, 16, false><<<grid, 128, 0, st>>>(m.w, m.stride, items, nitems, perm, a.q, a.s, g_tab[m.type], y, m.K, m.N, nullptr, m.N); } } }); }
static int make_items(int4* it, int n, int start, int cnt, int mat, int G) { for (int i = 0; i < cnt; i += G) it[n++] = make_int4(mat, start + i, std::min(G, cnt - i), 0); return n; }
// tokens tk[p0 .. p0 + T) of slot sl. Leaves the residual streams of all T tokens in p.X (before the output norm)
static void prefill(Model& m, Pre& p, Slot& sl, const std::vector<int>& tk, int p0, int T, cudaStream_t st) {
    if (T > p.Tmax || p0 + T > sl.cap) throw std::runtime_error("prefill: too many tokens"); const size_t RW = QKV + ZD; const int g1 = g_nsm * 16;
    int na = 0; static const bool nostage = getenv("PE_KV_STAGE") && !atoi(getenv("PE_KV_STAGE")); bool stg = false;   // keys and values in RAM: read through the buffer (KvPool::view)
    if (!nostage && !g_kv.bh.empty()) { std::vector<KvPool::Cp> c; for (auto& a : sl.kv) if (a.kind == 0) for (int x : a.ch) stg |= x >= RAMC; bool ch = false; for (size_t a = 2; stg && a + 1 < sl.kv.size(); a += 2) ch |= g_kv.view(sl.kv[a], sl.kv[a + 1], p0 + T, sl.n_ctx, c, true); if (ch) { CK(cudaStreamSynchronize(st)); for (size_t a = 2; a + 1 < sl.kv.size(); a += 2) g_kv.view(sl.kv[a], sl.kv[a + 1], p0 + T, sl.n_ctx, c, false); } }
    const auto h0 = std::chrono::steady_clock::now();
    if (g_cold) { const int nb = (T + 63) / 64; parfor(nb, [&](int b) { for (int c = b * 64; c < std::min(T, b * 64 + 64); c++) host_embed(m, tk, p0 + c, nullptr); }); }
    { const int nb = (T + 63) / 64; parfor(nb, [&](int b) { for (int c = b * 64; c < std::min(T, b * 64 + 64); c++) { host_embed(m, tk, p0 + c, p.h_emb + (size_t)c * 2 * E); if (p.img) memcpy(p.h_emb + (size_t)c * 2 * E, p.img + (size_t)c * E, E * 4); } }); }
    if (!sl.rp.empty()) { const int a = p0 & ~(KPOOL - 1), n = p0 + T - a; memcpy(p.h_rp, sl.rp.data() + a, n * sizeof(int3)); CK(cudaMemcpyAsync(p.rp, p.h_rp, n * sizeof(int3), cudaMemcpyHostToDevice, st)); }
    static const bool ht = getenv("HOSTT"); const auto h1 = std::chrono::steady_clock::now();
    CK(cudaMemcpyAsync(p.emb, p.h_emb, (size_t)T * 2 * E * 4, cudaMemcpyHostToDevice, st)); int4* di = p.items; int nd[2]; { int n = make_items(p.h_items, 0, 0, T, 0, 64); nd[0] = n; n = make_items(p.h_items, n, 0, T, 0, 32); nd[1] = n - nd[0]; CK(cudaMemcpyAsync(di, p.h_items, n * 16, cudaMemcpyHostToDevice, st)); }
    int4* ei = di + nd[0] + nd[1]; int4* hei = p.h_items + nd[0] + nd[1]; auto dense = [&](const QM& q, const Act& a, float* y) { const int k = narrow(q.type); if (p.compact) gemm(p, q, a, y, 1, p.one, nullptr, st, 1); else { const int g = k ? 0 : dsel(q.type, q.K, q.N, p.a16, T); if (g == 1) gemm(p, q, a, y, nd[1], di + nd[0], nullptr, st, T, 1, nd[0]); else gemm(p, q, a, y, nd[k], di + (k ? nd[0] : 0), nullptr, st, T, g); } };
    if (ht) { const auto h2 = std::chrono::steady_clock::now(); cudaStreamSynchronize(st); const auto h3 = std::chrono::steady_clock::now(); auto d = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); }; fprintf(stderr, "host: embed %.1f ms, submit %.1f, copy %.1f\n", d(h0, h1), d(h1, h2), d(h2, h3)); }
    p.compact = false; P("start", st); p_embed<<<g1, 128, 0, st>>>(p.emb, 2 * E, T, p.X); P("embed", st); PUpd u{}; int ko = 0;
    auto upd = [&](const float* gamma, const float4* wi) { if (ko == 0) p_update<0><<<g1, 128, 0, st>>>(p.X, u, gamma, T, p.aH.q, p.aH.s, p.ss, wi, p.pi, p.a16); else if (ko == 1) p_update<1><<<g1, 128, 0, st>>>(p.X, u, gamma, T, p.aH.q, p.aH.s, p.ss, wi, p.pi, p.a16); else p_update<8><<<g1, 128, 0, st>>>(p.X, u, gamma, T, p.aH.q, p.aH.s, p.ss, wi, p.pi, p.a16); P(ko == 0 ? "update0" : ko == 1 ? "update1" : "update8", st); };
    auto mix = [&](const HCW& h) { upd(h.gamma, h.wi); p_rs<<<g1, 128, 0, st>>>(p.ss, m.eps, T, p.aH.s, p.rs, p.pi, p.ps); P("rs", st); dense(h.down, p.aH, p.lo); P("hc_down", st); p_lo<<<g1, 128, 0, st>>>(p.lo, p.ps, T, p.aL.q, p.aL.s, p.inj, p.a16); P("lo", st);
        QM up; up.type = 8; up.K = LR; up.N = HD; up.F = 4; up.w = h.up; dense(up, p.aL, p.gate); P("hc_up", st); if (p.a16) p_mix16<<<g1, 128, 0, st>>>((const int16_t*)p.aH.q, p.aH.s, p.gate, T, p.mix, p.aM.q, p.aM.s); else p_mix<<<g1, 128, 0, st>>>(p.X, h.gamma, p.rs, p.gate, T, p.mix, p.aM.q, p.aM.s, p.a16); P("mix", st); };
    auto cp = [&](float* d, const float* s, size_t n) { CK(cudaMemcpyAsync(d, s, n * 4, cudaMemcpyDeviceToDevice, st)); };
    for (int il = 0; il < m.nl; il++) { Layer& l = m.L[il]; SLayer& s = sl.L[il];
        if (il == m.ple_il) { upd(nullptr, nullptr); ko = 0; fgemm(p, m.ple, p.emb + E, 2 * E, T, p.kv, st); for (int k = 1; k <= 9; k++) if (p0 >= k) cp(p.ph + (size_t)(9 - k) * HD, sl.phist + (size_t)((p0 - k) & 15) * HD, HD);
            p_ple<<<std::min(T * HC, g_nsm * 4), 512, 0, st>>>(p.X, p.kv, m.pnk, m.pnq, m.pnc, T, p.ph, m.eps); p_pleconv<<<g1, 128, 0, st>>>(p.X, p.ph, m.pcw, p0, T); for (int k = std::max(0, T - 16); k < T; k++) cp(sl.phist + (size_t)((p0 + k) & 15) * HD, p.ph + (size_t)(9 + k) * HD, HD); P("ple", st); }
        mix(l.ha);
        if (l.rec) { for (int k = 1; k <= 3; k++) cp(p.Y + (3 - k) * RW, s.hist + (size_t)((p0 - k) & 3) * RW, RW); dense(l.qkvz, p.aM, p.Y + 3 * RW); P("qkvz", st); fgemm(p, l.ba, p.mix, E, T, p.ba, st); P("beta_alpha", st); for (int k = std::max(0, T - 4); k < T; k++) cp(s.hist + (size_t)((p0 + k) & 3) * RW, p.Y + (size_t)(3 + k) * RW, RW);
            p_conv<<<std::min(T * 32, g_nsm * 8), 256, 0, st>>>(p.Y, l.cw, m.eps, T, p.cv, p.kq); P("gdn conv", st); static const int GW = getenv("GW") ? atoi(getenv("GW")) : 4; if (GW == 2) p_gdn8<2><<<SHV * SD / 16, 64, 0, st>>>(p.cv, p.kq, p.ba, l.dtb, l.sa, T, s.S, s.pend, p.o); else if (GW == 4) p_gdn8<4><<<SHV * SD / 32, 128, 0, st>>>(p.cv, p.kq, p.ba, l.dtb, l.sa, T, s.S, s.pend, p.o); else p_gdn<<<SHV * 4, 128, 0, st>>>(p.cv, p.kq, p.ba, l.dtb, l.sa, T, s.S, s.pend, p.o); p_pendk<<<SHV, SD, 0, st>>>(p.cv, T, s.pend); P("gdn", st);
            p_gdnout<<<std::min(T * SHV, g1), 128, 0, st>>>(p.o, p.Y, l.nw, m.eps, T, p.aO.q, p.aO.s, p.a16); P("gdn out", st);
        } else { fgemm(p, l.kvi, p.mix, E, T, p.kvi, st); P("attn_kv+idx", st);
            if (il == m.nl - 1 && p.last_only && T > 1) {   // nothing reads the other tokens' output of the last layer: store their keys and values, then go on with the last token as a batch of one
                const ARows ar{{s.c}, {p0}, 0, sl.rp.empty() ? 0 : 1, p.rp}; p_qk<<<std::min(T * (NH + NKV), g_nsm * 8), 256, 0, st>>>(p.qg, 1, p.kvi, l.an, ar, T, m.eps, m.base, p.q, p.qs); const int nq = T * IH + (p0 + T) / KPOOL - p0 / KPOOL; p_idx<<<std::min(nq, g1), 128, 0, st>>>(p.kvi, l.an, ar, T, m.eps, m.base, p.iq); p_ik<<<1, 128, 0, st>>>(p.kvi, ar, T); P("qk+idx prep", st);
                const size_t r = T - 1; cp(p.X, p.X + r * HD, HD); cp(p.mix, p.mix + r * E, E); cp((float*)p.aM.q, (float*)p.aM.q + r * E / 2, E / 2); cp(p.aM.s, p.aM.s + r * E / 32, E / 32); cp(p.inj, p.inj + r * HC, HC); cp(p.kvi, p.kvi + r * 1664, 1664); p0 += T - 1; T = 1; p.compact = true; }
            dense(l.q, p.aM, p.qg); P("attn_q", st);
            const ARows ar{{s.c}, {p0}, 0, sl.rp.empty() ? 0 : 1, p.rp}; p_qk<<<std::min(T * (NH + NKV), g_nsm * 8), 256, 0, st>>>(p.qg, 1, p.kvi, l.an, ar, T, m.eps, m.base, p.q, p.qs); const int nq = T * IH + (p0 + T) / KPOOL - p0 / KPOOL; p_idx<<<std::min(nq, g1), 128, 0, st>>>(p.kvi, l.an, ar, T, m.eps, m.base, p.iq); p_ik<<<1, 128, 0, st>>>(p.kvi, ar, T); P("qk+idx prep", st);
            const int sch = std::min<int>(SCH, SCF / ((p0 + T) / KPOOL + 1) & ~(STKP - 1)); for (int c = 0; c < T; c += sch) { const int n = std::min(sch, T - c), np = (p0 + c + n) / KPOOL; if (np <= TOPK / KPOOL) continue; const int nt = (np + SPB - 1) / SPB; const ARows ac{{s.c}, {p0 + c}, 0}; int* sel = p.sel + (size_t)c * (TOPK / KPOOL);
                p_score16<STKP, 4><<<(n + STKP - 1) / STKP * nt, STKP * 16, 0, st>>>(p.iq + (size_t)c * IH * IDIM, s.c.pk, s.c.nl, np, n, p.sc, np, p.tm); P("qsa score", st); p_select2<<<n, 1024, 0, st>>>(p.sc, np, p.tm, nt, ac, TOPK / KPOOL, sel, TOPK / KPOOL); P("qsa select", st);
                if (const char* qe = getenv("QCHK"); qe && p0 >= atoi(qe)) { const int Q = TOPK / KPOOL; static long bad = 0, all = 0; std::vector<int> a((size_t)n * Q); std::vector<float> v(np), v2(np); CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(a.data(), sel, a.size() * 4, cudaMemcpyDeviceToHost));   // three tokens per chunk against a sort on the CPU, and their scores against the plain kernel
                    static double sd = 0; std::vector<std::vector<float>> old; const int rows[3] = {0, n / 2, n - 1}; for (int r : rows) { CK(cudaMemcpy(v.data(), p.sc + (size_t)r * np, np * 4, cudaMemcpyDeviceToHost)); old.push_back(v); const int have = (p0 + c + r + 1) / KPOOL; if (have <= Q) continue; std::vector<int> id(have); std::iota(id.begin(), id.end(), 0); std::partial_sort(id.begin(), id.begin() + Q, id.end(), [&](int x, int y) { return v[x] > v[y] || (v[x] == v[y] && x < y); }); std::sort(id.begin(), id.begin() + Q); for (int k = 0; k < Q; k++) bad += id[k] != a[(size_t)r * Q + k]; all += Q; }
                    p_score<<<(n + 7) / 8 * nt, 128, 0, st>>>(p.iq + (size_t)c * IH * IDIM, ac, np, n, p.sc, np); CK(cudaStreamSynchronize(st)); for (int k = 0; k < 3; k++) { CK(cudaMemcpy(v2.data(), p.sc + (size_t)rows[k] * np, np * 4, cudaMemcpyDeviceToHost)); for (int x = 0; x < np; x++) sd = std::max(sd, (double)fabsf(v2[x] - old[k][x])); }
                    if (c + sch >= T) printf("  layer %d at %d: %ld of %ld selected entries differ from the sort, scores differ by at most %.1e\n", il, p0, bad, all, sd); } }
            if (getenv("QSTAT") && p0 + T > 4096) { const int Q = TOPK / KPOOL; std::vector<int> h((size_t)T * Q); CK(cudaMemcpyAsync(h.data(), p.sel, h.size() * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); printf("  layer %2d at %6d: union/512", il, p0); for (int g : {2, 4, 8, 16, 32}) { double u = 0; int k = 0; for (int c = 0; c + g <= T; c += g * 8, k++) { std::vector<int> z(h.begin() + (size_t)c * Q, h.begin() + (size_t)(c + g) * Q); std::sort(z.begin(), z.end()); u += std::unique(z.begin(), z.end()) - z.begin(); } printf("  %d: %.2f", g, u / k / Q); } printf("\n"); }
            ARows av = ar; if (stg) { KvArr &ka = sl.kv[2 + 2 * na], &va = sl.kv[3 + 2 * na]; std::vector<KvPool::Cp> cpy; g_kv.view(ka, va, p0 + T, sl.n_ctx, cpy, true); if (!cpy.empty() && (T + AGR - 1) / AGR * 3 >= (int)cpy.size()) {   // few groups (the last layer reads for one token only, short follow-up messages): reading over the bus, 0.6 ms a group, is cheaper than copying, 0.2 ms a chunk
                for (auto& c : cpy) CK(cudaMemcpyAsync((void*)g_kv.at(BUFC + c.buf), (void*)g_kv.at(c.x), g_kv.gran, cudaMemcpyDefault, st)); av.c[0].k = (int8_t*)ka.alt; av.c[0].v = (int8_t*)va.alt; P("keys, values from RAM", st); } } na++;
            static const int AG = getenv("AG") ? atoi(getenv("AG")) : 4;
            if (AG == 1) p_attn<<<T * NKV, 256, 0, st>>>(p.q, p.qs, av, p.sel, T, 1 << 20, 1, p.part, p.pm);
            else { const int ng = (T + AGR - 1) / AGR, mx = AGR * (TOPK / KPOOL + 4); p_union<<<ng, 1024, 0, st>>>(ar, p.sel, T, p.un, p.nun, mx); P("attn union", st); p_attng<<<ng * NKV, 256, 0, st>>>(p.q, p.qs, av.c[0], p.un, p.nun, mx, T, p.part, p.pm);
                if (getenv("ACHK")) { const size_t n = (size_t)T * NH; auto get = [&](std::vector<float>& a, std::vector<float>& z) { a.resize(n * HDIM); z.resize(n * 2); CK(cudaMemcpyAsync(a.data(), p.part, a.size() * 4, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync(z.data(), p.pm, z.size() * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); };   // against the one-token kernel
                    std::vector<float> a, z, b, y; get(b, y); p_attn<<<T * NKV, 256, 0, st>>>(p.q, p.qs, ar, p.sel, T, 1 << 20, 1, p.part, p.pm); get(a, z); double e = 0, r = 0, w = 0; for (size_t i = 0; i < n; i++) { double e1 = 0, r1 = 0; for (int k = 0; k < HDIM; k++) { const double u = a[i * HDIM + k] / z[2 * i + 1], v = b[i * HDIM + k] / y[2 * i + 1]; e1 += (u - v) * (u - v); r1 += u * u; } e += e1; r += r1; w = std::max(w, sqrt(e1 / (r1 + 1e-30))); } printf("  layer %d at %d: attention output vs one-token kernel: rel.err %.1e, worst head %.1e\n", il, p0, sqrt(e / r), w); } }
            P("attention", st); p_attn_fin<<<std::min(T * NH, g_nsm * 8), 256, 0, st>>>(p.part, p.pm, 1, p.qg, 1, T, p.aO.q, p.aO.s, p.a16); P("attn fin", st); }
        dense(l.out, p.aO, p.ysd); P("attn/ssm out", st); u = PUpd{p.ysd, nullptr, nullptr, nullptr, nullptr, p.inj}; ko = 1; mix(l.hf);
        // experts: group the (token, expert) pairs by expert on the host
        fgemm(p, l.router, p.mix, E, T, p.rl, st); P("router gemm", st); p_route<<<std::min(T, g1), 128, 0, st>>>(p.rl, T, p.ids, p.wE);
        if (getenv("RCHK")) { const size_t k = (size_t)T * NUSE; std::vector<int> a(k), b(k); std::vector<float> x(k), y(k); auto get = [&](std::vector<int>& i, std::vector<float>& f) { CK(cudaStreamSynchronize(st)); CK(cudaMemcpy(i.data(), p.ids, k * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(f.data(), p.wE, k * 4, cudaMemcpyDeviceToHost)); }; get(a, x); k_route<<<T, 1024, 0, st>>>(p.rl, p.ids, p.wE); get(b, y);
            size_t bad = 0; double e = 0; for (size_t i = 0; i < k; i++) { bad += a[i] != b[i]; e = std::max(e, (double)fabsf(x[i] - y[i])); } static size_t tb = 0, tn = 0; static double te = 0; tb += bad; tn += k; te = std::max(te, e); fprintf(stderr, "route check: %zu of %zu ids differ, max weight difference %.1e\n", tb, tn, te); } P("router top8", st); CK(cudaMemcpyAsync(p.h_ids, p.ids, (size_t)T * NUSE * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); P("ids to host", st);
        static const int g32n = getenv("G32N") ? atoi(getenv("G32N")) : 768; const bool g32 = T < g32n; const int ns = T * NUSE, G = g32 || narrow(l.gu.type) ? 32 : 64, G2 = g32 || narrow(l.dn.type) ? 32 : 64; int cnt[NEXP + 1] = {}, at[NEXP]; for (int i = 0; i < ns; i++) cnt[p.h_ids[i] + 1]++; for (int e = 0; e < NEXP; e++) { cnt[e + 1] += cnt[e]; at[e] = cnt[e]; }
        for (int i = 0; i < ns; i++) { const int k = at[p.h_ids[i]]++; p.h_slot[i] = k; p.h_perm[k] = i / NUSE; } const int hs = gxs_hi(l.gu, p.a16), gn = hs ? 0 : gx_n(l.gu, p.a16); int n1 = 0, n2, nv = 0, n16 = 0, n8 = 0; if (hs) { for (int e = 0; e < NEXP; e++) if (cnt[e + 1] - cnt[e] > hs) n1 = make_items(hei, n1, cnt[e], cnt[e + 1] - cnt[e], e, G);   // tiles, then gxs items of 9..hs and 1..8 tokens
            for (int e = 0; e < NEXP; e++) if (const int c = cnt[e + 1] - cnt[e]; c > 8 && c <= hs) { n1 = make_items(hei, n1, cnt[e], c, e, 16); n16++; } for (int e = 0; e < NEXP; e++) if (const int c = cnt[e + 1] - cnt[e]; c > 0 && c <= std::min(8, hs)) { n1 = make_items(hei, n1, cnt[e], c, e, 8); n8++; } } else if (gn) { for (int e = 0; e < NEXP; e++) if (cnt[e + 1] - cnt[e] > gn) n1 = make_items(hei, n1, cnt[e], cnt[e + 1] - cnt[e], e, G); const int nt = n1;   // tiles first, then one GEMV item per expert with 1..gn tokens
            for (int e = 0; e < NEXP; e++) if (const int c = cnt[e + 1] - cnt[e]; c > 0 && c <= gn) n1 = make_items(hei, n1, cnt[e], c, e, 8); nv = n1 - nt; } else for (int e = 0; e < NEXP; e++) n1 = make_items(hei, n1, cnt[e], cnt[e + 1] - cnt[e], e, G); n2 = n1; if (G2 != G || gn || hs) for (int e = 0; e < NEXP; e++) n2 = make_items(hei, n2, cnt[e], cnt[e + 1] - cnt[e], e, G2);
        CK(cudaMemcpyAsync(p.slot, p.h_slot, ns * 4, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(p.perm, p.h_perm, ns * 4, cudaMemcpyHostToDevice, st)); CK(cudaMemcpyAsync(ei, hei, n2 * 16, cudaMemcpyHostToDevice, st)); P("group", st);
        gemm(p, l.gu, p.aM, p.yg, n1 - nv - n16 - n8, ei, p.perm, st, 0, g32); gemvx(l.gu, p.aM, p.yg, nv, ei + n1 - nv, p.perm, p.a16, st); gxs(l.gu, p.aM, p.yg, n16, ei + n1 - n16 - n8, p.perm, p.a16, 16, st); gxs(l.gu, p.aM, p.yg, n8, ei + n1 - n8, p.perm, p.a16, 8, st); P("experts gate+up", st); p_ffact<<<g1, 128, 0, st>>>(p.yg, ns, p.aF.q, p.aF.s, p.a16); P("ffn act", st); gemm(p, l.dn, p.aF, p.yd, G2 != G || gn || hs ? n2 - n1 : n1, G2 != G || gn || hs ? ei + n1 : ei, nullptr, st, 0, g32); P("experts down", st);
        dense(l.sg, p.aM, p.ysg); if (l.smerge) p_ffact<<<g1, 128, 0, st>>>(p.ysg, T, p.aS.q, p.aS.s, p.a16); else { dense(l.su, p.aM, p.ysu); p_ffact2<<<g1, 128, 0, st>>>(p.ysg, p.ysu, T, p.aS.q, p.aS.s, p.a16); } dense(l.sd, p.aS, p.ysd); p_dot<<<g1, 128, 0, st>>>(p.mix, l.gsh, T, p.gsh); P("shared expert", st);
        u = PUpd{p.yd, p.slot, p.wE, p.ysd, p.gsh, p.inj}; ko = 8; }
    upd(nullptr, nullptr); CK(cudaGetLastError()); }
// logits of batch row c -> w.logits, w.pv/w.pi
static void head(Model& m, Pre& p, Work& w, int c, cudaStream_t st) { if (p.compact) c = 0; CK(cudaMemcpyAsync(w.X, p.X + (size_t)c * HD, HD * 4, cudaMemcpyDeviceToDevice, st)); tail(m, w, Upd{}, st); }
// ---- one decode step for nc = 2 or 4 sequences (slots sl[c] at positions pos[c]). Row c of the batch buffers = sequence c; p.emb[c] = host_embed rows.
template <int NC> static void gemvn(const Pre& p, const QM& m, const Act& a, float* y, cudaStream_t st, const Cols* direct = nullptr, bool raw = false) { Cols o; const bool parts = m.ks > 1 && !raw;   // raw: y[row][part][N], not summed
    for (int c = 0; c < 4; c++) o.p[c] = direct ? direct->p[c] : (parts ? p.o2 : y) + (size_t)std::min(c, NC - 1) * m.ks * m.N; if (direct && parts) throw std::runtime_error("gemvn parts");
    visit(m.type, [&](auto tr) { typedef decltype(tr) T; static int occ = 0; if (!occ) CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_gemvn<T, NC>, 128, 0)); const int need = (m.N / (R * m.F) * m.ks + 3) / 4; k_gemvn<T, NC><<<std::min(need, occ * g_nsm), 128, 0, st>>>(m.w, a.q, a.s, g_tab[m.type], o, m.K, m.N, m.F, m.ks); });
    if (parts) k_parts<<<std::min(g_nsm * 4, (m.N * NC + 127) / 128), 128, 0, st>>>(p.o2, m.ks, m.N, NC, y); }
// hc_mix for NC sequences: the same kernels, so the values are those of a step for one sequence
template <int NC> static void hc_mix_n(Model& m, Pre& p, const HCW& h, const Upd& u, cudaStream_t st) {
    auto go = [&](auto k) { k_update<decltype(k)::value><<<NC * (HD / 128), 128, 0, st>>>(p.X, u, h.gamma, p.aH.q, p.aH.s, p.ss); };
    switch (u.o ? u.ko : 0) { case 0: go(std::integral_constant<int, 0>()); break; case 1: go(std::integral_constant<int, 1>()); break; case 8: go(std::integral_constant<int, 8>()); break; default: throw std::runtime_error("update parts"); }
    P("update", st); if (h.down.ks != 8) throw std::runtime_error("hc_down split"); gemvn<NC>(p, h.down, p.aH, p.lo, st, nullptr, true); P("hc_down", st);
    k_hcup<<<NC * (E / 32), 256, 0, st>>>(h.up, p.lo, p.ss, p.X, h.gamma, m.eps, p.inj, p.mix, p.aM.q, p.aM.s); P("hc_up+mix", st); }
// the update alone, in the order of decode()
template <int NC> static void update_n(Model& m, Pre& p, const Upd& u, cudaStream_t st) { if (u.o) for (int c = 0; c < NC; c++) k_update_norm<<<HC, 512, 0, st>>>(p.X + c * HD, Upd{u.o + (size_t)c * u.ko * E, u.ko, u.wo ? u.wo + c * u.ko : nullptr, u.o2 ? u.o2 + c * E : nullptr, u.g2 ? u.g2 + c : nullptr, u.inj + c * HC}, nullptr, m.eps, nullptr, nullptr, nullptr); }
template <int NC> static void decode_n(Model& m, Pre& p, Work& w, Slot* const* sl, const int* pos, cudaStream_t st) {
    const int gE = std::min(g_nsm * 16, NC * E / 128); Upd u{}; const size_t RW = QKV + ZD; P("start", st); p_embed<<<gE, 128, 0, st>>>(p.emb, 2 * E, NC, p.X); P("embed", st);
    auto mix = [&](const HCW& h) { hc_mix_n<NC>(m, p, h, u, st); };
    for (int il = 0; il < m.nl; il++) { Layer& l = m.L[il];
        if (il == m.ple_il) { update_n<NC>(m, p, u, st); u = Upd{}; fgemv(m.ple, p.emb + E, p.kv, st, NC, 2 * E); for (int c = 0; c < NC; c++) k_ple<<<HC, 512, 0, st>>>(p.X + c * HD, p.kv + c * (HD + E), m.pnk, m.pnq, m.pnc, m.pcw, sl[c]->phist, pos[c], m.eps); P("ple", st); }
        mix(l.ha);
        if (l.rec) { GSlots G{}; Cols y; for (int c = 0; c < NC; c++) { SLayer& s = sl[c]->L[il]; for (int i = 0; i < 4; i++) G.s[c].h[i] = s.hist + (size_t)((pos[c] - i) & 3) * RW; G.s[c].S = G.s[c].So = s.S; G.s[c].pend = G.s[c].pendo = s.pend; y.p[c] = s.hist + (size_t)(pos[c] & 3) * RW; }
            gemvn<NC>(p, l.qkvz, p.aM, nullptr, st, &y); P("qkvz", st); fgemv(l.ba, p.mix, p.ba, st, NC, E); P("beta_alpha", st); k_gdn<<<SHV * NC, 512, 0, st>>>(G, l.cw, p.ba, l.dtb, l.sa, l.nw, m.eps, p.aO.q, p.aO.s); P("gdn", st);
        } else { gemvn<NC>(p, l.q, p.aM, p.qg, st); P("attn_q", st); fgemv(l.kvi, p.mix, p.kvi, st, NC, E); P("attn_kv+idx", st);
            ARows ar{}; ar.multi = 1; bool anyrp = false; for (int c = 0; c < NC; c++) anyrp |= !sl[c]->rp.empty(); int np = 0, tl = 0; for (int c = 0; c < NC; c++) { ar.c[c] = sl[c]->L[il].c; ar.pos[c] = pos[c]; if (anyrp) dec_rope(ar, c, *sl[c], pos[c]); const int n = (pos[c] + 1) / KPOOL; np = std::max(np, n); tl = std::max(tl, std::min(n, TOPK / KPOOL) + ((pos[c] + 1) % KPOOL > 0)); } const int nch = (tl + 15) / 16;
            p_qk<<<(NH + NKV) * NC, 256, 0, st>>>(p.qg, 1, p.kvi, l.an, ar, NC, m.eps, m.base, p.q, p.qs); p_idx<<<(IH + 1) * NC, 128, 0, st>>>(p.kvi, l.an, ar, NC, m.eps, m.base, p.iq); p_ik<<<1, 128, 0, st>>>(p.kvi, ar, NC); P("qk+idx prep", st);
            if (np > TOPK / KPOOL) { const int nt = (np + SPB - 1) / SPB; p_score1<<<NC * nt, 256, 0, st>>>(p.iq, ar, np, p.sc, np, p.tm); P("qsa score", st); p_select2<<<NC, 1024, 0, st>>>(p.sc, np, p.tm, nt, ar, TOPK / KPOOL, p.sel, TOPK / KPOOL); P("qsa select", st); }
            p_attn<<<NC * nch * NKV, 256, 0, st>>>(p.q, p.qs, ar, p.sel, NC, 16, nch, w.part, w.pm); p_attn_fin<<<NC * NH, 256, 0, st>>>(w.part, w.pm, nch, p.qg, 1, NC, p.aO.q, p.aO.s, 0); P("attention", st); }
        gemvn<NC>(p, l.out, p.aO, p.ysd, st); P("attn/ssm out", st); u = Upd{p.ysd, 1, nullptr, nullptr, nullptr, p.inj}; mix(l.hf);
        fgemv(l.router, p.mix, p.rl, st, NC, E); p_route<<<1, 32 * NC, 0, st>>>(p.rl, NC, p.ids, p.wE); P("router", st); const int nm = NC * NUSE;
        // the GEMV needs a power of two: 3 sequences (24 experts) run as 16 + 8 (rows 16.. of activations / ids / output), not as 32 with 8 unused
        auto egemv = [&](const QM& m, const Act& a, float* y, int pm) { if (NC != 3) { gemv(m, a, y, st, p.ids, nm, pm); return; } const size_t r = 16 >> (pm - 1), nsb = m.K / 32;
            gemv(m, a, y, st, p.ids, 16, pm); gemv(m, Act{a.q + r * nsb * 4, a.s + r * nsb}, y + (size_t)16 * m.ks * m.N, st, p.ids + 16, 8, pm); };
        egemv(l.gu, p.aM, p.yg, 4); P("experts gate+up", st); p_ffact<<<nm * 4, 128, 0, st>>>(p.yg, nm, p.aF.q, p.aF.s, 0); P("ffn act", st); egemv(l.dn, p.aF, p.yd, 1); P("experts down", st);
        gemvn<NC>(p, l.sg, p.aM, p.ysg, st); if (l.smerge) p_ffact<<<NC * 4, 128, 0, st>>>(p.ysg, NC, p.aS.q, p.aS.s, 0); else { gemvn<NC>(p, l.su, p.aM, p.ysu, st); p_ffact2<<<NC * 4, 128, 0, st>>>(p.ysg, p.ysu, NC, p.aS.q, p.aS.s, 0); } gemvn<NC>(p, l.sd, p.aS, p.ysd, st); k_dot<<<NC, FF, 0, st>>>(p.mix, l.gsh, p.gsh); P("shared expert", st);
        u = Upd{p.yd, NUSE, p.wE, p.ysd, p.gsh, p.inj}; }
    update_n<NC>(m, p, u, st); for (int c = 0; c < NC; c++) k_update_norm<<<HC, 512, 0, st>>>(p.X + c * HD, Upd{}, m.hgamma, m.eps, p.X + c * HD, nullptr, nullptr);
    fgemv(m.hdown, p.X, p.lo, st, NC, HD); for (int c = 0; c < NC; c++) k_lo<<<1, LR, 0, st>>>(p.lo + c * LR, 1, LR, p.ba + c * LR, nullptr, nullptr); fgemv(m.hup, p.ba, p.gate, st, NC, LR); for (int c = 0; c < NC; c++) k_mix<<<8, 256, 0, st>>>(p.X + c * HD, p.gate + c * HD, p.mix + c * E, p.aM.q + c * (E / 32) * 4, p.aM.s + c * (E / 32)); P("head mix", st);
    gemvn<NC>(p, m.out, p.aM, w.logits, st); P("lm_head", st); for (int c = 0; c < NC; c++) k_argmax<<<256, 256, 0, st>>>(w.logits + (size_t)c * m.nvocab, m.nvocab, w.pv + c * 256, w.pi + c * 256); P("argmax", st); CK(cudaGetLastError()); }
// State of up to 3 drafts. A draft follows a parent (depth 1) or the draft before it in a chain (depth 2, 3); drafts are sorted by depth. S, pend: state after draft k; X: output streams before the last norm; old: history rows displaced by drafts of depth 1.
// Deeper drafts would overwrite history and raw pool keys that are still needed if a guess is wrong: their rows wait in hist[k], ik[k] until the draft is accepted
struct Alt { std::vector<float*> S[3], pend[3], hist[3], ik[3]; float *old, *X; int depth[3] = {}, pos[3] = {}; bool side[3] = {}; };
static Alt new_alt(const Model& m, int nk) { Alt a; for (int k = 0; k < nk; k++) for (auto& l : m.L) { a.S[k].push_back(l.rec ? dmalloc<float>(SHV * SD * SD) : nullptr); a.pend[k].push_back(l.rec ? dmalloc<float>(SHV * 2 * SD) : nullptr); a.hist[k].push_back(l.rec && k ? dmalloc<float>(QKV + ZD) : nullptr); a.ik[k].push_back(!l.rec && k ? dmalloc<float>(KPOOL * IDIM) : nullptr); } a.old = dmalloc<float>(2 * (QKV + ZD)); a.X = dmalloc<float>(4 * HD); return a; }
template <int NC> static void decode_d(Model& m, Pre& p, Work& w, Slot* const* sl, const int* pos, int nP, const int* par, Alt& A, cudaStream_t st) {   // par[c]: row before draft c (a parent or an earlier draft)
    int dep[4] = {}, root[4], lv[5] = {0, nP}, nl = 1; for (int c = 0; c < NC; c++) { root[c] = c < nP ? c : root[par[c]]; if (c >= nP) { dep[c] = dep[par[c]] + 1; if (dep[c] > nl || dep[c] < nl - 1) throw std::runtime_error("drafts out of order"); if (dep[c] == nl) nl++; lv[nl] = c + 1; A.depth[c - nP] = dep[c]; A.pos[c - nP] = pos[c]; A.side[c - nP] = dep[c] > 1 && pos[c] / KPOOL != pos[root[c]] / KPOOL; } }   // rows lv[d] .. lv[d + 1] - 1: depth d
    const int gE = std::min(g_nsm * 16, NC * E / 128); Upd u{}; const size_t RW = QKV + ZD; P("start", st); p_embed<<<gE, 128, 0, st>>>(p.emb, 2 * E, NC, p.X); P("embed", st);
    auto mix = [&](const HCW& h) { hc_mix_n<NC>(m, p, h, u, st); };
    for (int il = 0; il < m.nl; il++) { Layer& l = m.L[il];
        if (il == m.ple_il) { update_n<NC>(m, p, u, st); u = Upd{}; fgemv(m.ple, p.emb + E, p.kv, st, NC, 2 * E); for (int c = 0; c < NC; c++) k_ple<<<HC, 512, 0, st>>>(p.X + c * HD, p.kv + c * (HD + E), m.pnk, m.pnq, m.pnc, m.pcw, sl[c]->phist, pos[c], m.eps); P("ple", st); }
        mix(l.ha);
        if (l.rec) { GSlot g[4]; Cols y; for (int c = 0; c < NC; c++) { SLayer& s = sl[c]->L[il]; y.p[c] = dep[c] > 1 ? A.hist[c - nP][il] : s.hist + (size_t)(pos[c] & 3) * RW;
                if (c < nP) { for (int i = 0; i < 4; i++) g[c].h[i] = s.hist + (size_t)((pos[c] - i) & 3) * RW; g[c].S = g[c].So = s.S; g[c].pend = g[c].pendo = s.pend; }
                else { const int k = c - nP; GSlot& b = g[par[c]]; g[c].h[0] = y.p[c]; for (int i = 0; i < 3; i++) g[c].h[i + 1] = b.h[i]; g[c].S = b.So; g[c].pend = b.pendo; g[c].So = A.S[k][il]; g[c].pendo = A.pend[k][il];
                    if (dep[c] == 1) { CK(cudaMemcpyAsync(A.old + k * RW, y.p[c], RW * 4, cudaMemcpyDeviceToDevice, st)); b.h[3] = A.old + k * RW; } } }   // a draft of depth 1 takes the place of the oldest row of its parent
            gemvn<NC>(p, l.qkvz, p.aM, nullptr, st, &y); P("qkvz", st); fgemv(l.ba, p.mix, p.ba, st, NC, E); P("beta_alpha", st); for (int d = 0; d < nl; d++) { const int a = lv[d], n = lv[d + 1] - a; GSlots G{}; for (int c = 0; c < n; c++) G.s[c] = g[a + c]; k_gdn<<<SHV * n, 512, 0, st>>>(G, l.cw, p.ba + a * 64, l.dtb, l.sa, l.nw, m.eps, p.aO.q + a * (ZD / 32) * 4, p.aO.s + a * (ZD / 32)); } P("gdn", st);
        } else { gemvn<NC>(p, l.q, p.aM, p.qg, st); P("attn_q", st); fgemv(l.kvi, p.mix, p.kvi, st, NC, E); P("attn_kv+idx", st);
            ARows ar{}; ar.multi = 1; bool anyrp = false; for (int c = 0; c < NC; c++) anyrp |= !sl[c]->rp.empty(); int np = 0, tl = 0; for (int c = 0; c < NC; c++) { ar.c[c] = sl[c]->L[il].c; ar.pos[c] = pos[c]; if (anyrp) dec_rope(ar, c, *sl[c], pos[c]); const int n = (pos[c] + 1) / KPOOL; np = std::max(np, n); tl = std::max(tl, std::min(n, TOPK / KPOOL) + ((pos[c] + 1) % KPOOL > 0)); } const int nch = (tl + 15) / 16;
            p_qk<<<(NH + NKV) * NC, 256, 0, st>>>(p.qg, 1, p.kvi, l.an, ar, NC, m.eps, m.base, p.q, p.qs); 
            for (int d = 0; d < nl; d++) { const int a = lv[d], n = lv[d + 1] - a; ARows ad{}; ad.multi = 1; ad.mp = ar.mp; for (int c = 0; c < n; c++) { ad.c[c] = ar.c[a + c]; ad.pos[c] = ar.pos[a + c]; ad.cur[c] = ar.cur[a + c]; ad.first[c] = ar.first[a + c]; } p_idx<<<(IH + 1) * n, 128, 0, st>>>(p.kvi + a * 1664, l.an, ad, n, m.eps, m.base, p.iq + a * IH * IDIM);
                for (int c = 0; c < n; c++) if (a + c >= nP && A.side[a + c - nP]) ad.c[c].ik = A.ik[a + c - nP][il]; p_ik<<<1, 128, 0, st>>>(p.kvi + a * 1664, ad, n); }   // a pool never consists of drafts only, so the side rows are not read here P("qk+idx prep", st);
            if (np > TOPK / KPOOL) { const int nt = (np + SPB - 1) / SPB; p_score1<<<NC * nt, 256, 0, st>>>(p.iq, ar, np, p.sc, np, p.tm); P("qsa score", st); p_select2<<<NC, 1024, 0, st>>>(p.sc, np, p.tm, nt, ar, TOPK / KPOOL, p.sel, TOPK / KPOOL); P("qsa select", st); }
            p_attn<<<NC * nch * NKV, 256, 0, st>>>(p.q, p.qs, ar, p.sel, NC, 16, nch, w.part, w.pm); p_attn_fin<<<NC * NH, 256, 0, st>>>(w.part, w.pm, nch, p.qg, 1, NC, p.aO.q, p.aO.s, 0); P("attention", st); }
        gemvn<NC>(p, l.out, p.aO, p.ysd, st); P("attn/ssm out", st); u = Upd{p.ysd, 1, nullptr, nullptr, nullptr, p.inj}; mix(l.hf);
        fgemv(l.router, p.mix, p.rl, st, NC, E); p_route<<<1, 32 * NC, 0, st>>>(p.rl, NC, p.ids, p.wE); P("router", st); const int nm = NC * NUSE;
        // the GEMV needs a power of two: 3 sequences (24 experts) run as 16 + 8 (rows 16.. of activations / ids / output), not as 32 with 8 unused
        auto egemv = [&](const QM& m, const Act& a, float* y, int pm) { if (NC != 3) { gemv(m, a, y, st, p.ids, nm, pm); return; } const size_t r = 16 >> (pm - 1), nsb = m.K / 32;
            gemv(m, a, y, st, p.ids, 16, pm); gemv(m, Act{a.q + r * nsb * 4, a.s + r * nsb}, y + (size_t)16 * m.ks * m.N, st, p.ids + 16, 8, pm); };
        egemv(l.gu, p.aM, p.yg, 4); P("experts gate+up", st); p_ffact<<<nm * 4, 128, 0, st>>>(p.yg, nm, p.aF.q, p.aF.s, 0); P("ffn act", st); egemv(l.dn, p.aF, p.yd, 1); P("experts down", st);
        gemvn<NC>(p, l.sg, p.aM, p.ysg, st); if (l.smerge) p_ffact<<<NC * 4, 128, 0, st>>>(p.ysg, NC, p.aS.q, p.aS.s, 0); else { gemvn<NC>(p, l.su, p.aM, p.ysu, st); p_ffact2<<<NC * 4, 128, 0, st>>>(p.ysg, p.ysu, NC, p.aS.q, p.aS.s, 0); } gemvn<NC>(p, l.sd, p.aS, p.ysd, st); k_dot<<<NC, FF, 0, st>>>(p.mix, l.gsh, p.gsh); P("shared expert", st);
        u = Upd{p.yd, NUSE, p.wE, p.ysd, p.gsh, p.inj}; }
    update_n<NC>(m, p, u, st); CK(cudaMemcpyAsync(A.X, p.X, NC * HD * 4, cudaMemcpyDeviceToDevice, st)); for (int c = 0; c < NC; c++) k_update_norm<<<HC, 512, 0, st>>>(p.X + c * HD, Upd{}, m.hgamma, m.eps, p.X + c * HD, nullptr, nullptr);
    fgemv(m.hdown, p.X, p.lo, st, NC, HD); for (int c = 0; c < NC; c++) k_lo<<<1, LR, 0, st>>>(p.lo + c * LR, 1, LR, p.ba + c * LR, nullptr, nullptr); fgemv(m.hup, p.ba, p.gate, st, NC, LR); for (int c = 0; c < NC; c++) k_mix<<<8, 256, 0, st>>>(p.X + c * HD, p.gate + c * HD, p.mix + c * E, p.aM.q + c * (E / 32) * 4, p.aM.s + c * (E / 32)); P("head mix", st);
    gemvn<NC>(p, m.out, p.aM, w.logits, st); P("lm_head", st); for (int c = 0; c < NC; c++) k_argmax<<<256, 256, 0, st>>>(w.logits + (size_t)c * m.nvocab, m.nvocab, w.pv + c * 256, w.pi + c * 256); P("argmax", st); CK(cudaGetLastError()); }
static std::vector<float> readf(const std::string& fn) { FILE* f = fopen(fn.c_str(), "rb"); if (!f) return {}; fseek(f, 0, SEEK_END); const long n = ftell(f) / 4; rewind(f); std::vector<float> v(n); if (fread(v.data(), 4, n, f) != (size_t)n) v.clear(); fclose(f); return v; }
static void compare(const std::string& n, const std::vector<float>& a, const std::vector<float>& b) { if (b.empty()) return; if (a.size() != b.size()) { printf("  %-20s size %zu vs %zu\n", n.c_str(), a.size(), b.size()); return; } double d = 0, x = 0, y = 0, e = 0; for (size_t i = 0; i < a.size(); i++) { d += (double)a[i] * b[i]; x += (double)a[i] * a[i]; y += (double)b[i] * b[i]; e += ((double)a[i] - b[i]) * ((double)a[i] - b[i]); } printf("  %-20s cos %.6f rel.err %.2e\n", n.c_str(), d / sqrt(x * y + 1e-300), sqrt(e / (y + 1e-300))); }
static Work new_work(const Model& m, int n_ctx) {
    Work w; auto F = [](size_t n) { return dmalloc<float>(n); }; w.emb = F(2 * E); w.X = F(HD); w.xn = F(HD); w.lo = F(8 * (LR + HC)); w.los = F(LR); w.gate = F(HD); w.mix = F(E); w.y = F(NUSE * 2 * FF); w.ba = F(64); w.qg = F(4 * NH * 2 * HDIM); w.kvi = F(1664); w.q = (uint8_t*)F(NH * HDIM / 2); w.qs = F(NH); w.iq = F(8 * IH * IDIM); w.tm = F(n_ctx / KPOOL / SPB + 2); w.sc = F(n_ctx / KPOOL); w.part = F(4 * 40 * NH * HDIM); w.pm = F(4 * 40 * NH * 2); w.rl = F(NEXP); w.wE = F(8); w.ysg = F(8 * FF); w.ysu = F(4 * FF); w.ysd = F(E); w.gsh = F(1); w.yd = F(NUSE * E); w.yo = F(4 * E); w.kv = F(HD + E); w.logits = F((size_t)4 * m.nvocab); w.sel = dmalloc<int>(TOPK / KPOOL); w.ids = dmalloc<int>(8); w.pi = dmalloc<int>(1024); w.pv = F(1024); { int id[32]; std::iota(id, id + 32, 0); w.ident = dmalloc<int>(32); CK(cudaMemcpy(w.ident, id, sizeof id, cudaMemcpyHostToDevice)); }
    w.ss = F(256); w.inj = F(8); w.aH = act_alloc(HD); w.aL = act_alloc(LR); w.aM = act_alloc(E); w.aO = act_alloc(4096); w.aF = act_alloc((NUSE + 1) * FF); return w; }
#ifndef QE_NO_MAIN
int main(int argc, char** argv) try {
    if (argc < 4) { fprintf(stderr, "usage: qe MODEL NGRAM REFDIR [n_generate]   env: SLOTS, CTX (per slot), BATCH, STEP=1 (prompt token by token), ACT8=1, PP=n (prompt repeated to n tokens), PROF=1\n"); return 1; }
    auto env = [](const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; }; const std::string ref = argv[3]; const int ngen = argc > 4 ? atoi(argv[4]) : 100, n_ctx = env("CTX", 16384) & ~3, nslot = env("SLOTS", 1), batch = env("BATCH", 4096), pp = env("PP", 0);
    typedef std::chrono::steady_clock clk; auto now = [] { return clk::now(); }; auto ms = [](clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    auto t0 = now(); gguf::File f(argv[1]), ng(argv[2]); init_tables(); Model m = load(f, ng); std::vector<Slot> slots; { int na = 0; for (auto& l : m.L) na += !l.rec; g_kv.init(na, n_ctx, getenv("KVRAM") ? 8 : 0, nslot); } for (int i = 0; i < nslot; i++) { slots.push_back(new_slot(m, n_ctx)); reset(slots[i]); } g_kv.slots = &slots; for (auto& s : slots) if (!kv_map(s, n_ctx)) throw std::runtime_error("KV pool");
    if (const char* v = getenv("KVRAM")) { const int c = (int)(g_kv.nv[nslot - 1] * atof(v) / 100); g_kv.use(nslot - 1, 0); const int k = g_kv.push_out(c, 1, false, nslot - 1); printf("KVRAM: %d chunks of the used slot in RAM, %d on the card\n", k, (int)g_kv.nv[nslot - 1]); }   // test: this share (percent) in RAM
    Work w = new_work(m, n_ctx); init_side(); Pre p = new_pre(m, batch, n_ctx);
    { size_t fr, tot; cudaMemGetInfo(&fr, &tot); printf("load %.1f s: weights %.2f GB, %d slots x %d tokens %.2f GB, prefill buffers %.2f GB, free %.2f GB\n", ms(t0, now()) / 1e3, g_wbytes / 1e9, nslot, n_ctx, g_sbytes / 1e9, p.bytes / 1e9, fr / 1e9); }
    std::vector<int> tk; { auto v = readf(ref + "/tokens.bin"); if (v.empty()) throw std::runtime_error("no tokens.bin"); int n; memcpy(&n, &v[0], 4); tk.resize(n); memcpy(tk.data(), &v[1], n * 4); } const size_t n0 = tk.size(); if (pp) { while ((int)tk.size() < pp) tk.push_back(tk[tk.size() % n0]); tk.resize(pp); } const int np = tk.size(); if (np + ngen + 1 > n_ctx) throw std::runtime_error("context too small");
    cudaStream_t st; CK(cudaStreamCreate(&st)); float* he; CK(cudaMallocHost(&he, 2 * E * 4 * 4)); struct Res { float v[256]; int i[256]; }* hr; CK(cudaMallocHost(&hr, 4 * sizeof(Res)));
    auto profile = [&] { CK(cudaStreamSynchronize(st)); std::map<std::string, std::pair<double, int>> tot; double all = 0; for (size_t i = 1; i < g_ev.size(); i++) { if (!strcmp(g_ev[i].first, "start")) continue; float t; cudaEventElapsedTime(&t, g_ev[i - 1].second, g_ev[i].second); auto& x = tot[g_ev[i].first]; x.first += t; x.second++; all += t; } for (auto& e : g_ev) cudaEventDestroy(e.second); g_ev.clear(); std::vector<std::pair<double, std::string>> v; for (auto& k : tot) v.push_back({k.second.first, k.first}); std::sort(v.rbegin(), v.rend()); printf("profile, %.2f ms:\n", all); for (auto& x : v) printf("  %-16s %8.3f ms %5.1f%%  %8.1f us each\n", x.second.c_str(), x.first, 100 * x.first / all, 1e3 * x.first / tot[x.second].second); };
    const float noise = getenv("NOISE") ? atof(getenv("NOISE")) : 0.f; Slot* cur = &slots.back();   // the last slot: checks that the whole allocation is usable
    auto step = [&](int pos) { host_embed(m, tk, pos, he); if (noise > 0.f) for (int i = 0; i < E; i++) he[i] *= 1.f + noise * ((i * 7919 + pos * 104729) % 2001 - 1000) * 1e-3f;   // NOISE=x: sensitivity control
        CK(cudaMemcpyAsync(w.emb, he, 2 * E * 4, cudaMemcpyHostToDevice, st)); decode(m, w, *cur, pos, st); };
    auto pick = [&] { CK(cudaMemcpyAsync(hr->v, w.pv, 1024, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync(hr->i, w.pi, 1024, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); int b = 0; for (int i = 1; i < 256; i++) if (hr->v[i] > hr->v[b]) b = i; return hr->i[b]; };
    if (const int par = env("PAR", 0)) {   // par sequences (2 or 4) with different prompts and lengths: decoded together, then each alone; the tokens must agree
        if (par > nslot || (par != 2 && par != 4)) throw std::runtime_error("PAR must be 2 or 4 and <= SLOTS"); std::vector<std::vector<int>> q(par), a(par), b(par); std::vector<float> first[4]; const int nv = m.nvocab;
        auto best = [&](int c) { const float* v = hr[0].v; (void)v; std::vector<float> pv(1024); std::vector<int> pi(1024); CK(cudaMemcpyAsync(pv.data(), w.pv, 4096, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync(pi.data(), w.pi, 4096, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); int k = c * 256; for (int i = c * 256; i < c * 256 + 256; i++) if (pv[i] > pv[k]) k = i; return pi[k]; };
        float* hb; CK(cudaMallocHost(&hb, 4 * 2 * E * 4)); double el = 0, ea = 0;
        for (int mode = 0; mode < env("SOLO", 1) + 1; mode++) { std::vector<int> nx(par); for (int c = 0; c < par; c++) { reset(slots[c]); q[c].assign(tk.begin(), tk.begin() + np - c * std::min(7, np / 8)); for (int p0 = 0; p0 < (int)q[c].size(); p0 += batch) { const int T = std::min(batch, (int)q[c].size() - p0); prefill(m, p, slots[c], q[c], p0, T, st); if (p0 + T == (int)q[c].size()) head(m, p, w, T - 1, st); } nx[c] = best(0); if (mode == 0) { printf("  slot %d filled: %zu tokens\n", c, q[c].size()); fflush(stdout); } }
            auto& out = mode ? b : a; CK(cudaStreamSynchronize(st)); t0 = now();
            if (mode == 0) for (int i = 0; i < ngen; i++) { int pos[4]; Slot* sp[4]; for (int c = 0; c < par; c++) { q[c].push_back(nx[c]); out[c].push_back(nx[c]); pos[c] = q[c].size() - 1; sp[c] = &slots[c]; host_embed(m, q[c], pos[c], hb + c * 2 * E); }
                CK(cudaMemcpyAsync(p.emb, hb, par * 2 * E * 4, cudaMemcpyHostToDevice, st)); g_prof = env("PROF", 0) && i == ngen - 1; if (par == 2) decode_n<2>(m, p, w, sp, pos, st); else decode_n<4>(m, p, w, sp, pos, st); if (i == 0) for (int c = 0; c < par; c++) { first[c].resize(nv); CK(cudaMemcpyAsync(first[c].data(), w.logits + (size_t)c * nv, nv * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); }
                CK(cudaMemcpyAsync(hr, w.pv, par * 1024, cudaMemcpyDeviceToHost, st)); CK(cudaMemcpyAsync((char*)hr + 4096, w.pi, par * 1024, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); const float* v = (const float*)hr; const int* id = (const int*)hr + 1024; for (int c = 0; c < par; c++) { int k = c * 256; for (int j = k; j < c * 256 + 256; j++) if (v[j] > v[k]) k = j; nx[c] = id[k]; } }
            else for (int c = 0; c < par; c++) for (int i = 0; i < ngen; i++) { q[c].push_back(nx[c]); out[c].push_back(nx[c]); const int pos = q[c].size() - 1; host_embed(m, q[c], pos, he); CK(cudaMemcpyAsync(w.emb, he, 2 * E * 4, cudaMemcpyHostToDevice, st)); decode(m, w, slots[c], pos, st); nx[c] = best(0); if (i == 0) { std::vector<float> lg(nv); CK(cudaMemcpyAsync(lg.data(), w.logits, nv * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); compare("slot " + std::to_string(c) + " first step", first[c], lg); } }
            (mode ? ea : el) = ms(t0, now()); if (g_prof) { profile(); g_prof = false; } }
        printf("%d sequences together: %.2f ms/step = %.1f tok/s total, %.1f per sequence; one after the other %.1f tok/s\n", par, el / ngen, 1e3 * ngen * par / el, 1e3 * ngen / el, ea > 0 ? 1e3 * ngen * par / ea : 0.0);
        if (env("SOLO", 1)) for (int c = 0; c < par; c++) { int k = 0; while (k < ngen && a[c][k] == b[c][k]) k++; printf("  slot %d: %zu prompt tokens, %d of %d tokens equal before the first difference\n", c, q[c].size() - ngen, k, ngen); } return 0; }
    const auto rn = pp ? std::vector<float>() : readf(ref + "/nll.bin"); double sl = 0, sr = 0, sd2 = 0; std::vector<float> h(m.nvocab);   // nll.bin (tools/nll): compare the next-token loss
    p.last_only = rn.empty() && !getenv("ALLTOK");
    auto loss = [&](int i) { if (i >= (int)rn.size()) return; CK(cudaMemcpyAsync(h.data(), w.logits, h.size() * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); float mx = h[0]; for (float q : h) mx = std::max(mx, q); double z = 0; for (float q : h) z += expf(q - mx); const double l = log(z) + mx - h[tk[i + 1]]; sl += l; sr += rn[i]; sd2 += (l - rn[i]) * (l - rn[i]); };
    if (env("STEP", 0)) { t0 = now(); for (int i = 0; i < np; i++) { g_dumping = i == np - 1; step(i); CK(cudaStreamSynchronize(st)); CK(cudaGetLastError()); loss(i); } g_dumping = false; printf("prompt: %d tokens, %.2f ms/token (token by token)\n", np, ms(t0, now()) / np); }
    else { double tot = 0; g_prof = env("PROF", 0); for (int p0 = 0; p0 < np; p0 += batch) { const int T = std::min(batch, np - p0); static long long* ck = dmalloc<long long>(256); k_clk<<<240, 256, 0, st>>>(ck); CK(cudaStreamSynchronize(st)); t0 = now(); prefill(m, p, *cur, tk, p0, T, st); k_clk<<<240, 256, 0, st>>>(ck + 128); CK(cudaStreamSynchronize(st)); const double e = ms(t0, now()); tot += e; long long hc[256]; CK(cudaMemcpy(hc, ck, sizeof hc, cudaMemcpyDeviceToHost)); double cy = 0; for (int i = 0; i < g_nsm; i++) cy += double(hc[128 + i] - hc[i]) / g_nsm; if (np <= 5 * batch || p0 / batch % 8 == 0 || p0 + T == np) printf("  batch at %6d: %5d tokens %8.1f ms = %7.1f tok/s  %6.0f kcycles/token at %4.0f MHz\n", p0, T, e, 1e3 * T / e, cy / T / 1e3, cy / e / 1e3); if (g_prof) profile(); fflush(stdout);
            const bool pr = g_prof; g_prof = false; if (rn.empty()) { if (p0 + T == np) head(m, p, w, T - 1, st); } else for (int c = 0; c < T; c++) { head(m, p, w, c, st); loss(p0 + c); } g_prof = pr; }
        g_prof = false; printf("prompt: %d tokens in %.1f ms = %.1f tok/s (batched)\n", np, tot, 1e3 * np / tot); }
    if (!rn.empty()) { const double n = rn.size(), d = (sl - sr) / n; printf("mean loss: ours %.5f, llama.cpp %.5f, difference %+.5f +- %.5f (standard error)\n", sl / n, sr / n, d, sqrt((sd2 / n - d * d) / n)); }
    std::vector<float> lg(m.nvocab); CK(cudaMemcpyAsync(lg.data(), w.logits, lg.size() * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); std::vector<std::pair<int, std::string>> ord; for (auto& kv : g_dump) { auto q = kv.first.find('-'); ord.push_back({q == std::string::npos ? 999 : atoi(kv.first.c_str() + q + 1), kv.first}); } std::sort(ord.begin(), ord.end()); if (env("DUMP", 0)) for (auto& o : ord) compare(o.second, g_dump[o.second], readf(ref + "/t_" + o.second + ".bin"));
    if (const char* d = getenv("SAVE")) { FILE* o = fopen(d, "wb"); fwrite(lg.data(), 4, lg.size(), o); fclose(o); }   // golden logits of this engine
    if (const char* d = getenv("GOLD")) compare("vs saved logits", lg, readf(d));
    if (!pp) { auto rl = readf(ref + "/logits.bin"); compare("vs llama.cpp", lg, rl); auto top = [&](const std::vector<float>& v) { std::vector<int> id(v.size()); std::iota(id.begin(), id.end(), 0); std::partial_sort(id.begin(), id.begin() + 5, id.end(), [&](int a, int b) { return v[a] > v[b]; }); for (int i = 0; i < 5; i++) printf(" %d(%.3f)", id[i], v[id[i]]); printf("\n"); }; printf("  top5 ours: "); top(lg); if (!rl.empty()) { printf("  top5 llama:"); top(rl); } }
    if (env("INFO", 0)) { auto I = [&](const char* n, auto* k, int bt) { cudaFuncAttributes a; CK(cudaFuncGetAttributes(&a, k)); int o; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k, bt, 0)); printf("  %-12s regs %3d shared %5zu blocks/SM %d (%d warps)\n", n, a.numRegs, a.sharedSizeBytes, o, o * bt / 32); }; I("p_gdn", p_gdn, 128); I("p_gdn8<2>", p_gdn8<2>, 64); I("p_gdn8<4>", p_gdn8<4>, 128); I("p_attn", p_attn, 256); I("p_score16", p_score16<STKP, 4>, STKP * 16); I("p_score1", p_score1, 256); I("p_select2", p_select2, 1024); I("p_attng", p_attng, 256); I("p_update8", p_update<8>, 128); I("p_mix", p_mix, 128); I("p_conv", p_conv, 256); }
    if (!ngen) return 0; int nx = pick(); t0 = now(); std::vector<int> out; for (int i = 0; i < ngen; i++) { tk.push_back(nx); out.push_back(nx); step(np + i); nx = pick(); } const double el = ms(t0, now()); printf("generate: %d tokens, %.3f ms/token = %.1f tok/s\n", ngen, el / ngen, 1000 * ngen / el); printf("tokens:"); for (int i = 0; i < std::min(ngen, 40); i++) printf(" %d", out[i]); printf("\n");
    if (env("PROF", 0)) { g_prof = true; tk.push_back(nx); step(np + ngen); profile(); }
    return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
#endif
