/* SPDX-License-Identifier: MPL-2.0 */ // ops.cu — non-GEMV kernels for the Muse Glimmer decode step (phase 1: simple, correct; fusion comes later).
#include "ops.cuh"
#include <stdexcept>
#include <map>
#include <cuda_bf16.h>

namespace eng {

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    if (w == 0) for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    if (w == 0) for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}

// x = rmsnorm(bf16 embedding row)
__global__ void k_embed_norm(const __nv_bfloat16* __restrict__ emb, const int* __restrict__ tp, int n, float eps, float* __restrict__ x) {
    __shared__ float red[32];
    const __nv_bfloat16* row = emb + (size_t)tp[2 * blockIdx.x] * n;     // slot blockIdx.x: tp = {token, pos} per slot
    x += (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = __bfloat162float(row[i]); x[i] = v; s += v * v; }
    const float r = rsqrtf(block_sum(s, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] *= r;
}

// out = rmsnorm(x) * w   (w may be null); optionally out += resid
__global__ void k_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ resid,
                          int n, float eps, float* __restrict__ out) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = x[i]; s += v * v; }
    const float r = rsqrtf(block_sum(s, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = x[i] * r;
        if (w) v *= w[i];
        if (resid) v += resid[i];
        out[i] = v;
    }
}

// per-head RMS norm (+ weight), then optional RoPE (NORM mode: adjacent pairs), in place. One block (128 thr) per head.
// K heads additionally go to the fp16 cache.
__global__ void k_qk_norm_rope(float* __restrict__ q, float* __restrict__ k, const float* __restrict__ v,
                               int qs, int ks, int vs,         // split-K partial counts
                               const float* __restrict__ wq, const float* __restrict__ wk, int nhq, int nhk,
                               float eps, const int* __restrict__ tp, float base, int rope,
                               __half* __restrict__ kc, __half* __restrict__ vc, int nslots) {
    const int pos = tp[1];
    __shared__ float red[32];
    __shared__ float buf[128];
    const int h = blockIdx.x, d = threadIdx.x;
    const bool isq = h < nhq;
    float* p = isq ? q + h * 128 : k + (h - nhq) * 128;
    float val = p[d];
    { const int ns = isq ? qs : ks; const int stride = isq ? nhq * 128 : nhk * 128;
      for (int s = 1; s < ns; s++) val += p[s * stride + d]; }
    const float r = rsqrtf(block_sum(val * val, red) / 128.f + eps);
    buf[d] = val * r * (isq ? wq[d] : wk[d]);
    __syncthreads();
    float o = buf[d];
    if (rope) {
        const int i = d >> 1;
        const float theta = pos * powf(base, -2.f * i / 128.f);
        float sn, cs; sincosf(theta, &sn, &cs);
        const float x0 = buf[2 * i], x1 = buf[2 * i + 1];
        o = (d & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    p[d] = o;
    if (!isq) {
        const int kh = h - nhq;
        const size_t base_ = (size_t)(pos % nslots) * nhk * 128;
        kc[base_ + kh * 128 + d] = __float2half(o);
        float vv = v[kh * 128 + d];
        for (int s = 1; s < vs; s++) vv += v[s * nhk * 128 + kh * 128 + d];
        vc[base_ + kh * 128 + d] = __float2half(vv);
    }
}

// single-query attention, one block per query head. Positions [p0, pos], cache slot = p % nslots.
__global__ void k_attn(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                       int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, float* __restrict__ out) {
    extern __shared__ float sc[];
    const int pos = tp[1], p0 = window > 0 ? max(0, pos - window + 1) : 0;
    __shared__ float red[32];
    __shared__ float qs[128];
    __shared__ float part[2][128];
    const int h = blockIdx.x, kh = h / (nhq / nhk);
    if (threadIdx.x < 128) qs[threadIdx.x] = q[h * 128 + threadIdx.x] * scale;
    __syncthreads();
    const int n = pos - p0 + 1;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const __half* kr = kc + ((size_t)((p0 + j) % nslots) * nhk + kh) * 128;
        float s = 0.f;
        for (int d = 0; d < 128; d += 2) { const float2 kv = __half22float2(*(const __half2*)(kr + d)); s += qs[d] * kv.x + qs[d + 1] * kv.y; }
        sc[j] = s; mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
    sum = block_sum(sum, red);
    // blockDim = 256: two halves of the positions, 128 dims each
    const int d = threadIdx.x & 127, half = threadIdx.x >> 7;
    float acc = 0.f;
    for (int j = half; j < n; j += 2) acc += sc[j] * __half2float(vc[((size_t)((p0 + j) % nslots) * nhk + kh) * 128 + d]);
    part[half][d] = acc;
    __syncthreads();
    if (threadIdx.x < 128) out[h * 128 + d] = (part[0][d] + part[1][d]) / sum;
}

__global__ void k_gate(float* __restrict__ a, const float* __restrict__ g, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] *= 1.f / (1.f + __expf(-g[i]));
}
__global__ void k_swiglu(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ o, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float x = g[i]; o[i] = x / (1.f + __expf(-x)) * u[i]; }
}
__global__ void k_logits(float* __restrict__ y, int n, float scale, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = y[i] * scale; if (cap > 0.f) v = cap * tanhf(v / cap); y[i] = v; }
}

void embed_norm(const void* emb_bf16, const int* tp, int n, float eps, float* x, cudaStream_t st, int nc) {
    k_embed_norm<<<nc, 1024, 0, st>>>((const __nv_bfloat16*)emb_bf16, tp, n, eps, x);
}
// in place: each of `rows` rows of x (length n) -> rmsnorm without weight (input embeddings given as floats, e.g. images)
__global__ void k_norm_rows(float* __restrict__ x, int n, float eps) {
    __shared__ float red[32];
    x += (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { const float v = x[i]; s += v * v; }
    const float r = rsqrtf(block_sum(s, red) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) x[i] *= r;
}
void norm_rows(float* x, int n, float eps, int rows, cudaStream_t st) { k_norm_rows<<<rows, 1024, 0, st>>>(x, n, eps); }
void rmsnorm(const float* x, const float* w, const float* resid, int n, float eps, float* out, cudaStream_t st) {
    k_rmsnorm<<<1, 1024, 0, st>>>(x, w, resid, n, eps, out);
}
void qk_norm_rope(float* q, float* k, const float* v, int qs, int ks, int vs, const float* wq, const float* wk, int nhq, int nhk, float eps,
                  const int* tp, float base, bool rope, __half* kc, __half* vc, int nslots, cudaStream_t st) {
    k_qk_norm_rope<<<nhq + nhk, 128, 0, st>>>(q, k, v, qs, ks, vs, wq, wk, nhq, nhk, eps, tp, base, rope ? 1 : 0, kc, vc, nslots);
}
void attention(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, const int* tp, int window, int nslots,
               float scale, float* out, cudaStream_t st) {
    k_attn<<<nhq, 256, nslots * 4, st>>>(q, kc, vc, nhq, nhk, tp, window, nslots, scale, out);
}
void gate_sigmoid(float* a, const float* g, int n, cudaStream_t st) { k_gate<<<(n + 255) / 256, 256, 0, st>>>(a, g, n); }
void swiglu(const float* g, const float* u, float* o, int n, cudaStream_t st) { k_swiglu<<<(n + 255) / 256, 256, 0, st>>>(g, u, o, n); }
void logits_final(float* y, int n, float scale, float cap, cudaStream_t st) { k_logits<<<(n + 255) / 256, 256, 0, st>>>(y, n, scale, cap); }

} // namespace eng

// ---------------- fused "activation" kernel: produce the fp16 GEMV inputs in one register-resident pass ----------------
#include "qmat.cuh"
#include "pg/pg.cuh"
#include <algorithm>
namespace eng {

struct ActArgs {
    int mode, n;                     // n per column; columns = gridDim.y (column c = blockIdx.y), split stride = n * nc
    const float* a; int asplit;      // main input (may be split-K partials: a[s*n + i])
    const float* b; int bsplit;      // second input (residual / gate / up)
    const float* w1; float eps1;     // final norm weight
    const float* w2; float eps2;     // post-norm weight (MODE_POSTNORM)
    float* xout;                     // residual out (MODE_POSTNORM)
    float* yout;                     // optional fp32 copy of the activation (dumps)
    const uint8_t* pf; int pf_bytes; // blocks >= 1 only prefetch this range into L2 (the next GEMV's first band)
    int nc;                          // columns (slots)
    __half *xh0, *xh14; float *xs0, *xs14, *asum;
    // optional fp16 split-K partials instead of a / b (prefill): a = axs[col] * sum_{s < ahn} ah[s][col][i]
    const __half* ah = nullptr; int ahn = 0; const float* axs = nullptr;
    const __half* bh = nullptr; int bhn = 0; const float* bxs = nullptr;
    uint4* bq = nullptr; float* bs = nullptr; int bfmt = 0;   // mode-B output (see ActIn)
};

// thread t owns float4 number q = t + k*T (k < V4), i.e. elements 4q..4q+3: every warp access is coalesced.
// A per-16 activation sum covers 4 consecutive float4 = 4 adjacent threads (T is a multiple of 4).
// MODE is a template parameter so each kernel holds only its own path (instruction-cache size: one kernel with all
// four modes unrolled was 25-60 KB of code)
template <int V4, int MODE>
__device__ __forceinline__ void act_body(const ActArgs& p, float* red) {
    const int T = blockDim.x, NQ = p.n / 4;          // the block may be padded to whole warps: float4 q >= NQ are idle (zeros)
    auto okq = [&](int k) { return (int)threadIdx.x + k * T < NQ; };
    float4 v[V4];
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
    auto ld = [&](const float* src, int split, float4* dst) {
#pragma unroll
        for (int k = 0; k < V4; k++) dst[k] = okq(k) ? __ldcg((const float4*)src + threadIdx.x + k * T) : z4;   // L2 only: inputs may come from other blocks
        for (int s = 1; s < split; s++)
#pragma unroll
            for (int k = 0; k < V4; k++) { const float4 t = okq(k) ? __ldcg((const float4*)(src + (size_t)s * p.n * p.nc) + threadIdx.x + k * T) : z4;
                dst[k].x += t.x; dst[k].y += t.y; dst[k].z += t.z; dst[k].w += t.w; }
    };
    auto wt = [&](const float* w, int k) { return okq(k) ? ((const float4*)w)[threadIdx.x + k * T] : z4; };
    auto ldh = [&](const __half* src, int nsplit, float sc, float4* dst) {   // fp16 partials, summed in fp32, scaled
#pragma unroll
        for (int k = 0; k < V4; k++) dst[k] = z4;
        for (int s = 0; s < nsplit; s++)
#pragma unroll
            for (int k = 0; k < V4; k++) if (okq(k)) {
                const uint2 u = __ldcg((const uint2*)(src + (size_t)s * p.n * p.nc) + threadIdx.x + k * T);
                const float2 f0 = __half22float2(*(const __half2*)&u.x), f1 = __half22float2(*(const __half2*)&u.y);
                dst[k].x += f0.x; dst[k].y += f0.y; dst[k].z += f1.x; dst[k].w += f1.y;
            }
#pragma unroll
        for (int k = 0; k < V4; k++) { dst[k].x *= sc; dst[k].y *= sc; dst[k].z *= sc; dst[k].w *= sc; }
    };
    if (p.ah) ldh(p.ah, p.ahn, *p.axs, v); else ld(p.a, p.asplit, v);
    auto rms = [&](float eps) { float s = 0.f;
#pragma unroll
        for (int k = 0; k < V4; k++) s += v[k].x * v[k].x + v[k].y * v[k].y + v[k].z * v[k].z + v[k].w * v[k].w;
        return rsqrtf(block_sum(s, red) / p.n + eps); };
    if (MODE == ACT_POSTNORM) {
        float4 b[V4]; ld(p.b, p.bsplit, b);
        const float r = rms(p.eps2);
#pragma unroll
        for (int k = 0; k < V4; k++) { const float4 w = wt(p.w2, k);
            v[k] = make_float4(v[k].x * r * w.x + b[k].x, v[k].y * r * w.y + b[k].y, v[k].z * r * w.z + b[k].z, v[k].w * r * w.w + b[k].w);
            if (okq(k)) ((float4*)p.xout)[threadIdx.x + k * T] = v[k]; }
    }
    if (MODE == ACT_NORM || MODE == ACT_POSTNORM) {
        const float r = rms(p.eps1);
#pragma unroll
        for (int k = 0; k < V4; k++) { const float4 w = wt(p.w1, k);
            v[k] = make_float4(v[k].x * r * w.x, v[k].y * r * w.y, v[k].z * r * w.z, v[k].w * r * w.w); }
    } else {
        float4 b[V4]; if (p.bh) ldh(p.bh, p.bhn, *p.bxs, b); else ld(p.b, p.bsplit, b);
        constexpr bool gate = MODE == ACT_GATE;
        auto f = [&](float a, float g) { return gate ? a / (1.f + __expf(-g)) : a / (1.f + __expf(-a)) * g; };
#pragma unroll
        for (int k = 0; k < V4; k++) v[k] = make_float4(f(v[k].x, b[k].x), f(v[k].y, b[k].y), f(v[k].z, b[k].z), f(v[k].w, b[k].w));
    }
    if (p.yout)
#pragma unroll
        for (int k = 0; k < V4; k++) if (okq(k)) ((float4*)p.yout)[threadIdx.x + k * T] = v[k];
    if (p.bfmt) {   // mode B: per 32 values (8 consecutive threads of a float4 slot) max -> int16, as pgb act_store / act_batch
#pragma unroll
        for (int k = 0; k < V4; k++) {
            const int q = threadIdx.x + k * T; const bool okk = q < NQ;
            float mx = fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)), fmaxf(fabsf(v[k].z), fabsf(v[k].w)));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            const float is = mx > 0.f ? 32639.f / mx : 0.f;
            const int x0 = __float2int_rn(v[k].x * is), x1 = __float2int_rn(v[k].y * is), x2 = __float2int_rn(v[k].z * is), x3 = __float2int_rn(v[k].w * is);
            uint8_t* base = (uint8_t*)(p.bq + (size_t)(q >> 3) * 4);
            if (okk) {
                if (p.bfmt == 3) {     // int8 (q8_1-like, the GEMM's 8-bit mode reads the first 32 bytes), scale m / (127 * 256)
                    const float i8 = mx > 0.f ? 127.f / mx : 0.f;
                    auto b8 = [&](float f) { return (uint32_t)(uint8_t)(int8_t)__float2int_rn(f * i8); };
                    *(uint32_t*)(base + (q & 7) * 4) = b8(v[k].x) | b8(v[k].y) << 8 | b8(v[k].z) << 16 | b8(v[k].w) << 24;
                    if ((q & 7) == 0) p.bs[q >> 3] = mx * (1.f / (127.f * 256.f));
                    continue;
                }
                if (p.bfmt == 1) {
                    auto lo = [](int x) { return (int)(int8_t)(x & 0xff); };
                    const int l0 = lo(x0), l1 = lo(x1), l2 = lo(x2), l3 = lo(x3);
                    const uint32_t H = (uint32_t)(uint8_t)((x0 - l0) >> 8) | (uint32_t)(uint8_t)((x1 - l1) >> 8) << 8 | (uint32_t)(uint8_t)((x2 - l2) >> 8) << 16 | (uint32_t)(uint8_t)((x3 - l3) >> 8) << 24;
                    const uint32_t L = (uint32_t)(uint8_t)l0 | (uint32_t)(uint8_t)l1 << 8 | (uint32_t)(uint8_t)l2 << 16 | (uint32_t)(uint8_t)l3 << 24;
                    *(uint32_t*)(base + (q & 7) * 4) = H; *(uint32_t*)(base + 32 + (q & 7) * 4) = L;
                } else {
                    *(uint2*)(base + (q & 7) * 8) = make_uint2((uint32_t)(uint16_t)(int16_t)x0 | (uint32_t)(uint16_t)(int16_t)x1 << 16,
                                                             (uint32_t)(uint16_t)(int16_t)x2 | (uint32_t)(uint16_t)(int16_t)x3 << 16);
                }
                if ((q & 7) == 0) p.bs[q >> 3] = mx * (1.f / 32639.f);
            }
        }
        if (!p.xh0) return;
    }
    float m = 0.f;
#pragma unroll
    for (int k = 0; k < V4; k++) m = fmaxf(m, fmaxf(fmaxf(fabsf(v[k].x), fabsf(v[k].y)), fmaxf(fabsf(v[k].z), fabsf(v[k].w))));
    m = block_max(m, red);
    // power-of-two scales from the exponent bits (frexpf/ldexpf expand to long code): m = f * 2^e, f in [0.5, 1)
    const int e = (int)((__float_as_uint(m) >> 23) & 0xff) - 126;
    const bool pos = m > 0.f && e > -100 && e < 100;
    const float s0 = pos ? __uint_as_float((uint32_t)(127 - e) << 23) : 1.f, s14 = pos ? __uint_as_float((uint32_t)(141 - e) << 23) : 1.f;
    if (threadIdx.x == 0) { p.xs0[0] = pos ? __uint_as_float((uint32_t)(127 + e) << 23) : 1.f; p.xs14[0] = pos ? __uint_as_float((uint32_t)(113 + e) << 23) : 1.f; }
#pragma unroll
    for (int k = 0; k < V4; k++) {
        const int q = threadIdx.x + k * T;
        const bool okk = q < NQ;                               // (NQ even: a per-8 pair is valid or idle as a whole)
        __half2 h0 = __floats2half2_rn(v[k].x * s0, v[k].y * s0), h1 = __floats2half2_rn(v[k].z * s0, v[k].w * s0);
        uint2 u; u.x = *(uint32_t*)&h0; u.y = *(uint32_t*)&h1; if (okk) ((uint2*)p.xh0)[q] = u;
        h0 = __floats2half2_rn(v[k].x * s14, v[k].y * s14); h1 = __floats2half2_rn(v[k].z * s14, v[k].w * s14);
        u.x = *(uint32_t*)&h0; u.y = *(uint32_t*)&h1; if (okk) ((uint2*)p.xh14)[q] = u;
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float sum = f0.x + f0.y + f1.x + f1.y;                 // per-8 sums: 2 adjacent threads
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if ((threadIdx.x & 1) == 0 && okk) p.asum[q >> 1] = sum;
    }
}

template <int V4, int MODE>
__global__ void __launch_bounds__(V4 <= 4 ? 1024 : 832) k_act(ActArgs p) {
    __shared__ float red[32];
    if (blockIdx.x > 0) { pg::l2_prefetch(p.pf, p.pf_bytes, (blockIdx.x - 1) * blockDim.x + threadIdx.x, (gridDim.x - 1) * blockDim.x); return; }
    ActArgs q = p; const int c = blockIdx.y; const size_t o = (size_t)c * p.n;      // column view (one inlined body)
    q.a = p.a + o; if (p.b) q.b = p.b + o; if (p.xout) q.xout = p.xout + o; if (p.yout) q.yout = p.yout + o;
    if (p.ah) { q.ah = p.ah + o; q.axs = p.axs + c; }
    if (p.bh) { q.bh = p.bh + o; q.bxs = p.bxs + c; }
    if (p.xh0) { q.xh0 = p.xh0 + o; q.xh14 = p.xh14 + o; q.xs0 = p.xs0 + c; q.xs14 = p.xs14 + c; q.asum = p.asum + o / 8; }
    if (p.bfmt) { q.bq = p.bq + o / 8; q.bs = p.bs + o / 32; }
    act_body<V4, MODE>(q, red);
}

static void act_launch(ActArgs& p, ActIn& in, cudaStream_t st);
void act_fused(int mode, int n, const float* a, int asplit, const float* b, int bsplit, const float* w1, float eps1,
               const float* w2, float eps2, float* xout, float* yout, ActIn& in, cudaStream_t st, const QMat* pfm, int pf_bytes, int nc) {
    const uint8_t* pf = pfm ? pfm->w : nullptr;
    const int pfb = pfm ? (int)std::min<size_t>(pfm->bytes, (size_t)pf_bytes) : 0;
    ActArgs p{mode, n, a, asplit, b, bsplit, w1, eps1, w2, eps2, xout, yout, pf, pfb, nc, in.xh0, in.xh14, in.xs0, in.xs14, in.asum};
    act_launch(p, in, st);
}
void act_swiglu_partials(int n, const __half* ah, int ahn, const float* axs, const __half* bh, int bhn, const float* bxs, ActIn& in,
                         cudaStream_t st, int nc) {
    ActArgs p{ACT_SWIGLU, n, nullptr, 1, nullptr, 1, nullptr, 0.f, nullptr, 0.f, nullptr, nullptr, nullptr, 0, nc, in.xh0, in.xh14, in.xs0, in.xs14, in.asum};
    p.ah = ah; p.ahn = ahn; p.axs = axs; p.bh = bh; p.bhn = bhn; p.bxs = bxs;
    act_launch(p, in, st);
}
static void act_launch(ActArgs& p, ActIn& in, cudaStream_t st) {
    p.bq = in.bq; p.bs = in.bs; p.bfmt = in.bfmt;
    const int mode = p.mode, n = p.n, nc = p.nc; const bool pf = p.pf != nullptr; const int pfb = p.pf_bytes;
    in.nc = nc;
    static const int pfblocks = getenv("PF_BLOCKS") ? atoi(getenv("PF_BLOCKS")) : 48;
    const dim3 nb(pf && pfb > 0 ? 1 + pfblocks : 1, nc);
    if (n % 16) throw std::runtime_error("act_fused: n % 16");
    // T threads, V4 float4 each: T a multiple of 128 is not required, only of 4 (and the float4 count n/4 = T*V4)
    const int nq = n / 4;
    // as many threads as possible (more loads in flight): smallest V4 with T = nq/V4 <= 1024 and T even
    static const int force = getenv("ACT_V4") ? atoi(getenv("ACT_V4")) : 0;
    // whole warps only: the block reductions (max, RMS) drop a partial last warp (9984 FFN columns gave 624 threads ->
    // the last 16 threads' values were missing from the max -> scale too small -> fp16 overflow in the 2^14 copy)
    // threads = ceil(nq / v) rounded up to whole warps (extra float4 slots idle); smallest v that fits, as before
    auto thr = [&](int v) { return ((nq + v - 1) / v + 31) / 32 * 32; };
    auto ok = [&](int v) { return thr(v) <= (v <= 4 ? 1024 : 832) && (!force || v == force); };
    auto go = [&](auto mode_tag) {
        constexpr int M = decltype(mode_tag)::value;
        if (ok(1)) k_act<1, M><<<nb, thr(1), 0, st>>>(p);
        else if (ok(2)) k_act<2, M><<<nb, thr(2), 0, st>>>(p);
        else if (ok(4)) k_act<4, M><<<nb, thr(4), 0, st>>>(p);
        else if (ok(6)) k_act<6, M><<<nb, thr(6), 0, st>>>(p);
        else if (ok(8)) k_act<8, M><<<nb, thr(8), 0, st>>>(p);
        else throw std::runtime_error("act_fused: n too large");
    };
    switch (mode) {
        case ACT_NORM: go(std::integral_constant<int, ACT_NORM>()); break;
        case ACT_POSTNORM: go(std::integral_constant<int, ACT_POSTNORM>()); break;
        case ACT_GATE: go(std::integral_constant<int, ACT_GATE>()); break;
        default: go(std::integral_constant<int, ACT_SWIGLU>()); break;
    }
}

} // namespace eng

// ---------------- fused attention step: Q/K norm + RoPE + KV-cache write + attention + (last block) gate activation ----
namespace eng {
static constexpr int FUSED_MAX_POS = 4096;   // positions per query the fused single-pass kernel can hold
struct AttnArgs {
    const float *q, *k, *v, *wq, *wk;      // raw projections (1 split), norm weights
    float eps, base; int rope;
    const int* tp; __half *kc, *vc; int nslots, window; float scale;
    int nhq, nhk;
    float* out;                             // attention output (nhq*128)
    unsigned* counter;                      // zero-initialised; the last block resets it
    ActArgs gate;                           // ACT_GATE on out (a = out, b = gate projection)
    // slots: blockIdx.y = slot; per-slot strides of the inputs/outputs, per-slot caches and counters
    int qstride, kvstride;                  // floats between slots in q/out/g and in k/v
    __half** kcs; __half** vcs;             // device arrays [slot] -> cache
};
template <int V4G>
__global__ void __launch_bounds__(256) k_attn_fused(AttnArgs a0) {
    // slot view
    AttnArgs a = a0;
    {
        const int c = blockIdx.y;
        a.q += (size_t)c * a0.qstride; a.k += (size_t)c * a0.kvstride; a.v += (size_t)c * a0.kvstride; a.out += (size_t)c * a0.qstride;
        a.tp += 2 * c; a.counter += c;
        if (a0.kcs) { a.kc = a0.kcs[c]; a.vc = a0.vcs[c]; }
        a.gate.a = a.out; a.gate.b += (size_t)c * a0.qstride;
        const size_t o = (size_t)c * a0.gate.n;
        if (a.gate.xh0) { a.gate.xh0 += o; a.gate.xh14 += o; a.gate.xs0 += c; a.gate.xs14 += c; a.gate.asum += o / 8; }
        if (a.gate.bfmt) { a.gate.bq += o / 8; a.gate.bs += o / 32; }
    }
    extern __shared__ float sc[];
    __shared__ float red[32];
    __shared__ float qs[128], kq[128], kcur[128], vcur[128];
    __shared__ unsigned ticket;
    const int h = blockIdx.x, grp = a.nhq / a.nhk, kh = h / grp, d = threadIdx.x & 127;
    const int pos = a.tp[1], p0 = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    // norm + rope of this block's query head and of the current key; current value as is (all fp16-rounded like the cache)
    auto normrope = [&](const float* src, const float* w, float* dst, float post) {
        const float val = threadIdx.x < 128 ? src[d] : 0.f;
        const float r = rsqrtf(block_sum(val * val, red) / 128.f + a.eps);
        if (threadIdx.x < 128) kq[d] = val * r * w[d];
        __syncthreads();
        if (threadIdx.x < 128) {
            float o = kq[d];
            if (a.rope) {
                const int i = d >> 1;
                float sn, cs; sincosf(pos * powf(a.base, -2.f * i / 128.f), &sn, &cs);
                const float x0 = kq[2 * i], x1 = kq[2 * i + 1];
                o = (d & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
            }
            dst[d] = o * post;
        }
        __syncthreads();
    };
    normrope(a.q + h * 128, a.wq, qs, a.scale);
    normrope(a.k + kh * 128, a.wk, kcur, 1.f);
    if (threadIdx.x < 128) {
        const __half kh16 = __float2half(kcur[d]), vh16 = __float2half(a.v[kh * 128 + d]);
        kcur[d] = __half2float(kh16); vcur[d] = __half2float(vh16);
        if (h % grp == 0) {                                   // one block per KV head writes the cache slot
            const size_t base = ((size_t)(pos % a.nslots) * a.nhk + kh) * 128;
            a.kc[base + d] = kh16; a.vc[base + d] = vh16;
        }
    }
    __syncthreads();
    const int n = pos - p0 + 1;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int p = p0 + j;
        float s = 0.f;
        if (p == pos) { for (int e = 0; e < 128; e++) s += qs[e] * kcur[e]; }
        else {
            const __half* kr = a.kc + ((size_t)(p % a.nslots) * a.nhk + kh) * 128;
            for (int e = 0; e < 128; e += 2) { const float2 kv = __half22float2(*(const __half2*)(kr + e)); s += qs[e] * kv.x + qs[e + 1] * kv.y; }
        }
        sc[j] = s; mx = fmaxf(mx, s);
    }
    mx = block_max(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
    sum = block_sum(sum, red);
    const int half = threadIdx.x >> 7;
    float acc = 0.f;
    for (int j = half; j < n; j += 2) {
        const int p = p0 + j;
        acc += sc[j] * (p == pos ? vcur[d] : __half2float(a.vc[((size_t)(p % a.nslots) * a.nhk + kh) * 128 + d]));
    }
    __shared__ float part[2][128];
    part[half][d] = acc;
    __syncthreads();
    if (threadIdx.x < 128) a.out[h * 128 + d] = (part[0][d] + part[1][d]) / sum;
    // last block: gate activation over all heads
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) ticket = atomicAdd(a.counter, 1u);
    __syncthreads();
    if (ticket != gridDim.x - 1) return;
    __threadfence();
    act_body<V4G, ACT_GATE>(a.gate, red);
    if (threadIdx.x == 0) *a.counter = 0;
}

bool attention_fused(const float* q, const float* k, const float* v, const float* wq, const float* wk, int nhq, int nhk,
                     float eps, const int* tp, float base, bool rope, __half* kc, __half* vc, int nslots, int window, float scale,
                     float* out, const float* g, ActIn& in, unsigned* counter, cudaStream_t st,
                     int nc, int kvstride, __half** kcs, __half** vcs) {
    const int n = nhq * 128;
    if (n / 4 != 2 * 256 && n / 4 != 4 * 256) return false;  // last block runs the gate act with 256 threads x 2 (4) float4
    ActArgs ga{ACT_GATE, n, out, 1, g, 1, nullptr, 0.f, nullptr, 0.f, nullptr, nullptr, nullptr, 0, 1,
               in.xh0, in.xh14, in.xs0, in.xs14, in.asum};
    ga.bq = in.bq; ga.bs = in.bs; ga.bfmt = in.bfmt;
    in.nc = 1;
    AttnArgs a{q, k, v, wq, wk, eps, base, rope ? 1 : 0, tp, kc, vc, nslots, window, scale, nhq, nhk, out, counter, ga,
               n, kvstride, kcs, vcs};
    in.nc = nc;
    // scores buffer: the fused kernel is only used for short ranges (the engine switches to attention_split from a few
    // hundred positions on); cap the dynamic shared memory instead of sizing it by the whole cache
    if (n / 4 == 2 * 256) k_attn_fused<2><<<dim3(nhq, nc), 256, std::min(nslots, FUSED_MAX_POS) * 4, st>>>(a);
    else k_attn_fused<4><<<dim3(nhq, nc), 256, std::min(nslots, FUSED_MAX_POS) * 4, st>>>(a);
    return true;
}
} // namespace eng

namespace eng {
// ---------------- split ("flash-decoding") attention for decode at long contexts ----------------
// 1) k_qk_decode: per (head, slot) RMS norm + RoPE of q and k, k/v written to the slot's cache at its position
__global__ void k_qk_decode(float* __restrict__ q, const float* __restrict__ kv, int nhq, int nhk, int qstride, int kvstride,
                            const float* __restrict__ wq, const float* __restrict__ wk, float eps, const int* __restrict__ tp,
                            float base, int rope, __half** kcs, __half** vcs, int nslots, __half** kcr, __half** vcr) {
    __shared__ float red[32], buf[128];
    const int h = blockIdx.x, c = blockIdx.y, d = threadIdx.x, pos = tp[2 * c + 1];
    const bool isq = h < nhq;
    const float* src = isq ? q + (size_t)c * qstride + h * 128 : kv + (size_t)c * kvstride + (h - nhq) * 128;
    const float val = src[d];
    const float r = rsqrtf(block_sum(val * val, red) / 128.f + eps);
    buf[d] = val * r * (isq ? wq[d] : wk[d]);
    __syncthreads();
    float o = buf[d];
    if (rope) {
        const int i = d >> 1;
        float sn, cs; sincosf(pos * powf(base, -2.f * i / 128.f), &sn, &cs);
        const float x0 = buf[2 * i], x1 = buf[2 * i + 1];
        o = (d & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    if (isq) q[(size_t)c * qstride + h * 128 + d] = o;
    else {
        const int kh = h - nhq;
        const size_t cb = ((size_t)(pos % nslots) * nhk + kh) * 128;
        const __half k16 = __float2half(o), v16 = __float2half(kv[(size_t)c * kvstride + nhk * 128 + kh * 128 + d]);
        kcs[c][cb + d] = k16; vcs[c][cb + d] = v16;
        if (kcr) { kcr[c][cb + d] = k16; vcr[c][cb + d] = v16; }
    }
}

// 2) partial attention over one position range: block = (KV head x split, slot); all G query heads of the KV head
template <int G>
__global__ void __launch_bounds__(256) k_attn_split(const float* __restrict__ q, int qstride, __half** kcs, __half** vcs,
        int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, int nsplit,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    constexpr int TPQ = 256 / G, DPT = 128 / TPQ, KCH = 32;
    __shared__ __half2 sk[KCH][64], sv[KCH][64];
    const int kh = blockIdx.x / nsplit, sp = blockIdx.x % nsplit, c = blockIdx.y;
    const int qi = threadIdx.x / TPQ, part = threadIdx.x % TPQ, hq = kh * G + qi;
    const int pos = tp[2 * c + 1], pb = window > 0 ? max(0, pos - window + 1) : 0, n = pos - pb + 1;
    const int L = ((n + nsplit - 1) / nsplit + KCH - 1) / KCH * KCH;
    const int s0 = pb + sp * L, s1 = min(pos, s0 + L - 1);
    const __half* kc = kcs[c]; const __half* vc = vcs[c];
    float qv[DPT];
#pragma unroll
    for (int i = 0; i < DPT; i++) qv[i] = q[(size_t)c * qstride + hq * 128 + part * DPT + i] * scale;
    float acc[DPT]; for (int i = 0; i < DPT; i++) acc[i] = 0.f;
    float mrun = -INFINITY, lrun = 0.f;
    for (int c0 = s0; c0 <= s1; c0 += KCH) {
        __syncthreads();
        for (int i = threadIdx.x; i < KCH * 64; i += 256) {
            const int j = i / 64, e = i % 64, p = c0 + j;
            const size_t base = ((size_t)(p % nslots) * nhk + kh) * 128;
            sk[j][e] = p <= s1 ? ((const __half2*)(kc + base))[e] : __float2half2_rn(0.f);
            sv[j][e] = p <= s1 ? ((const __half2*)(vc + base))[e] : __float2half2_rn(0.f);
        }
        __syncthreads();
        float sc[KCH];
#pragma unroll 4
        for (int j = 0; j < KCH; j++) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < DPT; i += 2) { const float2 k2 = __half22float2(sk[j][(part * DPT + i) / 2]); s += qv[i] * k2.x + qv[i + 1] * k2.y; }
#pragma unroll
            for (int o = TPQ / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o, TPQ);
            sc[j] = c0 + j <= s1 ? s : -INFINITY;
        }
        float cm = mrun;
        for (int j = 0; j < KCH; j++) cm = fmaxf(cm, sc[j]);
        const float corr = __expf(mrun - cm);
        lrun *= corr;
        for (int i = 0; i < DPT; i++) acc[i] *= corr;
        for (int j = 0; j < KCH; j++) {
            const float w = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - cm);
            lrun += w;
#pragma unroll
            for (int i = 0; i < DPT; i += 2) { const float2 v2 = __half22float2(sv[j][(part * DPT + i) / 2]); acc[i] += w * v2.x; acc[i + 1] += w * v2.y; }
        }
        mrun = cm;
    }
    // partials: [slot][head][split] (m, l) and [slot][head][split][128] acc (unnormalised)
    const size_t pi = ((size_t)c * nhq + hq) * nsplit + sp;
    if (part == 0) { pm[pi] = mrun; pl[pi] = lrun; }
#pragma unroll
    for (int i = 0; i < DPT; i++) pacc[pi * 128 + part * DPT + i] = acc[i];
}

// 3) combine: block per (query head, slot), thread per output dim; the head's max / denominator over the splits are
// computed once (cooperatively); the last block of a slot runs the gate activation for the o_proj input
template <int V4G>
__global__ void __launch_bounds__(128) k_attn_combine(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
        int nhq, int nsplit, float* __restrict__ out, ActArgs gate, unsigned* counters) {
    __shared__ float red[32];
    __shared__ float wsh[512];
    __shared__ unsigned ticket;
    const int hq = blockIdx.x, c = blockIdx.y, d = threadIdx.x;
    const size_t b = ((size_t)c * nhq + hq) * nsplit;
    float m = -INFINITY;
    for (int s = d; s < nsplit; s += blockDim.x) m = fmaxf(m, pm[b + s]);
    m = block_max(m, red);
    float l = 0.f;
    for (int s = d; s < nsplit; s += blockDim.x) { const float w = pm[b + s] == -INFINITY ? 0.f : __expf(pm[b + s] - m); wsh[s] = w; l += w * pl[b + s]; }
    l = block_sum(l, red);                         // (block_sum synchronises, so wsh is complete)
    float a = 0.f;
    for (int s = 0; s < nsplit; s++) a += wsh[s] * pacc[(b + s) * 128 + d];
    out[(size_t)c * nhq * 128 + hq * 128 + d] = a / l;
    // last block of this slot: gate activation over all heads
    __threadfence();
    __syncthreads();
    if (d == 0) ticket = atomicAdd(counters + c, 1u);
    __syncthreads();
    if (ticket != gridDim.x - 1) return;
    __threadfence();
    ActArgs g = gate; const size_t o = (size_t)c * gate.n;
    g.a = gate.a + o; g.b = gate.b + o;
    if (gate.xh0) { g.xh0 = gate.xh0 + o; g.xh14 = gate.xh14 + o; g.xs0 = gate.xs0 + c; g.xs14 = gate.xs14 + c; g.asum = gate.asum + o / 8; }
    if (gate.bfmt) { g.bq = gate.bq + o / 8; g.bs = gate.bs + o / 32; }
    act_body<V4G, ACT_GATE>(g, red);
    if (d == 0) counters[c] = 0;
}

__global__ void k_attn_split2(const float* __restrict__ q, int qstride, __half** kcs, __half** vcs,
        int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, int nsplit,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc);
__host__ __device__ int split_ranges(int pos) { return pos < 8192 ? 32 : pos < 65536 ? 128 : 256; }   // ranges of the global layers for a row at this position
bool attn_fp16() { static const bool on = getenv("PE_ATTN_FP16") && atoi(getenv("PE_ATTN_FP16")) != 0; return on; }
template <bool F16>
__global__ void k_attn_split3(const float* __restrict__ q, int qstride, __half** kcs, __half** vcs,
        int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, int nsplit,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc);
void attention_split(float* q, const float* kv, const float* wq, const float* wk, int nhq, int nhk, float eps, const int* tp, float base,
                     bool rope, __half** kcs, __half** vcs, int nslots, int window, float scale, float* out, const float* g, ActIn& in,
                     int nc, int nsplit, float* pm, float* pl, float* pacc, unsigned* counters, cudaStream_t st, __half** kcr, __half** vcr) {
    k_qk_decode<<<dim3(nhq + nhk, nc), 128, 0, st>>>(q, kv, nhq, nhk, nhq * 128, 2 * nhk * 128, wq, wk, eps, tp, base, rope ? 1 : 0, kcs, vcs, nslots, kcr, vcr); if (kcr) { kcs = kcr; vcs = vcr; }
    if (nhq / nhk != 16) throw std::runtime_error("attention_split: expects 16 query heads per KV head");
    static const bool v1 = getenv("SPLIT_V1") != nullptr;
    if (v1) k_attn_split<16><<<dim3(nhk * nsplit, nc), 256, 0, st>>>(q, nhq * 128, kcs, vcs, nhq, nhk, tp, window, nslots, scale, nsplit, pm, pl, pacc);
    else if (getenv("SPLIT_V2")) k_attn_split2<<<dim3(nhk * nsplit, nc), 256, 0, st>>>(q, nhq * 128, kcs, vcs, nhq, nhk, tp, window, nslots, scale, nsplit, pm, pl, pacc);
    else if (attn_fp16()) k_attn_split3<true><<<dim3(nhk * nsplit, nc), 256, 0, st>>>(q, nhq * 128, kcs, vcs, nhq, nhk, tp, window, nslots, scale, nsplit, pm, pl, pacc);
    else k_attn_split3<false><<<dim3(nhk * nsplit, nc), 256, 0, st>>>(q, nhq * 128, kcs, vcs, nhq, nhk, tp, window, nslots, scale, nsplit, pm, pl, pacc);
    const int n = nhq * 128;
    if (n / 4 != 4 * 128 && n / 4 != 8 * 128) throw std::runtime_error("attention_split: gate act shape");
    ActArgs ga{ACT_GATE, n, out, 1, g, 1, nullptr, 0.f, nullptr, 0.f, nullptr, nullptr, nullptr, 0, 1, in.xh0, in.xh14, in.xs0, in.xs14, in.asum};
    ga.bq = in.bq; ga.bs = in.bs; ga.bfmt = in.bfmt;
    in.nc = nc;
    if (nsplit > 512) throw std::runtime_error("attention_split: nsplit > 512");
    if (n / 4 == 4 * 128) k_attn_combine<4><<<dim3(nhq, nc), 128, 0, st>>>(pm, pl, pacc, nhq, nsplit, out, ga, counters);
    else k_attn_combine<8><<<dim3(nhq, nc), 128, 0, st>>>(pm, pl, pacc, nhq, nsplit, out, ga, counters);
}
} // namespace eng

namespace eng {
// split attention v2: per chunk of 64 positions, scores as register tiles (2 queries x 2 positions per thread, full
// 128-dim dots, no shuffles), per-query softmax statistics via 16-lane shuffles once per chunk, P.V with 8 output dims per
// thread. K rows padded in shared memory (65 half2) so the 2 positions of a thread tile hit different banks.
__global__ void __launch_bounds__(256) k_attn_split2(const float* __restrict__ q, int qstride, __half** kcs, __half** vcs,
        int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, int nsplit,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    constexpr int G = 16, KCH = 64;
    __shared__ float2 qs[G][64];                  // query (scaled), as float2 dim pairs
    __shared__ __half2 kv[KCH][65];               // K chunk, then V chunk (padded)
    __shared__ float P[G][KCH + 1];               // scores -> weights
    __shared__ float mrow[G], corr[G];
    const int kh = blockIdx.x / nsplit, sp = blockIdx.x % nsplit, c = blockIdx.y, tid = threadIdx.x;
    const int pos = tp[2 * c + 1], pb = window > 0 ? max(0, pos - window + 1) : 0, n = pos - pb + 1;
    const int L = ((n + nsplit - 1) / nsplit + KCH - 1) / KCH * KCH;
    const int s0 = pb + sp * L, s1 = min(pos, s0 + L - 1);
    const __half* kc = kcs[c]; const __half* vc = vcs[c];
    for (int i = tid; i < G * 64; i += 256) {
        const int qq = i / 64, e = i % 64;
        const float* src = q + (size_t)c * qstride + (kh * G + qq) * 128 + 2 * e;
        qs[qq][e] = make_float2(src[0] * scale, src[1] * scale);
    }
    if (tid < G) { mrow[tid] = -INFINITY; }
    // P.V ownership: query oq, dims od*8 .. od*8+7
    const int oq = tid / 16, od = tid % 16;
    float acc[8]; for (int i = 0; i < 8; i++) acc[i] = 0.f;
    float lsum = 0.f;                              // running denominator of query oq (kept by lane od == 0 too, all lanes equal)
    // score tile: queries tq0, tq0+8 ; positions tj0, tj0+32
    const int tq0 = tid / 32, tj0 = tid % 32;
    for (int c0 = s0; c0 <= s1; c0 += KCH) {
        __syncthreads();
        const int cbase = c0 % nslots;                 // one modulo per chunk; rows wrap with a compare
        for (int i = tid; i < KCH * 16; i += 256) {     // 16 B loads: 16 per row
            const int j = i / 16, e4 = i % 16, p = c0 + j;
            int sl = cbase + j; if (sl >= nslots) sl -= nslots;
            const uint4 v = p <= s1 ? ((const uint4*)(kc + ((size_t)sl * nhk + kh) * 128))[e4] : make_uint4(0, 0, 0, 0);
            uint32_t* dst = (uint32_t*)&kv[j][4 * e4]; dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
#pragma unroll 8
        for (int e = 0; e < 64; e++) {
            const float2 qa = qs[tq0][e], qb = qs[tq0 + 8][e];
            const float2 ka = __half22float2(kv[tj0][e]), kb = __half22float2(kv[tj0 + 32][e]);
            s00 += qa.x * ka.x + qa.y * ka.y; s01 += qa.x * kb.x + qa.y * kb.y;
            s10 += qb.x * ka.x + qb.y * ka.y; s11 += qb.x * kb.x + qb.y * kb.y;
        }
        const bool va = c0 + tj0 <= s1, vb = c0 + tj0 + 32 <= s1;
        P[tq0][tj0] = va ? s00 : -INFINITY; P[tq0][tj0 + 32] = vb ? s01 : -INFINITY;
        P[tq0 + 8][tj0] = va ? s10 : -INFINITY; P[tq0 + 8][tj0 + 32] = vb ? s11 : -INFINITY;
        __syncthreads();
        // per-query max over the chunk: 16 threads per query, 4 positions each
        {
            float m = fmaxf(fmaxf(P[oq][od * 4], P[oq][od * 4 + 1]), fmaxf(P[oq][od * 4 + 2], P[oq][od * 4 + 3]));
            for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o, 16));
            const float mold = mrow[oq], mnew = fmaxf(mold, m);
            float w4[4], ws = 0.f;
            for (int i = 0; i < 4; i++) { const float sv = P[oq][od * 4 + i]; w4[i] = sv == -INFINITY ? 0.f : __expf(sv - mnew); ws += w4[i]; }
            for (int o = 8; o; o >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, o, 16);
            const float cf = mold == -INFINITY ? 0.f : __expf(mold - mnew);
            __syncwarp();
            for (int i = 0; i < 4; i++) P[oq][od * 4 + i] = w4[i];
            lsum = lsum * cf + ws;
            if (od == 0) { corr[oq] = cf; }
            __syncthreads();
            if (od == 0) mrow[oq] = mnew;
        }
        // V chunk into the same buffer
        for (int i = tid; i < KCH * 16; i += 256) {
            const int j = i / 16, e4 = i % 16, p = c0 + j;
            int sl = cbase + j; if (sl >= nslots) sl -= nslots;
            const uint4 v = p <= s1 ? ((const uint4*)(vc + ((size_t)sl * nhk + kh) * 128))[e4] : make_uint4(0, 0, 0, 0);
            uint32_t* dst = (uint32_t*)&kv[j][4 * e4]; dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        const float cf = corr[oq];
        for (int i = 0; i < 8; i++) acc[i] *= cf;
#pragma unroll 4
        for (int j = 0; j < KCH; j++) {
            const float w = P[oq][j];
#pragma unroll
            for (int i = 0; i < 4; i++) { const float2 v2 = __half22float2(kv[j][od * 4 + i]); acc[2 * i] += w * v2.x; acc[2 * i + 1] += w * v2.y; }
        }
    }
    const int hq = kh * G + oq;
    const size_t pi = ((size_t)c * nhq + hq) * nsplit + sp;
    __syncthreads();
    if (od == 0) { pm[pi] = mrow[oq]; pl[pi] = lsum; }
#pragma unroll
    for (int i = 0; i < 8; i++) pacc[pi * 128 + od * 8 + i] = acc[i];
}
} // namespace eng

namespace eng {
// split attention v3: K and V of a chunk loaded together (one global round trip, fewer barriers), KCH = 32 positions,
// scores as 2 queries x 1 position tiles (16 queries x 32 positions = 512 = 256 threads x 2)
// F16 (option PE_ATTN_FP16): scores as fp16 dot products (HFMA2, two accumulators) and P.V accumulated in fp16 within
// each 32-position chunk (fp32 across chunks): no per-element fp32 conversions; llama.cpp-like precision
template <bool F16>
__global__ void __launch_bounds__(256) k_attn_split3(const float* __restrict__ q, int qstride, __half** kcs, __half** vcs,
        int nhq, int nhk, const int* __restrict__ tp, int window, int nslots, float scale, int nsplit,
        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    constexpr int G = 16, KCH = 32;
    __shared__ float2 qs[G][64];
    __shared__ __half2 qh[F16 ? G : 1][64];
    __shared__ __half2 ks[KCH][65], vs[KCH][64];
    __shared__ float P[G][KCH + 1];
    __shared__ float mrow[G], corr[G];
    const int kh = blockIdx.x / nsplit, sp = blockIdx.x % nsplit, c = blockIdx.y, tid = threadIdx.x;
    const int pos = tp[2 * c + 1], pb = window > 0 ? max(0, pos - window + 1) : 0, n = pos - pb + 1;
    // The number of ranges follows the row's own position, not the longest one of the step: the values of a row do not depend on the others. Ranges beyond it are empty and add exact zeros
    const int ns = window > 0 ? nsplit : min(nsplit, split_ranges(pos)), L = ((n + ns - 1) / ns + KCH - 1) / KCH * KCH;
    const int s0 = pb + sp * L, s1 = min(pos, s0 + L - 1);
    const __half* kc = kcs[c]; const __half* vc = vcs[c];
    for (int i = tid; i < G * 64; i += 256) {
        const int qq = i / 64, e = i % 64;
        const float* src = q + (size_t)c * qstride + (kh * G + qq) * 128 + 2 * e;
        qs[qq][e] = make_float2(src[0] * scale, src[1] * scale);
        if constexpr (F16) qh[qq][e] = __floats2half2_rn(src[0] * scale, src[1] * scale);
    }
    if (tid < G) mrow[tid] = -INFINITY;
    const int oq = tid / 16, od = tid % 16;
    float acc[8]; for (int i = 0; i < 8; i++) acc[i] = 0.f;
    float lsum = 0.f;
    const int tq0 = tid / 32, tj0 = tid % 32;          // score tile: queries tq0, tq0 + 8; position tj0
    for (int c0 = s0; c0 <= s1; c0 += KCH) {
        __syncthreads();
        const int cbase = c0 % nslots;
        for (int i = tid; i < KCH * 32; i += 256) {   // K and V together: 32 rows x 16 uint4 each
            const int which = i >= KCH * 16, ii = which ? i - KCH * 16 : i;
            const int j = ii / 16, e4 = ii % 16, p = c0 + j;
            int sl = cbase + j; if (sl >= nslots) sl -= nslots;
            const __half* base = (which ? vc : kc) + ((size_t)sl * nhk + kh) * 128;
            const uint4 v = p <= s1 ? ((const uint4*)base)[e4] : make_uint4(0, 0, 0, 0);
            uint32_t* dst = which ? (uint32_t*)&vs[j][4 * e4] : (uint32_t*)&ks[j][4 * e4];
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        float s0v = 0.f, s1v = 0.f;
        if constexpr (F16) {
            __half2 a0 = __float2half2_rn(0.f), a1 = a0, b0 = a0, b1 = a0;
#pragma unroll 8
            for (int e = 0; e < 64; e += 2) {
                const __half2 k0 = ks[tj0][e], k1 = ks[tj0][e + 1];
                a0 = __hfma2(qh[tq0][e], k0, a0); a1 = __hfma2(qh[tq0][e + 1], k1, a1);
                b0 = __hfma2(qh[tq0 + 8][e], k0, b0); b1 = __hfma2(qh[tq0 + 8][e + 1], k1, b1);
            }
            const float2 fa0 = __half22float2(a0), fa1 = __half22float2(a1), fb0 = __half22float2(b0), fb1 = __half22float2(b1);
            s0v = (fa0.x + fa0.y) + (fa1.x + fa1.y); s1v = (fb0.x + fb0.y) + (fb1.x + fb1.y);
        } else {
#pragma unroll 8
        for (int e = 0; e < 64; e++) {
            const float2 qa = qs[tq0][e], qb = qs[tq0 + 8][e];
            const float2 k2 = __half22float2(ks[tj0][e]);
            s0v += qa.x * k2.x + qa.y * k2.y; s1v += qb.x * k2.x + qb.y * k2.y;
        }
        }
        const bool va = c0 + tj0 <= s1;
        P[tq0][tj0] = va ? s0v : -INFINITY; P[tq0 + 8][tj0] = va ? s1v : -INFINITY;
        __syncthreads();
        {
            float m = fmaxf(P[oq][od * 2], P[oq][od * 2 + 1]);
            for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o, 16));
            const float mold = mrow[oq], mnew = fmaxf(mold, m);
            float w2[2], ws = 0.f;
            for (int i = 0; i < 2; i++) { const float sv = P[oq][od * 2 + i]; w2[i] = sv == -INFINITY ? 0.f : __expf(sv - mnew); ws += w2[i]; }
            for (int o = 8; o; o >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, o, 16);
            const float cf = mold == -INFINITY ? 0.f : __expf(mold - mnew);
            __syncwarp();
            P[oq][od * 2] = w2[0]; P[oq][od * 2 + 1] = w2[1];
            lsum = lsum * cf + ws;
            if (od == 0) corr[oq] = cf;
            __syncthreads();
            if (od == 0) mrow[oq] = mnew;
        }
        const float cf = corr[oq];
        for (int i = 0; i < 8; i++) acc[i] *= cf;
        if constexpr (F16) {
            __half2 hv[4]; for (int i = 0; i < 4; i++) hv[i] = __float2half2_rn(0.f);
#pragma unroll 8
            for (int j = 0; j < KCH; j++) {
                const __half2 w2 = __float2half2_rn(P[oq][j]);
#pragma unroll
                for (int i = 0; i < 4; i++) hv[i] = __hfma2(w2, vs[j][od * 4 + i], hv[i]);
            }
#pragma unroll
            for (int i = 0; i < 4; i++) { const float2 fv = __half22float2(hv[i]); acc[2 * i] += fv.x; acc[2 * i + 1] += fv.y; }
        } else {
#pragma unroll 4
        for (int j = 0; j < KCH; j++) {
            const float w = P[oq][j];
#pragma unroll
            for (int i = 0; i < 4; i++) { const float2 v2 = __half22float2(vs[j][od * 4 + i]); acc[2 * i] += w * v2.x; acc[2 * i + 1] += w * v2.y; }
        }
        }
    }
    const int hq = kh * G + oq;
    const size_t pi = ((size_t)c * nhq + hq) * nsplit + sp;
    __syncthreads();
    if (od == 0) { pm[pi] = mrow[oq]; pl[pi] = lsum; }
#pragma unroll
    for (int i = 0; i < 8; i++) pacc[pi * 128 + od * 8 + i] = acc[i];
}
} // namespace eng

namespace eng {
// ---------------- exact top-K of a logits row (radix select), for host-side sampling without copying the vocabulary ----
// block per row (gridDim.x = rows); outputs K (value, index + idx_offset) pairs, unsorted.
__device__ __forceinline__ uint32_t fkey(float f) { const uint32_t u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__global__ void __launch_bounds__(1024) k_topk(const float* __restrict__ logits, int n, int K, int idx_offset,
                                               float* __restrict__ vals, int* __restrict__ idx) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t s_prefix, s_mask; __shared__ int s_kleft; __shared__ int s_out, s_eq;
    const float* row = logits + (size_t)blockIdx.x * n;
    if (threadIdx.x == 0) { s_prefix = 0; s_mask = 0; s_kleft = K; }
    for (int pass = 0; pass < 4; pass++) {
        const int shift = 24 - 8 * pass;
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        const uint32_t prefix = s_prefix, mask = s_mask;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t k = fkey(row[i]);
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xff], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {                       // walk bins from the top until kleft is reached
            int kl = s_kleft, b = 255;
            for (; b > 0; b--) { if ((int)hist[b] >= kl) break; kl -= hist[b]; }
            s_prefix = prefix | ((uint32_t)b << shift); s_mask = mask | (0xffu << shift); s_kleft = kl;
        }
        __syncthreads();
    }
    // threshold key T = s_prefix; take all keys > T and the first s_kleft keys == T
    if (threadIdx.x == 0) { s_out = 0; s_eq = 0; }
    __syncthreads();
    const uint32_t T = s_prefix; const int kleft = s_kleft;
    float* vo = vals + (size_t)blockIdx.x * K; int* io = idx + (size_t)blockIdx.x * K;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const uint32_t k = fkey(row[i]);
        if (k > T) { const int o = atomicAdd(&s_out, 1); vo[o] = row[i]; io[o] = i + idx_offset; }
        else if (k == T) { const int e = atomicAdd(&s_eq, 1); if (e < kleft) { const int o = atomicAdd(&s_out, 1); vo[o] = row[i]; io[o] = i + idx_offset; } }
    }
}
void topk(const float* logits, int n, int rows, int K, int idx_offset, float* vals, int* idx, cudaStream_t st) {
    k_topk<<<rows, 1024, 0, st>>>(logits, n, K, idx_offset, vals, idx);
}
} // namespace eng
