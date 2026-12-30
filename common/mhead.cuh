/* SPDX-License-Identifier: MPL-2.0 */ // mhead.cuh - Muse's draft head on the card(s), included by the three Muse engines. MH_LAYOUT 0: output.weight packed as in qmat.cu (P100 engines), 1: as in pgb.cuh (P6000 engine); IQ4_XS only
#pragma once
#include <cuda_fp16.h>
#include <algorithm>
#include <memory>
#include "ggml.h"
#include "mhead.hpp"
#ifndef MH_LAYOUT
#define MH_LAYOUT 0
#endif
namespace mhead {
enum { MH_L = 640 };   // longest list of candidates: 256 of the head's tables, up to 384 from the text
#define MH_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "draft head: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
static __constant__ const float mh_kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static __device__ __forceinline__ float mh_wsum(float a) { for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o); return a; }
static __device__ __forceinline__ float mh_bsum(float a, float* red) { a = mh_wsum(a); const int w = threadIdx.x >> 5, l = threadIdx.x & 31; if (l == 0) red[w] = a; __syncthreads(); float s = 0.f; if (threadIdx.x < 32) { s = l < (int)(blockDim.x >> 5) ? red[l] : 0.f; s = mh_wsum(s); if (l == 0) red[0] = s; } __syncthreads(); return red[0]; }
// block 0: h / rms, block 1: e / rms
static __global__ void mh_norm(const float* __restrict__ h, const float* __restrict__ e, float* __restrict__ x, int D) { __shared__ float red[32]; const float* v = blockIdx.x ? e : h; float a = 0.f; for (int i = threadIdx.x; i < D; i += blockDim.x) a += v[i] * v[i]; const float r = rsqrtf(mh_bsum(a, red) / D); for (int i = threadIdx.x; i < D; i += blockDim.x) x[blockIdx.x * D + i] = v[i] * r; }
static __global__ void mh_down(const __half* __restrict__ V, const float* __restrict__ x, float* __restrict__ y, int n) { __shared__ float red[32]; const __half2* v = (const __half2*)(V + (size_t)blockIdx.x * n); float a = 0.f;
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) { const float2 w = __half22float2(v[i]), z = ((const float2*)x)[i]; a = fmaf(w.x, z.x, fmaf(w.y, z.y, a)); } a = mh_bsum(a, red); if (threadIdx.x == 0) y[blockIdx.x] = a; }
static __global__ void mh_up(const __half* __restrict__ U, const float* __restrict__ y, const float* __restrict__ x, int r, float* __restrict__ z) { const int d = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31; const __half2* u = (const __half2*)(U + (size_t)d * r); float a = 0.f;
    for (int i = l; i < r / 2; i += 32) { const float2 w = __half22float2(u[i]), q = ((const float2*)y)[i]; a = fmaf(w.x, q.x, fmaf(w.y, q.y, a)); } a = mh_wsum(a); if (l == 0) z[d] = x[d] + a; }
static __global__ void mh_final(float* __restrict__ z, const float* __restrict__ wn, int D) { __shared__ float red[32]; float a = 0.f; for (int i = threadIdx.x; i < D; i += blockDim.x) a += z[i] * z[i]; const float r = rsqrtf(mh_bsum(a, red) / D + 1e-5f); for (int i = threadIdx.x; i < D; i += blockDim.x) z[i] *= r * wn[i]; }
// one warp per candidate; record = 32 weights = one lane. Rows lie in groups of 4, K in chunks of 32 records
static __global__ void mh_cand(const uint8_t* __restrict__ M, const int* __restrict__ id, int n, const float* __restrict__ z, int K, int N, float* __restrict__ out) { const int c = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (c >= n) return;
    const int nsb = K >> 5, ng = N / 4, G = id[c] / 4, r = id[c] % 4, nch = (nsb + 31) >> 5; float a = 0.f;
    for (int ch = 0; ch < nch; ch++) { const int m = ch == nch - 1 ? nsb - ch * 32 : 32; if (lane >= m) break;
#if MH_LAYOUT == 0
        const size_t CB = 32 * 4 * 17, last = ((size_t)m * 4 * 17 + 15) & ~(size_t)15; const uint8_t* C = M + (ch < nch - 1 ? ((size_t)ch * ng + G) * CB : (size_t)(nch - 1) * ng * CB + G * last);
        const uint4 w = *(const uint4*)(C + (lane * 4 + r) * 16); const uint8_t* S = C + m * 64, *Dp = S + m / 2 * 4 + ((lane / 8) * 4 + r) * 4; const uint32_t hs = *(const uint16_t*)(Dp + 2);
        const int sc = (int)(((S[(lane / 2) * 4 + r] >> (4 * (lane & 1))) & 15) | ((hs >> (2 * (lane & 7))) & 3) << 4) - 32;
#else
        const size_t CB = 32 * 4 * 17 + 32, last = ((size_t)m * 4 * 17 + m / 8 * 8 + 15) & ~(size_t)15; const uint8_t* C = M + (ch < nch - 1 ? ((size_t)ch * ng + G) * CB : (size_t)(nch - 1) * ng * CB + G * last);
        const uint4 w = *(const uint4*)(C + (r * m + lane) * 16); const uint8_t* Dp = C + m * 68 + ((lane / 8) * 4 + r) * 2; const int sc = (int)(C[m * 64 + lane * 4 + r] & 63) - 32;
#endif
        const float s = __half2float(*(const __half*)Dp) * (float)sc; const uint32_t q[4] = {w.x, w.y, w.z, w.w}; const float* x = z + (ch * 32 + lane) * 32; float v = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
#pragma unroll
            for (int j = 0; j < 8; j++) v = fmaf(mh_kv[(q[k] >> (4 * j)) & 15], x[8 * k + j], v); } a = fmaf(v, s, a); }
    a = mh_wsum(a); if (lane == 0) out[c] = a; }
// Every card holds U and V and scores the candidates whose rows of output.weight it has: rows v0 .. v0 + N - 1
struct Card { int dev; cudaStream_t st; const uint8_t* out; int v0, N; const float* wn; __half *U = nullptr, *V = nullptr; float *e, *x, *y, *z, *sc; int* id; float* host; int n = 0; int at[MH_L]; };
struct Drafter { Head H; std::vector<Card> cs; const uint16_t* emb; std::vector<int> c; std::vector<float> score; std::vector<uint32_t> mark; uint32_t turn = 0;   // emb: BF16 rows in host memory; c, score: candidates of the last guess
    void release() { for (Card& k : cs) { cudaSetDevice(k.dev); cudaFree(k.U); cudaFree(k.V); cudaFree(k.e); if (k.host) cudaFreeHost(k.host); k.U = k.V = nullptr; k.e = k.host = nullptr; } }
    Drafter(const std::string& dir, int D, int V, const uint16_t* e, const std::vector<Card>& cards) : H(dir, D), cs(cards), emb(e), score(MH_L) { if (H.nv != V) throw std::runtime_error("vocabulary of successors.bin"); int d0; MH_CK(cudaGetDevice(&d0)); std::vector<uint16_t> t;
        for (Card& k : cs) k.U = k.V = nullptr, k.e = k.host = nullptr;
        auto need = [&](cudaError_t r) { if (r != cudaSuccess) { cudaGetLastError(); release(); cudaSetDevice(d0); throw std::runtime_error(std::string("no memory for the head: ") + cudaGetErrorString(r)); } };   // the server goes on without the head
        for (Card& k : cs) { MH_CK(cudaSetDevice(k.dev)); auto up = [&](const std::vector<float>& v) { t.resize(v.size()); ggml_fp32_to_fp16_row(v.data(), t.data(), v.size()); __half* p; need(cudaMalloc(&p, 2 * v.size())); MH_CK(cudaMemcpy(p, t.data(), 2 * v.size(), cudaMemcpyHostToDevice)); return p; }; k.U = up(H.U); k.V = up(H.V);
            float* w; need(cudaMalloc(&w, (D + MH_L + 2 * D + H.r + D + MH_L) * 4)); k.e = w; k.id = (int*)(w + D); k.x = w + D + MH_L; k.y = k.x + 2 * D; k.z = k.y + H.r; k.sc = k.z + D; need(cudaMallocHost(&k.host, (D + 2 * MH_L) * 4)); }
        MH_CK(cudaSetDevice(d0)); }
    // h[i]: the row's residual stream on card i. The guess for the token after x1, -1 = none. more: tokens of the text before (guess.h, ContextList), scored beside the head's own list
    int draft(const float* const* h, int x1, float* margin, const int* more, int n_more) { const int D = H.D; *margin = 0; if (x1 < 0 || x1 >= H.nv) return -1; H.cand(x1, c); if (mark.empty()) mark.assign(H.nv, 0); if (n_more > 0) { if (!++turn) { std::fill(mark.begin(), mark.end(), 0u); turn = 1; } for (int t : c) mark[t] = turn; for (int j = 0; j < n_more && (int)c.size() < MH_L; j++) if (more[j] >= 0 && more[j] < H.nv && mark[more[j]] != turn) mark[more[j]] = turn, c.push_back(more[j]); } int d0; MH_CK(cudaGetDevice(&d0));
        for (size_t i = 0; i < cs.size(); i++) { Card& k = cs[i]; MH_CK(cudaSetDevice(k.dev)); const uint16_t* w = emb + (size_t)x1 * D; for (int j = 0; j < D; j++) { const uint32_t v = (uint32_t)w[j] << 16; memcpy(k.host + j, &v, 4); }
            k.n = 0; for (size_t j = 0; j < c.size(); j++) if (c[j] >= k.v0 && c[j] < k.v0 + k.N) { k.at[k.n] = j; ((int*)k.host)[D + k.n++] = c[j] - k.v0; } if (!k.n) continue; const int r = H.r;
            MH_CK(cudaMemcpyAsync(k.e, k.host, (D + k.n) * 4, cudaMemcpyHostToDevice, k.st)); mh_norm<<<2, 512, 0, k.st>>>(h[i], k.e, k.x, D); mh_down<<<r, 256, 0, k.st>>>(k.V, k.x, k.y, 2 * D); mh_up<<<D / 4, 128, 0, k.st>>>(k.U, k.y, k.x, r, k.z); mh_final<<<1, 512, 0, k.st>>>(k.z, k.wn, D); mh_cand<<<(k.n + 3) / 4, 128, 0, k.st>>>(k.out, k.id, k.n, k.z, D, k.N, k.sc);
            MH_CK(cudaMemcpyAsync(k.host + D + MH_L, k.sc, k.n * 4, cudaMemcpyDeviceToHost, k.st)); }
        for (Card& k : cs) if (k.n) { MH_CK(cudaSetDevice(k.dev)); MH_CK(cudaStreamSynchronize(k.st)); for (int j = 0; j < k.n; j++) score[k.at[j]] = k.host[H.D + MH_L + j]; } MH_CK(cudaSetDevice(d0));
        int b = -1; float v1 = -1e30f, v2 = -1e30f; for (size_t j = 0; j < c.size(); j++) if (score[j] > v1) { v2 = v1; v1 = score[j]; b = j; } else if (score[j] > v2) v2 = score[j]; if (b < 0) return -1; *margin = v1 - v2; return c[b]; } };
}
