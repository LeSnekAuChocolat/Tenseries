/* SPDX-License-Identifier: MPL-2.0 */ // pgb.cuh - mode B (sm_61: P6000 / P40) GEMV framework.
// Activations: int16 per value (one float scale per 32), split in two signed bytes x = 256*hi + lo, so 4 weights cost two DP4A.
// The integer sums are exact; the only rounding is the 16-bit activation quantization.
// Layout: rows in groups of R; K cut in chunks of 32 records (one per lane). Chunk = [W][E][SC][D]; the W part is stored
// uint4-vector major (vector k of all lanes contiguous), so every load instruction reads one contiguous 512-byte span.
// Short rows (K = 512, 256): FOLD = 1024/K consecutive row groups share a chunk so that every lane has work.
// A tensor may hold several equal matrices (experts); each is one contiguous region (stride mat_bytes).
#pragma once
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <algorithm>
#define PGB_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
namespace pgb {
static constexpr int R = 4;
template <int N> struct VecB; template <> struct VecB<4> { typedef uint32_t T; }; template <> struct VecB<8> { typedef uint2 T; }; template <> struct VecB<16> { typedef uint4 T; };

inline int fold_of(int K) { return K >= 1024 ? 1 : 1024 / K; }
template <class T> struct Lay {
    static constexpr int DSB = T::BW / 32;
    PGB_HD static int oE(int n) { return n * R * T::NW * 4; }
    PGB_HD static int oS(int n) { return oE(n) + n * R * T::NE; }
    PGB_HD static int oD(int n) { return oS(n) + (T::HAS_SC ? n / 2 * R : 0); }
    PGB_HD static int bytes(int n) { return (oD(n) + n / DSB * R * 2 * T::ND + 15) & ~15; }
    // chunk-major: chunk t of all groups is one band
    PGB_HD static size_t off(int g, int t, int ng, int nsb) {
        const int nc = (nsb + 31) >> 5, nl = nsb - (nc - 1) * 32;
        return t < nc - 1 ? ((size_t)t * ng + g) * bytes(32) : (size_t)(nc - 1) * ng * bytes(32) + (size_t)g * bytes(nl); }
    PGB_HD static size_t mat_bytes(int ng, int nsb) { return off(ng, ((nsb + 31) >> 5) - 1, ng, nsb); }
};
template <class T> void repack(const uint8_t* src, int K, int N, uint8_t* dst, int g0 = 0, int g1 = 1 << 30) {   // row groups g0..g1-1
    typedef Lay<T> L; const int F = fold_of(K), nsb = K / 32, vsb = nsb * F, ng = N / (R * F); const size_t rb = (size_t)K / T::BW * T::BB;
    for (int g = g0; g < std::min(g1, ng); g++) for (int t0 = 0; t0 < vsb; t0 += 32) {
        const int n = std::min(32, vsb - t0); uint8_t* C = dst + L::off(g, t0 / 32, ng, vsb);
        for (int i = 0; i < n; i++) for (int r = 0; r < R; r++) {
            const int v = t0 + i, f = v / nsb, sb = v % nsb, ib = sb % L::DSB;
            const uint8_t* b = src + ((size_t)(g * F + f) * R + r) * rb + (size_t)(sb / L::DSB) * T::BB;
            uint32_t w[T::NW] = {}, e = 0; uint8_t sc = 0; T::rec(b, ib, w, e, sc);
            for (int c = 0; c < T::NW; c++) { const int q = r * T::NW + c; memcpy(C + ((q >> 2) * n + i) * 16 + (q & 3) * 4, &w[c], 4); }   // vector-major: one load = 32 lanes x 16 contiguous bytes
            if (T::NE) memcpy(C + L::oE(n) + (i * R + r) * T::NE, &e, T::NE);
            if (T::HAS_SC && !(ib & 1)) C[L::oS(n) + (i / 2) * R + r] = sc;
            if (ib == 0) { uint16_t d[T::ND]; T::dh(b, d); memcpy(C + L::oD(n) + ((i / L::DSB) * R + r) * 2 * T::ND, d, 2 * T::ND); }
        }
    }
}
// The same on the card, for M matrices behind each other: every record writes its own bytes, so one thread per record.
template <class T> __global__ void k_repack(const uint8_t* __restrict__ src, size_t ss, uint8_t* __restrict__ dst, size_t ds, int K, int N, int F, int M) { typedef Lay<T> L; const int nsb = K / 32, vsb = nsb * F, ng = N / (R * F); const size_t rb = (size_t)K / T::BW * T::BB, one = (size_t)N * nsb, all = one * M;
#pragma unroll 1
    for (size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x; u < all; u += (size_t)gridDim.x * blockDim.x) { const int m = u / one, x = u - m * one, row = x / nsb, sb = x % nsb, g = row / (R * F), f = row / R % F, r = row % R, v = f * nsb + sb, t0 = v & ~31, i = v - t0, n = min(32, vsb - t0), ib = sb % L::DSB;
        uint8_t* C = dst + ds * m + L::off(g, t0 / 32, ng, vsb); const uint8_t* b = src + ss * m + row * rb + (size_t)(sb / L::DSB) * T::BB; uint32_t w[T::NW] = {}, e = 0; uint8_t sc = 0; T::rec(b, ib, w, e, sc);
#pragma unroll
        for (int c = 0; c < T::NW; c++) { const int q = r * T::NW + c; *(uint32_t*)(C + ((q >> 2) * n + i) * 16 + (q & 3) * 4) = w[c]; }
#pragma unroll
        for (int c = 0; c < T::NE; c++) C[L::oE(n) + (i * R + r) * T::NE + c] = (uint8_t)(e >> (8 * c));
        if (T::HAS_SC && !(ib & 1)) C[L::oS(n) + (i / 2) * R + r] = sc;
        if (ib == 0) { uint16_t d[T::ND]; T::dh(b, d);
#pragma unroll
            for (int c = 0; c < T::ND; c++) *(uint16_t*)(C + L::oD(n) + (((i / L::DSB) * R + r) * T::ND + c) * 2) = d[c]; } } }
// ---- activations: per 32 values {uint4 hi[2], lo[2]} and a float scale ----
struct Act { uint4* q; float* s; };          // q: [K/32][4], s: [K/32]
// one warp quantizes 32 values (lane i holds v)
PGB_D void act_store(float v, uint4* q, float* s, int sb) {
    const int l = threadIdx.x & 31;
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
#ifdef PGB_ACT8     // test only: llama.cpp's q8_1 rounding (int8 per 32), to compare forward passes like for like
    { const int x8 = (int)roundf(m > 0.f ? v * (127.f / m) : 0.f); uint8_t* p8 = (uint8_t*)(q + (size_t)sb * 4); p8[l] = (uint8_t)x8; p8[32 + l] = 0; if (l == 0) s[sb] = m * (1.f / (127.f * 256.f)); return; }
#endif
    const float is = m > 0.f ? 32639.f / m : 0.f;
    const int x = __float2int_rn(v * is), lo = (int)(int8_t)(x & 0xff), hi = (x - lo) >> 8;
    uint8_t* p = (uint8_t*)(q + (size_t)sb * 4); p[l] = (uint8_t)hi; p[32 + l] = (uint8_t)lo;
    if (l == 0) s[sb] = m * (1.f / 32639.f);
}
template <class T> struct Frag { uint32_t w[R][T::NW]; uint32_t e; uint2 e2; uint4 e4; uint32_t sc; __half d[R][T::ND]; };
template <class T> PGB_D uint32_t ebyte(const Frag<T>& f, int r) {
    if constexpr (T::NE == 0) return 0; else if constexpr (T::NE == 1) return (f.e >> (8 * r)) & 0xff;
    else if constexpr (T::NE == 2) return ((r < 2 ? f.e2.x : f.e2.y) >> (16 * (r & 1))) & 0xffff;
    else return r == 0 ? f.e4.x : r == 1 ? f.e4.y : r == 2 ? f.e4.z : f.e4.w; }
template <class T> PGB_D void load(Frag<T>& f, const uint8_t* __restrict__ C, int lane, int n) {
    typedef Lay<T> L;
#pragma unroll
    for (int k = 0; k < T::NW; k++) ((uint4*)&f.w[0][0])[k] = __ldg((const uint4*)C + k * n + lane);
    if constexpr (T::NE == 1) f.e = __ldg((const uint32_t*)(C + L::oE(n)) + lane);
    if constexpr (T::NE == 2) f.e2 = __ldg((const uint2*)(C + L::oE(n)) + lane);
    if constexpr (T::NE == 4) f.e4 = __ldg((const uint4*)(C + L::oE(n)) + lane);
    if constexpr (T::HAS_SC) f.sc = __ldg((const uint32_t*)(C + L::oS(n)) + (lane >> 1));
    typedef typename VecB<R * 2 * T::ND>::T TD; *(TD*)f.d = __ldg((const TD*)(C + L::oD(n)) + lane / L::DSB);
}
// ---- kernel. Work item = (matrix slot m, row group g, split s). Matrix index = ids ? ids[m] : m, activations at
// xq + (per_mat ? m >> (per_mat - 1) : 0) * K/32. Output y[(m*ks + s)*N + row]; with ks > 1 the consumer sums the ks parts.
// Requirements: K * F a multiple of 1024 (only full chunks), nm <= 32 and nm, ks powers of two, ks divides the chunk count.
// CODE SIZE MATTERS: a model layer runs ~10 different kernels and sm_61 caches only ~24 KB of instructions;
// an evicted 13 KB kernel loses 10-20 us per launch. So the four rows of a chunk are loaded together but decoded by one loop
// body: the row being decoded is always in the first registers and the fragment is rotated after each row. ----
template <class T> PGB_D void next_row(Frag<T>& f) {
    uint32_t* w = &f.w[0][0];
#pragma unroll
    for (int i = 0; i < (R - 1) * T::NW; i++) w[i] = w[i + T::NW];
    if constexpr (T::NE == 1) f.e >>= 8;
    if constexpr (T::NE == 2) { f.e2.x = (f.e2.x >> 16) | (f.e2.y << 16); f.e2.y >>= 16; }
    if constexpr (T::NE == 4) { f.e4.x = f.e4.y; f.e4.y = f.e4.z; f.e4.z = f.e4.w; }
    if constexpr (T::HAS_SC) f.sc >>= 8; }
template <class T, int BT>
__global__ void __launch_bounds__(BT) k_gemv(const uint8_t* __restrict__ W, size_t stride, const uint8_t* const* __restrict__ wt, const int* __restrict__ ids, int nm,
        const uint4* __restrict__ xq, const float* __restrict__ xs, int per_mat, const uint4* __restrict__ tg, float* __restrict__ y, int K, int N, int F, int ks) {
    typedef Lay<T> L; const int LN = 32 / F;   // lanes per row
    __shared__ uint4 st[T::TAB / 16]; __shared__ const uint8_t* bs[64]; __shared__ int ar[64];
    if (threadIdx.x < (unsigned)nm) { const int e = ids ? ids[threadIdx.x] : threadIdx.x; bs[threadIdx.x] = wt ? wt[e] : W + stride * e; ar[threadIdx.x] = per_mat ? (int)threadIdx.x / per_mat * (K >> 5) : 0; }   // wt: one address per matrix, on the card or in pinned host memory
    if (T::TAB > 16) {
#pragma unroll 1
        for (int i = threadIdx.x; i < T::TAB / 16; i += BT) st[i] = tg[i]; }
    __syncthreads();
    // the last chunk may be partial: nl records (K = 6656 = 6.5 chunks); its lanes >= nl contribute nothing
    const int lane = threadIdx.x & 31, nsb = K >> 5, ng = N / (R * F), vsb = nsb * F, nch = (vsb + 31) >> 5, nl = vsb - (nch - 1) * 32, cps = nch / ks;
    const int lk = 31 - __clz(ks), nwi = (ng * nm) << lk; const float inm = 1.f / nm;   // any nm: i / nm by float, exact for i < 2^20
    const char* t = (const char*)st;
    int i = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), left = 0, ci = 0, a = 0, ch = 0, g = 0; const uint8_t* wb = nullptr;   // next chunk to load: item i, `left` chunks to go
    Frag<T> f, nf; uint4 x[4], nx[4]; float xsc = 0.f, nxs = 0.f, acc[R] = {0.f, 0.f, 0.f, 0.f}; bool first = true, last = false, nlast = false;
    if (i >= nwi) return;
    left = cps;
#pragma unroll 1
    for (;;) {
        if (left == cps)   // a matrix without an address is not on the card: skip its work items
#pragma unroll 1
            while (i < nwi && !bs[i - (int)((i + 0.5f) * inm) * nm]) i += gridDim.x * (BT / 32);
        const bool more = i < nwi;
        if (more) {   // prefetch
            if (left == cps) { const int u = (int)((i + 0.5f) * inm), m = i - u * nm, c0 = (u & (ks - 1)) * cps; g = u >> lk; ch = c0; a = ar[m] + c0 * 32 + (lane & (LN - 1));
                wb = bs[m]; }
            const int n = ch == nch - 1 ? nl : 32; const bool lok = lane < n;
            const uint8_t* w = wb + L::off(g, ch, ng, vsb);
#ifdef PGB_NOLOAD      // lab ablation: weights always from the same few chunks (cache hits), decode unchanged
            load<T>(nf, W + (i & 7) * B, lane, 32);
#else
            if (lok) load<T>(nf, w, lane, n); else nf = Frag<T>{};
#endif
            const uint4* xp = xq + a * 4;
#pragma unroll
            for (int k = 0; k < 4; k++) nx[k] = lok ? __ldg(xp + k) : make_uint4(0, 0, 0, 0);
            nxs = lok ? __ldg(xs + a) : 0.f; ch++; a += 32; nlast = --left == 0; }
        if (!first) {
            const int* hi = (const int*)&x[0], *lo = (const int*)&x[2]; float as[T::NSUB] = {};
            if constexpr (T::HAS_MIN) {
#pragma unroll
                for (int g = 0; g < T::NSUB; g++) { int h = 0, l = 0;
#pragma unroll
                    for (int k = g * 8 / T::NSUB; k < (g + 1) * 8 / T::NSUB; k++) { h = __dp4a(0x01010101, hi[k], h); l = __dp4a(0x01010101, lo[k], l); }
                    as[g] = (float)((h << 8) + l) * xsc; } }
#pragma unroll 1
            for (int r = 0; r < R; r++) {
                const uint32_t e = T::NE == 1 ? f.e & 0xff : T::NE == 2 ? f.e2.x & 0xffff : T::NE == 4 ? f.e4.x : 0u, sc = T::HAS_SC ? f.sc & 0xff : 0;
                float d[T::ND], fs[T::NSUB], fm[T::NSUB] = {};
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[0][j]);
                T::scale(f.w[0], e, sc, lane, d, fs, fm); T::prep(f.w[0], e); float v = acc[0];
#pragma unroll
                for (int g = 0; g < T::NSUB; g++) { int h = 0, l = 0;
#pragma unroll
                    for (int k = g * 4 / T::NSUB; k < (g + 1) * 4 / T::NSUB; k++) { const uint2 q = T::pair(k, f.w[0], e, t);
                        h = __dp4a((int)q.x, hi[2 * k], h); l = __dp4a((int)q.x, lo[2 * k], l); h = __dp4a((int)q.y, hi[2 * k + 1], h); l = __dp4a((int)q.y, lo[2 * k + 1], l); }
                    v = fmaf((float)((h << 8) + l) * xsc, fs[g], v); }
                if constexpr (T::HAS_MIN) {
#pragma unroll
                    for (int g = 0; g < T::NSUB; g++) v = fmaf(-fm[g], as[g], v); }
                acc[0] = acc[1]; acc[1] = acc[2]; acc[2] = acc[3]; acc[3] = v;
                next_row<T>(f);
#pragma unroll
                for (int q = 0; q < R - 1; q++) for (int j = 0; j < T::ND; j++) f.d[q][j] = f.d[q + 1][j];
            }
            if (last) {   // transposed reduction: the 4 rows end in 4 groups of LN/4 lanes
                const int o1 = LN >> 1, o2 = LN >> 2; const bool h = lane & o1, h2 = lane & o2;
                float p = h ? acc[2] : acc[0], q = h ? acc[3] : acc[1]; p += __shfl_xor_sync(0xffffffff, h ? acc[0] : acc[2], o1); q += __shfl_xor_sync(0xffffffff, h ? acc[1] : acc[3], o1);
                float v = h2 ? q : p; v += __shfl_xor_sync(0xffffffff, h2 ? p : q, o2);
#pragma unroll 1
                for (int o = LN >> 3; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if ((lane & ((LN >> 2) - 1)) == 0) { const int u = (int)((ci + 0.5f) * inm), m = ci - u * nm; y[((m << lk) + (u & (ks - 1))) * N + ((u >> lk) * F + lane / LN) * R + (h ? 2 : 0) + (h2 ? 1 : 0)] = v; }
                acc[0] = acc[1] = acc[2] = acc[3] = 0.f; }
        }
        if (!more) break;
        f = nf; xsc = nxs; last = nlast; ci = i; first = false;
#pragma unroll
        for (int k = 0; k < 4; k++) x[k] = nx[k];
        if (nlast) { i += gridDim.x * (BT / 32); left = cps; }
    }
}
template <class T, int BT> void launch_gemv(int grid, cudaStream_t s, const uint8_t* W, size_t stride, const uint8_t* const* wt, const int* ids, int nm, const uint4* xq, const float* xs, int per_mat, const uint4* tg, float* y, int K, int N, int ks) {
    const int F = fold_of(K), nch = (K / 32 * F + 31) / 32; if (K % 256 || F > 4 || nm > 64 || (size_t)N / (R * F) * nm * ks >= (1u << 20) || (ks & (ks - 1)) || nch % ks) { printf("k_gemv: unsupported shape K=%d N=%d nm=%d ks=%d\n", K, N, nm, ks); exit(1); }
    k_gemv<T, BT><<<grid, BT, 0, s>>>(W, stride, wt, ids, nm, xq, xs, per_mat, tg, y, K, N, F, ks); }
} // namespace pgb
