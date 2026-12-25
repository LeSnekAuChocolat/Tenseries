/* SPDX-License-Identifier: MPL-2.0 */ // pg.cuh — Pascal GEMV kernel framework, mode A (sm_60: fp16 HFMA2 dequant).
//
// A weight matrix (N rows x K) of one ggml quant type is repacked once, losslessly (same bytes, reordered), into
// row groups of R rows. Within a group the K dimension is cut into chunks of 32 sub-blocks (32 weights each);
// each chunk is one contiguous span:
//     [W: n*R*NW u32][E: n*R*NE bytes][SC: n/2*R bytes, if HAS_SC][D: n/DSB*R*ND halves]
// (DSB = sub-blocks per GGUF block: 8 for 256-weight blocks, 2 for Q2_0, 1 for Q8_0)
// n = sub-blocks in the chunk (32, or the remainder in the last chunk); within each part the R rows of one sub-block
// are adjacent, so one lane loads its sub-block for all R rows with a few wide loads.
//
// A type trait T supplies (see types_a.cuh):
//   BLOCK_BYTES, BW (weights per GGUF block), NW, NE (0, 1 or 2), HAS_SC, ND (halves per GGUF block: d, dmin, ...),
//   RB4 (= 4 * bytes per row-sub-block),
//   NEED_ASUM (needs activation sums: per 8 values, always of the 2^14-scaled fp16 copy; segment s of NSUB sums 32/NSUB values), ACT_EXP (activations scaled to |x| < 2^ACT_EXP),
//   NGRP groups per sub-block of GW half2 words each (NGRP*GW = 16), NSUB scale segments per sub-block,
//   GRID_BYTES (shared-memory table, multiple of 16), NSCF (float LUT size)
//   host:   grid(uint8_t* GRID_BYTES), scf(float*), repack_sb(block*, ib, w[NW], e(u32), scb), get_d(block*, uint16_t[ND])
//   device: prep(s_scf, w, e, scb, sb, dh[ND] (raw halves), fs[NSUB], fm[NSUB])   per segment: acc += hsum*fs - asum*fm;
//           may rewrite w in registers
//           fetch(k, w, e, s_grid, o[GW])        signed fp16 words of group k
// Activations: fp16 with one power-of-two scale per column (|x| < 1), applied at the end.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define PG_CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s @%s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

namespace pg {

// L2 prefetch of [p, p + bytes): this thread's share when nthreads threads with rank `rank` split the range in 128 B lines.
// Used to pull the start of the NEXT matrix into L2 while a kernel's tail / a small kernel leaves DRAM idle.
__device__ __forceinline__ void l2_prefetch(const uint8_t* p, int bytes, int rank, int nthreads) {
    if (!p) return;
    for (int off = rank * 128; off < bytes; off += nthreads * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + off));
}

template <int N> struct VecB;
template <> struct VecB<1>  { typedef uint8_t T; };
template <> struct VecB<2>  { typedef uint16_t T; };
template <> struct VecB<4>  { typedef uint32_t T; };
template <> struct VecB<8>  { typedef uint2 T; };
template <> struct VecB<16> { typedef uint4 T; };

template <class T> struct EType { typedef typename VecB<(T::NE > 0 ? T::NE : 1)>::T type; };

// ---- layout ----
template <class T> struct DSBof { static constexpr int v = T::BW / 32; };
template <class T, int R> struct Layout {
    static constexpr int DSB = DSBof<T>::v;
    // row-group stride, padded to 16 bytes so every group (and every chunk in it) starts 16-byte aligned
    __host__ __device__ static size_t group_bytes(int nsb) { return ((size_t)nsb * R * T::RB4 / 4 + 15) & ~(size_t)15; }
    // Where chunk t of row group g lives. Chunk-major (default): chunk t of all row groups is one contiguous band, so the
    // warps working on chunk t at the same time stream one region instead of ~900 scattered ones (DRAM row locality).
    // Group-major (PG_GROUP_MAJOR): each row group's chunks are contiguous.
    __host__ __device__ static size_t chunk_off(int g, int t, int ngroups, int nsb) {
        const int nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
#ifdef PG_GROUP_MAJOR
        (void)nchunks; (void)nlast; (void)ngroups;
        return (size_t)g * group_bytes(nsb) + (size_t)chunk_bytes(32) * t;
#else
        const size_t CB = chunk_bytes(32), CBl = ((size_t)chunk_bytes(nlast) + 15) & ~(size_t)15;
        return t < nchunks - 1 ? ((size_t)t * ngroups + g) * CB : (size_t)(nchunks - 1) * ngroups * CB + (size_t)g * CBl;
#endif
    }
    __host__ __device__ static size_t total_bytes(int nsb, int ngroups) {
#ifdef PG_GROUP_MAJOR
        return (size_t)ngroups * group_bytes(nsb);
#else
        return chunk_off(ngroups, (nsb + 31) / 32 - 1, ngroups, nsb);   // = offset just past the last group's last chunk
#endif
    }
    __host__ __device__ static int chunk_bytes(int n) { return n * R * T::RB4 / 4; }
    __host__ __device__ static int offE(int n) { return n * R * T::NW * 4; }
    __host__ __device__ static int offSC(int n) { return offE(n) + n * R * T::NE; }
    __host__ __device__ static int offD(int n) { return offSC(n) + (T::HAS_SC ? n / 2 * R : 0); }
    static_assert(T::RB4 == 4 * (T::NW * 4 + T::NE) + (T::HAS_SC ? 2 : 0) + 8 * T::ND / DSB, "RB4 does not match the parts");
};

// host repack: src = N rows of K/256 blocks -> dst (N/R * group_bytes)
template <class T, int R>
void repack(const uint8_t* src, int K, int N, uint8_t* dst, int row0 = 0, int row1 = -1) {
    typedef Layout<T, R> L;
    constexpr int DSB = L::DSB;
    const int nb = K / T::BW, nsb = K / 32;
    if (row1 < 0) row1 = N;
    for (int row = row0; row < row1; row++) {
        const int g = row / R, r = row % R;
        for (int t0 = 0; t0 < nsb; t0 += 32) {
            const int n = nsb - t0 < 32 ? nsb - t0 : 32;
            uint8_t* C = dst + L::chunk_off(g, t0 / 32, N / R, nsb);
            for (int i = 0; i < n; i++) {
                const int sb = t0 + i, b = sb / DSB, ib = sb % DSB;
                const uint8_t* blk = src + ((size_t)row * nb + b) * T::BLOCK_BYTES;
                uint32_t w[T::NW] = {}; uint32_t e = 0; uint8_t scb = 0;
                T::repack_sb(blk, ib, w, e, scb);
                memcpy(C + (i * R + r) * T::NW * 4, w, T::NW * 4);
                if (T::NE) memcpy(C + L::offE(n) + (i * R + r) * T::NE, &e, T::NE);
                if (T::HAS_SC && ib % 2 == 0) C[L::offSC(n) + (i / 2) * R + r] = scb;
                if (ib == 0) { uint16_t dh[T::ND]; T::get_d(blk, dh); memcpy(C + L::offD(n) + ((i / DSB) * R + r) * 2 * T::ND, dh, 2 * T::ND); }
            }
        }
    }
}

// ---- activation prep: fp32 -> fp16 with one power-of-two scale per column ----
// emax: scale so that |x| < 2^emax.  asum (optional): per-8 sums of the fp16 values, as fp32, [col][K/8]
static __global__ void prep_act(const float* __restrict__ x, __half* __restrict__ xh, float* __restrict__ xsg, int K, int emax = 0,
                         float* __restrict__ asum = nullptr) {
    __shared__ float red[32];
    const int col = blockIdx.x;
    float m = 0.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) m = fmaxf(m, fabsf(x[(size_t)col * K + k]));
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    m = red[0];
    int e = 0; frexpf(m, &e);
    const float scale = m > 0.f ? ldexpf(1.f, emax - e) : 1.f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) xh[(size_t)col * K + k] = __float2half_rn(x[(size_t)col * K + k] * scale);
    if (threadIdx.x == 0) xsg[col] = 1.f / scale;
    if (asum) {
        __syncthreads();
        for (int s = threadIdx.x; s < K / 8; s += blockDim.x) {
            float t = 0.f;
            for (int j = 0; j < 8; j++) t += __half2float(xh[(size_t)col * K + s * 8 + j]);
            asum[(size_t)col * (K / 8) + s] = t;
        }
    }
}

template <class T, int R>
struct Frag { uint32_t w[R][T::NW]; typename EType<T>::type e[R]; uint8_t scb[R]; __half d[R][T::ND]; };

template <class T, int R> struct LaneOff {
    int oW, oE, oS, oD, oEl, oSl, oDl;
    __device__ LaneOff(int lane, int nlast) {
        typedef Layout<T, R> L;
        oW = lane * R * T::NW * 4;
        oE = L::offE(32) + lane * R * T::NE;  oEl = L::offE(nlast) + lane * R * T::NE;
        oS = L::offSC(32) + (lane >> 1) * R;  oSl = L::offSC(nlast) + (lane >> 1) * R;
        oD = L::offD(32) + (lane / L::DSB) * R * 2 * T::ND; oDl = L::offD(nlast) + (lane / L::DSB) * R * 2 * T::ND;
    }
};

template <class T, int R>
__device__ __forceinline__ void load_frag(Frag<T, R>& f, const uint8_t* __restrict__ C, const LaneOff<T, R>& o, bool last) {
    constexpr int WB = R * T::NW * 4;
    static_assert(WB % 8 == 0, "W per lane must be a multiple of 8 bytes");
    if constexpr (WB % 16 == 0) {
#pragma unroll
        for (int k = 0; k < WB / 16; k++) *((uint4*)&f.w[0][0] + k) = __ldg((const uint4*)(C + o.oW) + k);
    } else {
#pragma unroll
        for (int k = 0; k < WB / 8; k++) *((uint2*)&f.w[0][0] + k) = __ldg((const uint2*)(C + o.oW) + k);
    }
    typedef typename VecB<R>::T TR; typedef typename VecB<2 * R * T::ND>::T T2R;
    if constexpr (T::NE != 0) {
        typedef typename VecB<R * T::NE>::T TE;
        *(TE*)f.e = __ldg((const TE*)(C + (last ? o.oEl : o.oE)));
    }
    if constexpr (T::HAS_SC) *(TR*)f.scb = __ldg((const TR*)(C + (last ? o.oSl : o.oS)));
    *(T2R*)f.d = __ldg((const T2R*)(C + (last ? o.oDl : o.oD)));
}

template <class T>
__device__ __forceinline__ void load_tables(uint4* s_grid, float* s_scf, const uint4* grid_g, const float* scf_g, int nthreads) {
    for (int i = threadIdx.x; i < T::GRID_BYTES / 16; i += nthreads) s_grid[i] = grid_g[i];
    for (int i = threadIdx.x; i < T::NSCF; i += nthreads) s_scf[i] = scf_g[i];
}

// R rows x one sub-block x NC columns, k-outer / row-inner. act(j, c) -> uint32 half2 word j (0..15) of column c;
// as(s, c) -> activation sum of scale segment s (only used if T::NEED_ASUM).
// per-8 sums of one sub-block (float4) -> sum of segment s when the sub-block has NSUB segments
template <int NSUB> __device__ __forceinline__ float seg_sum(const float4& v, int s) {
    if (NSUB == 1) return (v.x + v.y) + (v.z + v.w);
    if (NSUB == 2) return s ? v.z + v.w : v.x + v.y;
    return s == 0 ? v.x : s == 1 ? v.y : s == 2 ? v.z : v.w;
}
#ifndef PG_ROWPASS
#define PG_ROWPASS 0      // rows per pass in tile_dot for NC >= 4 (0 = all R rows in one pass)
#endif
template <class T, int R, int NC, class Act, class ASum>
__device__ __forceinline__ void tile_dot(Frag<T, R>& f, int sb, const float* s_scf, const char* s_grid, Act act, ASum as, float (&acc)[R][NC]) {
    constexpr int GPS = T::NGRP / T::NSUB;               // groups per scale segment
    // rows are processed RP at a time: fewer live accumulators (registers -> occupancy) at the cost of re-reading activations
    constexpr int RP = (NC >= 4 && PG_ROWPASS > 0) ? PG_ROWPASS : R;
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += RP) {
        float fs[RP][T::NSUB], fm[RP][T::NSUB];
#pragma unroll
        for (int rr = 0; rr < RP; rr++)
            T::prep(s_scf, f.w[r0 + rr], (uint32_t)f.e[r0 + rr], (uint32_t)f.scb[r0 + rr], sb, f.d[r0 + rr], fs[rr], fm[rr]);
        __half2 hacc[RP][T::NSUB][NC];
#pragma unroll
        for (int rr = 0; rr < RP; rr++)
#pragma unroll
            for (int s = 0; s < T::NSUB; s++)
#pragma unroll
                for (int c = 0; c < NC; c++) hacc[rr][s][c] = __float2half2_rn(0.f);
#pragma unroll
        for (int k = 0; k < T::NGRP; k++) {
            uint32_t av[NC][T::GW];
#pragma unroll
            for (int c = 0; c < NC; c++)
#pragma unroll
                for (int j = 0; j < T::GW; j++) av[c][j] = act(k * T::GW + j, c);
#pragma unroll
            for (int rr = 0; rr < RP; rr++) {
                uint32_t o[T::GW];
                T::fetch(k, f.w[r0 + rr], (uint32_t)f.e[r0 + rr], s_grid, o);
#pragma unroll
                for (int c = 0; c < NC; c++)
#pragma unroll
                    for (int j = 0; j < T::GW; j++)
                        hacc[rr][k / GPS][c] = __hfma2(*(const __half2*)&o[j], *(const __half2*)&av[c][j], hacc[rr][k / GPS][c]);
            }
        }
#pragma unroll
        for (int c = 0; c < NC; c++)
#pragma unroll
            for (int s = 0; s < T::NSUB; s++) {
                float a_s = 0.f;
                // activation sums are always taken from the 2^14-scaled copy; rescale to this type's activation scale
                if constexpr (T::NEED_ASUM) a_s = as(s, c) * (T::ACT_EXP == 14 ? 1.f : 1.f / 16384.f);
#pragma unroll
                for (int rr = 0; rr < RP; rr++) {
                    acc[r0 + rr][c] = fmaf(__half2float(__hadd(__low2half(hacc[rr][s][c]), __high2half(hacc[rr][s][c]))), fs[rr][s], acc[r0 + rr][c]);
                    if constexpr (T::NEED_ASUM) acc[r0 + rr][c] = fmaf(-fm[rr][s], a_s, acc[r0 + rr][c]);
                }
            }
    }
}

// ---- kernel 1: single column. Warp per (row group, K split), lane per sub-block, weights + activations one chunk
// ahead. With ksplit > 1, split s covers a contiguous range of chunks and writes y[s*N + row] (partial sums, summed by
// the consumer) — for short matrices (small N) that would otherwise leave most SMs idle. ----
template <class T, int R, int BT>
__global__ void __launch_bounds__(BT) gemv1(const uint8_t* __restrict__ Wt, const __half* __restrict__ xh, const float* __restrict__ xsg,
        const uint4* __restrict__ grid_g, const float* __restrict__ scf_g, const float* __restrict__ asum, float* __restrict__ y,
        int K, int N, int ksplit = 1, float* __restrict__ y2 = nullptr,     // y2: optional mirror (e.g. a peer GPU's inbox)
        const uint8_t* __restrict__ pf = nullptr, int pf_bytes = 0) {      // pf: next matrix, prefetched into L2 by finished warps
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    __syncthreads();
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), wstride = gridDim.x * (BT / 32);
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const int cps = (nchunks + ksplit - 1) / ksplit, nwi = ngroups * ksplit;
    const size_t gbytes = L::group_bytes(nsb);
    const int CB = L::chunk_bytes(32);
    const LaneOff<T, R> o(lane, nlast);
    struct F { Frag<T, R> f; uint4 a[4]; float4 as; };
    auto load = [&](F& f, int g, int t) {
        const uint4* p = (const uint4*)(xh + (t * 32 + lane) * 32);
#pragma unroll
        for (int i = 0; i < 4; i++) f.a[i] = __ldg(p + i);
        if constexpr (T::NEED_ASUM) f.as = __ldg((const float4*)(asum + (t * 32 + lane) * 4));
        load_frag<T, R>(f.f, Wt + L::chunk_off(g, t, ngroups, nsb), o, t == nchunks - 1);
    };
    // work item wi = g * ksplit + s covers chunks [s*cps, min(nchunks, (s+1)*cps)); the divisions happen only when
    // a warp moves to its next work item
    struct WI { int wi, g, s, tb, te; };
    auto make = [&](int wi) {
        WI w; w.wi = wi;
        for (;;) {
            if (wi >= nwi) { w.wi = nwi; return w; }
            w.g = ksplit == 1 ? wi : wi / ksplit; w.s = wi - w.g * ksplit;
            w.tb = w.s * cps; w.te = min(nchunks, w.tb + cps);
            if (w.tb < w.te) { w.wi = wi; return w; }
            wi += wstride;
        }
    };
    float acc[R][1];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r][0] = 0.f;
    WI c = make(warp);
    if (c.wi >= nwi) { l2_prefetch(pf, pf_bytes, warp * 32 + lane, gridDim.x * BT); return; }
    int t = c.tb;
#ifdef PG_PF2
    {
    // weights two chunks ahead, activations one ahead: the next-but-one chunk's DRAM latency overlaps two computes
    struct Pos { WI w; int t; };
    auto adv = [&](const Pos& p) { Pos q = p; q.t = p.t + 1; if (q.t >= p.w.te) { q.w = make(p.w.wi + wstride); q.t = q.w.tb; } return q; };
    auto okp = [&](const Pos& p) { return p.w.wi < nwi && p.t * 32 + lane < nsb; };
    auto loadA = [&](F& f, int t_) {
        const uint4* p = (const uint4*)(xh + (t_ * 32 + lane) * 32);
#pragma unroll
        for (int i = 0; i < 4; i++) f.a[i] = __ldg(p + i);
        if constexpr (T::NEED_ASUM) f.as = __ldg((const float4*)(asum + (t_ * 32 + lane) * 4));
    };
    auto loadW = [&](Frag<T, R>& fr, const Pos& p) { load_frag<T, R>(fr, Wt + L::chunk_off(p.w.g, p.t, ngroups, nsb), o, p.t == nchunks - 1); };
    Pos p0{c, t}, p1 = adv(p0);
    F cur; Frag<T, R> w1, w2;
    if (okp(p0)) { loadA(cur, p0.t); loadW(cur.f, p0); }
    if (okp(p1)) loadW(w1, p1);
    while (p0.w.wi < nwi) {
        const Pos p2 = adv(p1);
        if (okp(p2)) loadW(w2, p2);
        F nxt; if (okp(p1)) loadA(nxt, p1.t);
        const int sb = p0.t * 32 + lane;
        if (sb < nsb) {
            auto act = [&](int j, int) { return ((const uint32_t*)cur.a)[j]; };
            auto as = [&](int s, int) { return seg_sum<T::NSUB>(cur.as, s); };
            tile_dot<T, R, 1>(cur.f, sb, s_scf, (const char*)s_grid, act, as, acc);
        }
        if (p1.w.wi != p0.w.wi) {
            const float xs = __ldg(xsg);
#pragma unroll
            for (int r = 0; r < R; r++) {
                float v = acc[r][0];
                for (int sh = 16; sh; sh >>= 1) v += __shfl_xor_sync(0xffffffff, v, sh);
                if (lane == 0) { y[(size_t)p0.w.s * N + p0.w.g * R + r] = v * xs; if (y2) y2[(size_t)p0.w.s * N + p0.w.g * R + r] = v * xs; }
                acc[r][0] = 0.f;
            }
        }
        cur.a[0] = nxt.a[0]; cur.a[1] = nxt.a[1]; cur.a[2] = nxt.a[2]; cur.a[3] = nxt.a[3]; cur.as = nxt.as;
        cur.f = w1; w1 = w2; p0 = p1; p1 = p2;
    }
    return;
    }
#endif
    F cur, nxt;
    if (t * 32 + lane < nsb) load(cur, c.g, t);
    while (c.wi < nwi) {
        WI n2 = c; int t2 = t + 1;
        if (t2 >= c.te) { n2 = make(c.wi + wstride); t2 = n2.tb; }
        if (n2.wi < nwi && t2 * 32 + lane < nsb) load(nxt, n2.g, t2);
        const int sb = t * 32 + lane;
        if (sb < nsb) {
            auto act = [&](int j, int) { return ((const uint32_t*)cur.a)[j]; };
            auto as = [&](int s, int) { return seg_sum<T::NSUB>(cur.as, s); };
            tile_dot<T, R, 1>(cur.f, sb, s_scf, (const char*)s_grid, act, as, acc);
        }
        if (n2.wi != c.wi) {
            const float xs = __ldg(xsg);
#pragma unroll
            for (int r = 0; r < R; r++) {
                float v = acc[r][0];
                for (int sh = 16; sh; sh >>= 1) v += __shfl_xor_sync(0xffffffff, v, sh);
                if (lane == 0) { y[(size_t)c.s * N + c.g * R + r] = v * xs; if (y2) y2[(size_t)c.s * N + c.g * R + r] = v * xs; }
                acc[r][0] = 0.f;
            }
        }
        cur = nxt; c = n2; t = t2;
    }
    l2_prefetch(pf, pf_bytes, warp * 32 + lane, gridDim.x * BT);
}

// ---- kernel N: NC columns. The BT/32 warps of a block walk the same chunks in lockstep; each chunk's activations are
// staged once per block in shared memory ([buf][c][word-pair][lane] uint2). ----
#ifndef PG_GN_MINB
#define PG_GN_MINB 1
#endif
template <class T, int R, int NC, int BT>
__global__ void __launch_bounds__(BT, (NC >= 4 ? PG_GN_MINB : 1)) gemvn(const uint8_t* __restrict__ Wt, const __half* __restrict__ xh, const float* __restrict__ xsg,
        const uint4* __restrict__ grid_g, const float* __restrict__ scf_g, const float* __restrict__ asum, float* __restrict__ y, int K, int N, int nout) {   // columns >= nout are padding: computed, never stored (the memory behind the last real column may belong to someone else)
    constexpr int WB = BT / 32;
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint2 s_act[2][NC][8][32];
    __shared__ float4 s_as[2][NC][T::NEED_ASUM ? 32 : 1];
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const int ngb = (ngroups + WB - 1) / WB;
    const size_t gbytes = L::group_bytes(nsb);
    const int CB = L::chunk_bytes(32);
    const LaneOff<T, R> o(lane, nlast);

    constexpr int NU = (NC * 128 + BT - 1) / BT;
    uint4 ra[NU]; float4 rs = make_float4(0.f, 0.f, 0.f, 0.f);
    auto act_ld = [&](int t) {
        if constexpr (T::NEED_ASUM) if (threadIdx.x < NC * 32) {
            const int c = threadIdx.x >> 5, sb = t * 32 + (threadIdx.x & 31);
            if (sb < nsb) rs = __ldg((const float4*)(asum + (size_t)c * (K / 8) + sb * 4));
        }
#pragma unroll
        for (int k = 0; k < NU; k++) {
            const int q = threadIdx.x + k * BT;
            if (q < NC * 128) {
                const int c = q >> 7, u = q & 127, sb = t * 32 + (u >> 2);
                if (sb < nsb) ra[k] = __ldg((const uint4*)(xh + (size_t)c * K + sb * 32) + (u & 3));
            }
        }
    };
    auto act_st = [&](int buf) {
        if constexpr (T::NEED_ASUM) if (threadIdx.x < NC * 32) s_as[buf][threadIdx.x >> 5][threadIdx.x & 31] = rs;
#pragma unroll
        for (int k = 0; k < NU; k++) {
            const int q = threadIdx.x + k * BT;
            if (q < NC * 128) {
                const int c = q >> 7, u = q & 127, l = u >> 2, i = u & 3;
                s_act[buf][c][2 * i][l]     = make_uint2(ra[k].x, ra[k].y);
                s_act[buf][c][2 * i + 1][l] = make_uint2(ra[k].z, ra[k].w);
            }
        }
    };
    auto compute = [&](Frag<T, R>& f, int buf, int sb, float (&acc)[R][NC]) {
        auto act = [&](int j, int c) { const uint2 v = s_act[buf][c][j >> 1][lane]; return (j & 1) ? v.y : v.x; };
        auto as = [&](int s, int c) { return seg_sum<T::NSUB>(s_as[buf][c][T::NEED_ASUM ? lane : 0], s); };
        tile_dot<T, R, NC>(f, sb, s_scf, (const char*)s_grid, act, as, acc);
    };

    for (int gb = blockIdx.x; gb < ngb; gb += gridDim.x) {
        const int g = gb * WB + wib;
        const bool valid = g < ngroups;
        auto G = [&](int t) { return Wt + L::chunk_off(g, t, ngroups, nsb); };
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
        Frag<T, R> A, B;
        __syncthreads();
        act_ld(0); act_st(0);
        if (valid && lane < nsb) load_frag<T, R>(A, G(0), o, nchunks == 1);
        __syncthreads();
        for (int t = 0; t < nchunks; t += 2) {
            {
                const bool more = t + 1 < nchunks;
                if (more) { act_ld(t + 1); if (valid && (t + 1) * 32 + lane < nsb) load_frag<T, R>(B, G(t + 1), o, t + 1 == nchunks - 1); }
                if (valid && t * 32 + lane < nsb) compute(A, t & 1, t * 32 + lane, acc);
                if (more) act_st((t + 1) & 1);
                __syncthreads();
                if (!more) break;
            }
            {
                const int u = t + 1;
                const bool more = u + 1 < nchunks;
                if (more) { act_ld(u + 1); if (valid && (u + 1) * 32 + lane < nsb) load_frag<T, R>(A, G(u + 1), o, u + 1 == nchunks - 1); }
                if (valid && u * 32 + lane < nsb) compute(B, u & 1, u * 32 + lane, acc);
                if (more) act_st((u + 1) & 1);
                __syncthreads();
            }
        }
        if (valid) {
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float v = acc[r][c];
                    for (int s = 16; s; s >>= 1) v += __shfl_xor_sync(0xffffffff, v, s);
                    if (lane == 0 && c < nout) y[(size_t)c * N + g * R + r] = v * __ldg(xsg + c);
                }
        }
    }
}


// ---- kernel 3: many columns (NC = 8..16 tokens). Warp per row group, lane per sub-block (as gemvn), but the lane
// dequantizes its R rows x 32 weights into registers once per chunk and then loops over the columns, reading each
// column's 32 activations from shared memory (layout [c][q][lane] uint4: conflict-free 16 B loads). Accumulators:
// R x NC fp32 per lane (fp16 only inside one scale segment, as everywhere). Activations single-buffered. ----
template <class T, int R, int NC, int BT>
__global__ void __launch_bounds__(BT) gemvc(const uint8_t* __restrict__ Wt, const __half* __restrict__ xh, const float* __restrict__ xsg,
        const uint4* __restrict__ grid_g, const float* __restrict__ scf_g, const float* __restrict__ asum, float* __restrict__ y, int K, int N,
        int ncol = NC) {     // columns actually present (<= NC): the others read zeros and are not written
    constexpr int WB = BT / 32, GPS = T::NGRP / T::NSUB, NWV = T::NGRP * T::GW;     // NWV = 16 half2 words per row
    static_assert(NWV == 16, "32 weights per sub-block");
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint4 s_act[NC][4][32];
    __shared__ float4 s_as[NC][T::NEED_ASUM ? 32 : 1];
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const int ngb = (ngroups + WB - 1) / WB;
    const LaneOff<T, R> o(lane, nlast);
    for (int gb = blockIdx.x; gb < ngb; gb += gridDim.x) {
        const int g = gb * WB + wib;
        const bool valid = g < ngroups;
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
        Frag<T, R> F;
        if (valid && lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, 0, ngroups, nsb), o, nchunks == 1);
        for (int t = 0; t < nchunks; t++) {
            __syncthreads();                                   // previous chunk's activations no longer read
            for (int i = threadIdx.x; i < NC * 128; i += BT) {
                const int c = i >> 7, q = (i >> 5) & 3, l = i & 31, sb = t * 32 + l;
                s_act[c][q][l] = sb < nsb && c < ncol ? __ldg((const uint4*)(xh + (size_t)c * K + sb * 32) + q) : make_uint4(0, 0, 0, 0);
            }
            if constexpr (T::NEED_ASUM)
                for (int i = threadIdx.x; i < NC * 32; i += BT) {
                    const int c = i >> 5, l = i & 31, sb = t * 32 + l;
                    s_as[c][l] = sb < nsb && c < ncol ? __ldg((const float4*)(asum + (size_t)c * (K / 8) + sb * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
            __syncthreads();
            const int sb = t * 32 + lane;
            if (!valid || sb >= nsb) continue;
            Frag<T, R> cur = F;
            if (t + 1 < nchunks && (t + 1) * 32 + lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, t + 1, ngroups, nsb), o, t + 1 == nchunks - 1);
            // dequantize: R rows x 16 half2 words, scale fs / offset fm per segment
            uint32_t wv[R][NWV];
            float fs[R][T::NSUB], fm[R][T::NSUB];
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) fm[r][s2] = 0.f;
                T::prep(s_scf, cur.w[r], (uint32_t)cur.e[r], (uint32_t)cur.scb[r], sb, cur.d[r], fs[r], fm[r]);
#pragma unroll
                for (int k = 0; k < T::NGRP; k++) {
                    uint32_t ov[T::GW];
                    T::fetch(k, cur.w[r], (uint32_t)cur.e[r], (const char*)s_grid, ov);
#pragma unroll
                    for (int j = 0; j < T::GW; j++) wv[r][k * T::GW + j] = ov[j];
                }
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                uint32_t xv[16];
#pragma unroll
                for (int q = 0; q < 4; q++) *(uint4*)&xv[4 * q] = s_act[c][q][lane];
                float4 as4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if constexpr (T::NEED_ASUM) as4 = s_as[c][lane];
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) {
                    const float a_s = T::NEED_ASUM ? seg_sum<T::NSUB>(as4, s2) * (T::ACT_EXP == 14 ? 1.f : 1.f / 16384.f) : 0.f;
                    // rows inner: R independent fp16 chains in flight (two per row: even / odd words)
                    __half2 h[R][2];
#pragma unroll
                    for (int r = 0; r < R; r++) { h[r][0] = __float2half2_rn(0.f); h[r][1] = __float2half2_rn(0.f); }
#pragma unroll
                    for (int j = s2 * GPS * T::GW; j < (s2 + 1) * GPS * T::GW; j++)
#pragma unroll
                        for (int r = 0; r < R; r++) h[r][j & 1] = __hfma2(*(const __half2*)&wv[r][j], *(const __half2*)&xv[j], h[r][j & 1]);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const float2 f = __half22float2(__hadd2(h[r][0], h[r][1]));
                        acc[r][c] = fmaf(f.x + f.y, fs[r][s2], acc[r][c]);
                        if constexpr (T::NEED_ASUM) acc[r][c] = fmaf(-fm[r][s2], a_s, acc[r][c]);
                    }
                }
            }
        }
        if (valid) {
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float v = acc[r][c];
                    for (int s2 = 16; s2; s2 >>= 1) v += __shfl_xor_sync(0xffffffff, v, s2);
                    if (lane == 0 && c < ncol) y[(size_t)c * N + g * R + r] = v * __ldg(xsg + c);
                }
        }
    }
}
template <class T, int R, int NC, int BT>
__global__ void __launch_bounds__(BT) gemvc2(const uint8_t* __restrict__ Wt, const __half* __restrict__ xh, const float* __restrict__ xsg,
        const uint4* __restrict__ grid_g, const float* __restrict__ scf_g, const float* __restrict__ asum, float* __restrict__ y, int K, int N,
        int ncol = NC) {     // columns actually present (<= NC): the others read zeros and are not written
    constexpr int WB = BT / 32, GPS = T::NGRP / T::NSUB, NWV = T::NGRP * T::GW;     // NWV = 16 half2 words per row
    static_assert(NWV == 16, "32 weights per sub-block");
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint4 s_act[2][NC][4][32];
    __shared__ float4 s_as[2][NC][T::NEED_ASUM ? 32 : 1];
    constexpr int NU = NC * 128 / BT, NA = (NC * 32 + BT - 1) / BT;      // uint4 / float4 per thread per chunk
    static_assert(NC * 128 % BT == 0, "tile");
    uint4 ra[NU]; float4 rs[NA];
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const int ngb = (ngroups + WB - 1) / WB;
    const LaneOff<T, R> o(lane, nlast);
    auto act_ld = [&](int t) {
#pragma unroll
        for (int u = 0; u < NU; u++) {
            const int i = threadIdx.x + u * BT, c = i >> 7, q = (i >> 5) & 3, l = i & 31, sb = t * 32 + l;
            ra[u] = sb < nsb && c < ncol ? __ldg((const uint4*)(xh + (size_t)c * K + sb * 32) + q) : make_uint4(0, 0, 0, 0);
        }
        if constexpr (T::NEED_ASUM) {
            for (int u = 0; u < NA; u++) {
                const int i = threadIdx.x + u * BT, c = i >> 5, l = i & 31, sb = t * 32 + l;
                if (i < NC * 32) rs[u] = sb < nsb && c < ncol ? __ldg((const float4*)(asum + (size_t)c * (K / 8) + sb * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    auto act_st = [&](int b) {
#pragma unroll
        for (int u = 0; u < NU; u++) { const int i = threadIdx.x + u * BT; s_act[b][i >> 7][(i >> 5) & 3][i & 31] = ra[u]; }
        if constexpr (T::NEED_ASUM) {
            for (int u = 0; u < NA; u++) { const int i = threadIdx.x + u * BT; if (i < NC * 32) s_as[b][i >> 5][i & 31] = rs[u]; }
        }
    };
    for (int gb = blockIdx.x; gb < ngb; gb += gridDim.x) {
        const int g = gb * WB + wib;
        const bool valid = g < ngroups;
        float acc[R][NC];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
        Frag<T, R> F;
        if (valid && lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, 0, ngroups, nsb), o, nchunks == 1);
        __syncthreads();
        act_ld(0); act_st(0);
        __syncthreads();
        for (int t = 0; t < nchunks; t++) {
            const int buf = t & 1;
            if (t + 1 < nchunks) act_ld(t + 1);
            const int sb = t * 32 + lane;
            if (valid && sb < nsb) {
            Frag<T, R> cur = F;
            if (t + 1 < nchunks && (t + 1) * 32 + lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, t + 1, ngroups, nsb), o, t + 1 == nchunks - 1);
            // dequantize: R rows x 16 half2 words, scale fs / offset fm per segment
            uint32_t wv[R][NWV];
            float fs[R][T::NSUB], fm[R][T::NSUB];
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) fm[r][s2] = 0.f;
                T::prep(s_scf, cur.w[r], (uint32_t)cur.e[r], (uint32_t)cur.scb[r], sb, cur.d[r], fs[r], fm[r]);
#pragma unroll
                for (int k = 0; k < T::NGRP; k++) {
                    uint32_t ov[T::GW];
                    T::fetch(k, cur.w[r], (uint32_t)cur.e[r], (const char*)s_grid, ov);
#pragma unroll
                    for (int j = 0; j < T::GW; j++) wv[r][k * T::GW + j] = ov[j];
                }
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                uint32_t xv[16];
#pragma unroll
                for (int q = 0; q < 4; q++) *(uint4*)&xv[4 * q] = s_act[buf][c][q][lane];
                float4 as4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if constexpr (T::NEED_ASUM) as4 = s_as[buf][c][lane];
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) {
                    const float a_s = T::NEED_ASUM ? seg_sum<T::NSUB>(as4, s2) * (T::ACT_EXP == 14 ? 1.f : 1.f / 16384.f) : 0.f;
                    // rows inner: R independent fp16 chains in flight (two per row: even / odd words)
                    __half2 h[R][2];
#pragma unroll
                    for (int r = 0; r < R; r++) { h[r][0] = __float2half2_rn(0.f); h[r][1] = __float2half2_rn(0.f); }
#pragma unroll
                    for (int j = s2 * GPS * T::GW; j < (s2 + 1) * GPS * T::GW; j++)
#pragma unroll
                        for (int r = 0; r < R; r++) h[r][j & 1] = __hfma2(*(const __half2*)&wv[r][j], *(const __half2*)&xv[j], h[r][j & 1]);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        const float2 f = __half22float2(__hadd2(h[r][0], h[r][1]));
                        acc[r][c] = fmaf(f.x + f.y, fs[r][s2], acc[r][c]);
                        if constexpr (T::NEED_ASUM) acc[r][c] = fmaf(-fm[r][s2], a_s, acc[r][c]);
                    }
                }
            }
            }
            if (t + 1 < nchunks) act_st(buf ^ 1);
            __syncthreads();
        }
        if (valid) {
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    float v = acc[r][c];
                    for (int s2 = 16; s2; s2 >>= 1) v += __shfl_xor_sync(0xffffffff, v, s2);
                    if (lane == 0 && c < ncol) y[(size_t)c * N + g * R + r] = v * __ldg(xsg + c);
                }
        }
    }
}

// ---- kernel 4: many columns, weights fully dequantized to fp16 in registers (w = value * fs - fm, as dequant16), dot
// products accumulated in fp16 per lane across its chunks (<= K/64 products per half lane: 104 for K = 6656, 156 for
// 9984 — shorter fp16 sums than the cuBLAS prefill path's 512) and converted to fp32 once at the end. Activations: the
// |x| < 1 copy (xh0 / xs0) for every type, no activation sums needed. ----
template <class T, int R, int NC, int BT>
__global__ void __launch_bounds__(BT) gemvd(const uint8_t* __restrict__ Wt, const __half* __restrict__ xh, const float* __restrict__ xsg,
        const uint4* __restrict__ grid_g, const float* __restrict__ scf_g, float* __restrict__ y, int K, int N, int ncol = NC) {
    constexpr int WB = BT / 32, GPS = T::NGRP / T::NSUB, NWV = T::NGRP * T::GW;
    static_assert(NWV == 16, "32 weights per sub-block");
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint4 s_act[NC][4][32];
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const int ngb = (ngroups + WB - 1) / WB;
    const LaneOff<T, R> o(lane, nlast);
    for (int gb = blockIdx.x; gb < ngb; gb += gridDim.x) {
        const int g = gb * WB + wib;
        const bool valid = g < ngroups;
        __half2 hacc[R][NC];
#pragma unroll
        for (int r = 0; r < R; r++)
#pragma unroll
            for (int c = 0; c < NC; c++) hacc[r][c] = __float2half2_rn(0.f);
        Frag<T, R> F;
        if (valid && lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, 0, ngroups, nsb), o, nchunks == 1);
        for (int t = 0; t < nchunks; t++) {
            __syncthreads();
            for (int i = threadIdx.x; i < NC * 128; i += BT) {
                const int c = i >> 7, q = (i >> 5) & 3, l = i & 31, sb = t * 32 + l;
                s_act[c][q][l] = sb < nsb && c < ncol ? __ldg((const uint4*)(xh + (size_t)c * K + sb * 32) + q) : make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
            const int sb = t * 32 + lane;
            if (!valid || sb >= nsb) continue;
            Frag<T, R> cur = F;
            if (t + 1 < nchunks && (t + 1) * 32 + lane < nsb) load_frag<T, R>(F, Wt + L::chunk_off(g, t + 1, ngroups, nsb), o, t + 1 == nchunks - 1);
            __half2 wv[R][NWV];
#pragma unroll
            for (int r = 0; r < R; r++) {
                float fs[T::NSUB], fm[T::NSUB];
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) fm[s2] = 0.f;
                T::prep(s_scf, cur.w[r], (uint32_t)cur.e[r], (uint32_t)cur.scb[r], sb, cur.d[r], fs, fm);
                __half2 hs[T::NSUB], hm[T::NSUB];
#pragma unroll
                for (int s2 = 0; s2 < T::NSUB; s2++) {
                    hs[s2] = __float2half2_rn(T::ACT_EXP == 14 ? fs[s2] * (1.f / 16777216.f) : fs[s2]);
                    hm[s2] = __float2half2_rn(-fm[s2]);
                }
#pragma unroll
                for (int k = 0; k < T::NGRP; k++) {
                    uint32_t ov[T::GW];
                    T::fetch(k, cur.w[r], (uint32_t)cur.e[r], (const char*)s_grid, ov);
#pragma unroll
                    for (int j = 0; j < T::GW; j++) {
                        __half2 v = *(const __half2*)&ov[j];
                        if constexpr (T::ACT_EXP == 14) { const __half2 k12 = __float2half2_rn(4096.f); v = __hmul2(__hmul2(v, k12), k12); }
                        wv[r][k * T::GW + j] = __hfma2(v, hs[k / GPS], hm[k / GPS]);
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < NC; c++) {
                __half2 xv[16];
#pragma unroll
                for (int q = 0; q < 4; q++) *(uint4*)&xv[4 * q] = s_act[c][q][lane];
#pragma unroll
                for (int j = 0; j < 16; j++)
#pragma unroll
                    for (int r = 0; r < R; r++) hacc[r][c] = __hfma2(wv[r][j], xv[j], hacc[r][c]);
            }
        }
        if (valid) {
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int c = 0; c < NC; c++) {
                    const float2 f = __half22float2(hacc[r][c]);
                    float v = f.x + f.y;
                    for (int s2 = 16; s2; s2 >>= 1) v += __shfl_xor_sync(0xffffffff, v, s2);
                    if (lane == 0 && c < ncol) y[(size_t)c * N + g * R + r] = v * __ldg(xsg + c);
                }
        }
    }
}
} // namespace pg

namespace pg {
// ---- dequantize a repacked matrix to fp16 W16[N][K] (row-major), for prefill GEMMs ----
// Every type decodes as  w = value * fs[seg] - fm[seg]  (value = fetched fp16 word half, possibly subnormal; fs/fm from
// prep(): fs includes 2^24 for the subnormal types, fm carries mins / offsets / the IQ1 shift).
template <class T, int R, int BT>
__global__ void __launch_bounds__(BT) dequant16(const uint8_t* __restrict__ Wt, const uint4* __restrict__ grid_g,
        const float* __restrict__ scf_g, __half* __restrict__ W16, int K, int N) {
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint4 s_row[BT / 32][128];        // per warp: one row segment of a chunk (32 sub-blocks x 32 halves)
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    __syncthreads();
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31;
    const int warp = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), wstride = gridDim.x * (BT / 32);
    const int nsb = K / 32, ngroups = N / R, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const LaneOff<T, R> o(lane, nlast);
    constexpr int GPS = T::NGRP / T::NSUB;
    for (int it = warp; it < ngroups * nchunks; it += wstride) {   // warp-uniform loop: lanes past the end only idle
        const int g = it / nchunks, t = it - g * nchunks, sb = t * 32 + lane;
        const bool act = sb < nsb;
        Frag<T, R> f;
        if (act) load_frag<T, R>(f, Wt + L::chunk_off(g, t, ngroups, nsb), o, t == nchunks - 1);
#pragma unroll
        for (int r = 0; r < R; r++) {
            float fs[T::NSUB], fm[T::NSUB];
#pragma unroll
            for (int s = 0; s < T::NSUB; s++) fm[s] = 0.f;
            if (act) T::prep(s_scf, f.w[r], (uint32_t)f.e[r], (uint32_t)f.scb[r], sb, f.d[r], fs, fm);
            // this lane's 32 values -> shared memory, then the warp writes the row segment with coalesced 16 B stores
            __half2* mine = (__half2*)&s_row[threadIdx.x >> 5][lane * 4];
            if (act)
#pragma unroll
            for (int k = 0; k < T::NGRP; k++) {
                uint32_t wv[T::GW];
                T::fetch(k, f.w[r], (uint32_t)f.e[r], (const char*)s_grid, wv);
                const int s = k / GPS;
#pragma unroll
                for (int j = 0; j < T::GW; j++) {
                    const float2 v = __half22float2(*(const __half2*)&wv[j]);
                    mine[k * T::GW + j] = __floats2half2_rn(v.x * fs[s] - fm[s], v.y * fs[s] - fm[s]);
                }
            }
            __syncwarp();
            const int nsbc = min(32, nsb - t * 32);                       // sub-blocks in this chunk
            uint4* dst = (uint4*)(W16 + (size_t)(g * R + r) * K + (size_t)t * 1024);
#pragma unroll
            for (int i = 0; i < 4; i++) { const int j = i * 32 + lane; if (j < nsbc * 4) dst[j] = s_row[threadIdx.x >> 5][j]; }
            __syncwarp();
        }
    }
}
} // namespace pg

namespace pg {
// ---- the same values as dequant16, transposed: W16[K][N] (cuBLAS runs W[K][N] faster, 2x at 32..64 tokens) ----
// Block = 16 warps = 16 row groups (64 rows) x one chunk of 32 sub-blocks. Per phase every lane decodes the next two k of
// its R rows into shared memory; then the block writes 64 k x 64 rows as full 128 B lines (scattered 8 B stores were 8x
// slower). N must be a multiple of 64. Slots are rotated by the lane: without it all lanes would hit one bank.
template <class T, int R, int BT>
__global__ void __launch_bounds__(BT) dequant16t(const uint8_t* __restrict__ Wt, const uint4* __restrict__ grid_g,
        const float* __restrict__ scf_g, __half* __restrict__ W16, int K, int N) {
    static_assert(R == 4 && BT == 512, "dequant16t: 16 warps x 4 rows");
    __shared__ uint4 s_grid[T::GRID_BYTES / 16];
    __shared__ float s_scf[T::NSCF];
    __shared__ uint2 s_t[64 * 16];                                 // [k of this phase][row group, rotated]
    load_tables<T>(s_grid, s_scf, grid_g, scf_g, BT);
    __syncthreads();
    typedef Layout<T, R> L;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int nsb = K / 32, ngroups = N / R, nG = ngroups / 16, nchunks = (nsb + 31) / 32, nlast = nsb - (nchunks - 1) * 32;
    const LaneOff<T, R> o(lane, nlast);
    constexpr int GPS = T::NGRP / T::NSUB;
    const int xk = threadIdx.x >> 3, xp = threadIdx.x & 7;         // write phase: this thread's k (of 64) and 16 B part of the line
    for (int it = blockIdx.x; it < nG * nchunks; it += gridDim.x) {
        const int t = it / nG, G = it - t * nG, g = G * 16 + w, sb = t * 32 + lane;
        const bool act = sb < nsb, wact = t * 32 + (xk >> 1) < nsb;
        Frag<T, R> f;
        float fs[R][T::NSUB], fm[R][T::NSUB];
        if (act) {
            load_frag<T, R>(f, Wt + L::chunk_off(g, t, ngroups, nsb), o, t == nchunks - 1);
#pragma unroll
            for (int r = 0; r < R; r++) {
#pragma unroll
                for (int s = 0; s < T::NSUB; s++) fm[r][s] = 0.f;
                T::prep(s_scf, f.w[r], (uint32_t)f.e[r], (uint32_t)f.scb[r], sb, f.d[r], fs[r], fm[r]);
            }
        }
        uint4* dst = (uint4*)(W16 + (size_t)((t * 32 + (xk >> 1)) * 32 + (xk & 1)) * N + G * 64) + xp;
#pragma unroll
        for (int k = 0; k < T::NGRP; k++) {
            uint32_t wv[R][T::GW];
            if (act)
#pragma unroll
                for (int r = 0; r < R; r++) T::fetch(k, f.w[r], (uint32_t)f.e[r], (const char*)s_grid, wv[r]);
            const int s = k / GPS;
#pragma unroll
            for (int j = 0; j < T::GW; j++) {
                if (act) {
                    float2 v[R];
#pragma unroll
                    for (int r = 0; r < R; r++) { v[r] = __half22float2(*(const __half2*)&wv[r][j]); v[r].x = v[r].x * fs[r][s] - fm[r][s]; v[r].y = v[r].y * fs[r][s] - fm[r][s]; }
                    uint2 a, b;
                    ((__half2*)&a)[0] = __floats2half2_rn(v[0].x, v[1].x); ((__half2*)&a)[1] = __floats2half2_rn(v[2].x, v[3].x);
                    ((__half2*)&b)[0] = __floats2half2_rn(v[0].y, v[1].y); ((__half2*)&b)[1] = __floats2half2_rn(v[2].y, v[3].y);
                    const int slot = (w + lane) & 15;
                    s_t[lane * 32 + slot] = a; s_t[lane * 32 + 16 + slot] = b;
                }
                __syncthreads();
                if (wact) {
                    const int r0 = xk * 16, q = 2 * xp + (xk >> 1);
                    const uint2 a = s_t[r0 + (q & 15)], b = s_t[r0 + ((q + 1) & 15)];
                    *(uint4*)((__half*)dst + (size_t)((k * T::GW + j) * 2) * N) = make_uint4(a.x, a.y, b.x, b.y);
                }
                __syncthreads();
            }
        }
    }
}
} // namespace pg
