/* SPDX-License-Identifier: MPL-2.0 */ // gemm.cuh - mode B (sm_61) prefill GEMM on the packed GEMV layout (weights are not stored twice).
// Block = 128 rows x GT (32 or 64) tokens, 4 GT threads. K is walked in steps of 128 weights: every thread decodes one record of 4 rows x 32
// weights to signed bytes in shared memory, then computes a 4 row x 8 token tile. A decoded weight serves GT tokens, an activation
// 128 rows. The integer sums are exact.
// Items {matrix, first token slot, tokens (<= GT), 0}: input row = perm ? perm[slot] : slot, output y[slot * N + row].
#pragma once
#include "types_b.cuh"
#include "pgb.cuh"
namespace pgb {
#define NOUNROLL_G _Pragma("unroll 1")
enum { GR = 128 };
// -DPE_BANK: the 4 words of an activation quad are stored in another order, so that a weight word and its activation word do not come from the same register bank
#ifdef PE_BANK
PGB_D constexpr int px16(int i) { constexpr int q[8] = {1, 2, 0, 3, 4, 7, 5, 6}; return (i & ~7) + q[i & 7]; }
PGB_D constexpr int px8(int i) { return (i & ~3) + ((i + 1) & 3); }
template <bool A16> PGB_D uint4 pquad(uint4 a, int j) { return A16 ? ((j & 1) ? make_uint4(a.x, a.z, a.w, a.y) : make_uint4(a.z, a.x, a.y, a.w)) : make_uint4(a.w, a.x, a.y, a.z); }
#else
PGB_D constexpr int px16(int i) { return i; }
PGB_D constexpr int px8(int i) { return i; }
template <bool A16> PGB_D uint4 pquad(uint4 a, int) { return a; }
#endif
// Batch activations, 64 bytes per 32 values. 16 bit mode: plain int16, multiplied with DP2A (two 16 x 8 bit products per instruction, no hi/lo
// recombination). 8 bit mode: the hi/lo split of act_store, only hi is used.
PGB_D void act_batch(float v, uint4* q, float* s, int sb, int a16) { if (!a16) { act_store(v, q, s, sb); return; } const int l = threadIdx.x & 31; float m = fabsf(v);
#pragma unroll
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    ((int16_t*)(q + (size_t)sb * 4))[l] = (int16_t)__float2int_rn(v * (m > 0.f ? 32639.f / m : 0.f)); if (l == 0) s[sb] = m * (1.f / 32639.f); }
template <class T, bool A16, int GT> __global__ void __launch_bounds__(GT * 4) k_gemm(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int rtiles, const int* __restrict__ perm,
        const uint4* __restrict__ xq, const float* __restrict__ xs, const uint4* __restrict__ tg, float* __restrict__ y, int K, int N, int F, int ks = 1, int kstep = 0, size_t yst = 0) {   // ks > 1 (few tokens): the columns are split over ks blocks of kstep sub-blocks; part p goes to y + p * yst, summed by k_gsum
    typedef Lay<T> L; enum { AW = A16 ? 4 : 2 };
    // ax[part][token][sub-block]: the 32 lanes of a store hit 32 different banks
    __shared__ uint4 st[T::TAB / 16], ws[4 * R * 2 * 32], ax[4 * GT * AW]; __shared__ float4 sc[4 * T::NSUB * 32], mn[T::HAS_MIN ? 4 * T::NSUB * 32 : 1], as[4][GT / 4], am[T::HAS_MIN ? 4 * T::NSUB : 1][GT / 4];
    const int t = threadIdx.x, lane = t & 31, cg = t >> 5; const int kp = blockIdx.x % ks, bx = blockIdx.x / ks, kb = kp * kstep; const int4 it = items[bx / rtiles]; const int g0 = bx % rtiles * (GR / R), NG = N / R, nsb = K >> 5, ng = N / (R * F);
    if (T::TAB > 16) { NOUNROLL_G for (int i = t; i < T::TAB / 16; i += 4 * GT) st[i] = tg[i]; }
    const uint8_t* M = W + stride * it.x; const int B = L::bytes(32), G = g0 + (t >> 2), l = t & 3, c = t >> 2; const bool wok = t < GR && G < NG, xok = c < it.z;
    const size_t xr = xok ? (size_t)(perm ? perm[it.y + c] : it.y + c) * nsb : 0; float acc[R][8];
#pragma unroll
    for (int i = 0; i < R * 8; i++) acc[i >> 3][i & 7] = 0.f;
    // chunk address per step: the last chunk may be partial (nl records, own group stride)
    y += kp * yst; const int ke = ks > 1 ? min(nsb, kb + kstep) : nsb; const int vsb = nsb * F, nch = (vsb + 31) >> 5, nl = vsb - (nch - 1) * 32; int v = G % F * nsb + kb + l; const uint4* xp = xq + (xr + kb + l) * 4; const float* sp = xs + xr + kb + l;
    __syncthreads();
    NOUNROLL_G for (int k0 = kb; k0 < ke; k0 += 4) {
        if (wok && k0 + l >= nsb) {   // K = 1856 = 58 records: the last step has only 2
            NOUNROLL_G for (int r = 0; r < 2 * R; r++) ws[(l * R * 2 + r) * 32 + (t >> 2)] = make_uint4(0, 0, 0, 0);
            NOUNROLL_G for (int j = 0; j < T::NSUB; j++) { sc[(l * T::NSUB + j) * 32 + (t >> 2)] = make_float4(0.f, 0.f, 0.f, 0.f); if (T::HAS_MIN) mn[(l * T::NSUB + j) * 32 + (t >> 2)] = make_float4(0.f, 0.f, 0.f, 0.f); }
        } else if (wok) { Frag<T> f; { const int ch = v >> 5; load<T>(f, M + L::off(G / F, ch, ng, vsb), v & 31, ch == nch - 1 ? nl : 32); }
            float s[R][T::NSUB], m[R];
            
#pragma unroll 1
            for (int r = 0; r < R; r++) { const uint32_t e = T::NE == 1 ? f.e & 0xff : T::NE == 2 ? f.e2.x & 0xffff : T::NE == 4 ? f.e4.x : 0u, q = T::HAS_SC ? f.sc & 0xff : 0; float d[T::ND], fs[T::NSUB], fm[T::NSUB] = {};
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[0][j]);
                T::scale(f.w[0], e, q, v & 31, d, fs, fm); T::prep(f.w[0], e);
#pragma unroll
                for (int h = 0; h < 2; h++) { const uint2 a = T::pair(2 * h, f.w[0], e, (const char*)st), b = T::pair(2 * h + 1, f.w[0], e, (const char*)st); ws[((l * R + r) * 2 + h) * 32 + (t >> 2)] = make_uint4(a.x, a.y, b.x, b.y); }
#pragma unroll
                for (int j = 0; j < T::NSUB; j++) ((float*)&sc[(l * T::NSUB + j) * 32 + (t >> 2)])[r] = fs[j];
                if (T::HAS_MIN) for (int j = 0; j < T::NSUB; j++) ((float*)&mn[(l * T::NSUB + j) * 32 + (t >> 2)])[r] = fm[j];
                next_row<T>(f);
#pragma unroll
                for (int q2 = 0; q2 < R - 1; q2++) for (int j = 0; j < T::ND; j++) f.d[q2][j] = f.d[q2 + 1][j]; }
            v += 4;
        }
        if (xok && k0 + l >= nsb) { NOUNROLL_G for (int j = 0; j < AW; j++) ax[j * 4 * GT + c * 4 + l] = make_uint4(0, 0, 0, 0); ((float*)as[l])[c] = 0.f; if (T::HAS_MIN) NOUNROLL_G for (int j = 0; j < T::NSUB; j++) ((float*)am[l * T::NSUB + j])[c] = 0.f; }
        else if (xok) { int h[T::NSUB] = {};
            const float s = *sp; sp += 4;
#pragma unroll
            for (int j = 0; j < AW; j++) { const uint4 a = xp[j]; ax[j * 4 * GT + c * 4 + l] = pquad<A16>(a, j); if (T::HAS_MIN) { int& hh = h[j * T::NSUB / AW]; if (A16) { hh = __dp2a_lo((int)a.x, 0x0101, hh); hh = __dp2a_lo((int)a.y, 0x0101, hh); hh = __dp2a_lo((int)a.z, 0x0101, hh); hh = __dp2a_lo((int)a.w, 0x0101, hh); } else { hh = __dp4a((int)a.x, 0x01010101, hh); hh = __dp4a((int)a.y, 0x01010101, hh); hh = __dp4a((int)a.z, 0x01010101, hh); hh = __dp4a((int)a.w, 0x01010101, hh); } } }
            ((float*)as[l])[c] = A16 ? s : s * 256.f; if (T::HAS_MIN) for (int j = 0; j < T::NSUB; j++) ((float*)am[l * T::NSUB + j])[c] = (float)h[j] * (A16 ? s : s * 256.f);
            xp += 16;
        }
        __syncthreads();
        if (cg * 8 < it.z) NOUNROLL_G for (int q = 0; q < 4; q++) { uint4 w[R][2];
#pragma unroll
            for (int r = 0; r < R; r++) for (int h = 0; h < 2; h++) w[r][h] = ws[((q * R + r) * 2 + h) * 32 + lane];
            float4 s[T::NSUB];
#pragma unroll
            for (int j = 0; j < T::NSUB; j++) s[j] = sc[(q * T::NSUB + j) * 32 + lane];
            float4 mm[T::NSUB], m0[T::NSUB][2];
            if (T::HAS_MIN) for (int j = 0; j < T::NSUB; j++) { mm[j] = mn[(q * T::NSUB + j) * 32 + lane]; m0[j][0] = am[q * T::NSUB + j][cg * 2]; m0[j][1] = am[q * T::NSUB + j][cg * 2 + 1]; }
            const float4 a0[2] = {as[q][cg * 2], as[q][cg * 2 + 1]};
#pragma unroll
            for (int u = 0; u < 8; u++) { const int o = (cg * 8 + u) * 4 + q; uint4 x[AW]; const float a = ((const float*)a0)[u];
#pragma unroll
                for (int j = 0; j < AW; j++) x[j] = ax[j * 4 * GT + o];
#pragma unroll
                for (int r = 0; r < R; r++) { float v = 0.f;
#pragma unroll
                    for (int j = 0; j < T::NSUB; j++) { int i = 0; const int* X = (const int*)x;
#pragma unroll
                        for (int k = j * 8 / T::NSUB; k < (j + 1) * 8 / T::NSUB; k++) { const int wk = ((const int*)w[r])[k]; if (A16) i = __dp2a_hi(X[px16(2 * k + 1)], wk, __dp2a_lo(X[px16(2 * k)], wk, i)); else i = __dp4a(wk, X[px8(k)], i); }
                        const float z = (float)i;
                        v = j ? fmaf(z, ((const float*)&s[j])[r], v) : z * ((const float*)&s[j])[r]; }
                    acc[r][u] = fmaf(v, a, acc[r][u]);
                    if (T::HAS_MIN) for (int j = 0; j < T::NSUB; j++) acc[r][u] = fmaf(-((const float*)&mm[j])[r], ((const float*)m0[j])[u], acc[r][u]); } } }
        __syncthreads();
    }
    if (g0 + lane < NG) {
#pragma unroll
        for (int u = 0; u < 8; u++) if (cg * 8 + u < it.z) *(float4*)(y + (size_t)(it.y + cg * 8 + u) * N + (g0 + lane) * R) = make_float4(acc[0][u], acc[1][u], acc[2][u], acc[3][u]); }
}
// y[i] = sum of the ks parts
__global__ void k_gsum(const float* __restrict__ p, int ks, size_t yst, size_t n, float* __restrict__ y) {
    NOUNROLL_G for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { float v = 0.f; NOUNROLL_G for (int k = 0; k < ks; k++) v += p[k * yst + i]; y[i] = v; } }
} // namespace pgb
// k_gemvx (Cascade, prompt path, experts with few tokens): GEMV-style expert product for short prompt batches (16-bit activations as in the GEMM, DP2A): a warp takes one row group of one
// expert, lane = record (32 weights), the weights are decoded once into registers and multiplied with all columns (tokens) of the item.
// Integer sums per record as in k_gemm; the float sums run per lane and are added across lanes at the end (other order than k_gemm).
namespace pgb {
template <class T, int CG> __global__ void __launch_bounds__(128) k_gemvx(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int nit, const int* __restrict__ perm, const uint4* __restrict__ xq, const float* __restrict__ xs,
        const uint4* __restrict__ tg, float* __restrict__ y, int K, int N) {
    static_assert(T::NSUB == 1 && !T::HAS_MIN, "k_gemvx: one scale per record, no minimum");
    typedef Lay<T> L; enum { NC = 4 * CG }; __shared__ uint4 st[T::TAB / 16]; if (T::TAB > 16) {
#pragma unroll 1
        for (int i = threadIdx.x; i < T::TAB / 16; i += 128) st[i] = tg[i]; } __syncthreads();
    const int lane = threadIdx.x & 31, nsb = K >> 5, ng = N / R, nch = (nsb + 31) >> 5, nl = nsb - (nch - 1) * 32; const char* t = (const char*)st;
#pragma unroll 1
    for (int wi = blockIdx.x * 4 + (threadIdx.x >> 5); wi < nit * ng; wi += gridDim.x * 4) { const int4 it = items[wi / ng]; const int g = wi % ng; const uint8_t* M = W + stride * it.x; float acc[NC][R];
#pragma unroll
        for (int k = 0; k < NC * R; k++) acc[k / R][k % R] = 0.f;
#pragma unroll 1
        for (int ch = 0; ch < nch; ch++) { const int n = ch == nch - 1 ? nl : 32; const bool lok = lane < n; Frag<T> f; if (lok) load<T>(f, M + L::off(g, ch, ng, nsb), lane, n); else f = Frag<T>{};
            uint32_t w[R][8]; float fs[R];
#pragma unroll
            for (int r = 0; r < R; r++) { const uint32_t e = ebyte<T>(f, r), q = T::HAS_SC ? (f.sc >> (8 * r)) & 0xff : 0; float d[T::ND], s1[T::NSUB], fm[T::NSUB] = {};
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[r][j]);
                T::scale(f.w[r], e, q, lane, d, s1, fm); fs[r] = s1[0];
#pragma unroll
                for (int h = 0; h < 4; h++) { const uint2 p = T::pair(h, f.w[r], e, t); w[r][2 * h] = p.x; w[r][2 * h + 1] = p.y; } }
            const int a = ch * 32 + lane;
#pragma unroll
            for (int c = 0; c < NC; c++) if (c < it.z) { const size_t xr = perm ? (size_t)perm[it.y + c] : (size_t)(it.y + c); const uint4* xp = xq + (xr * nsb + a) * 4; uint4 x[4];
#pragma unroll
                for (int k = 0; k < 4; k++) x[k] = lok ? __ldg(xp + k) : make_uint4(0, 0, 0, 0); const float xsc = lok ? __ldg(xs + xr * nsb + a) : 0.f; const int* X = (const int*)x;
#pragma unroll
                for (int r = 0; r < R; r++) { int i = 0;
#pragma unroll
                    for (int k = 0; k < 8; k++) i = __dp2a_hi(X[2 * k + 1], (int)w[r][k], __dp2a_lo(X[2 * k], (int)w[r][k], i));
                    acc[c][r] = fmaf((float)i * fs[r], xsc, acc[c][r]); } } }
#pragma unroll
        for (int c = 0; c < NC; c++) if (c < it.z) {
#pragma unroll
            for (int r = 0; r < R; r++) { float v = acc[c][r];
#pragma unroll
                for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if (lane == 0) y[(size_t)(it.y + c) * N + g * R + r] = v; } } }
}
} // namespace pgb
