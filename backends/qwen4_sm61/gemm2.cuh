/* SPDX-License-Identifier: MPL-2.0 */ // gemm2.cuh - k_gemm2: k_gemm with U tokens per thread (U = 16: 128 threads at tile 64, every thread decodes). Generated from gemm.cuh.
// Same integer sums and the same float order per output as k_gemm (bit-identical, run30 / run33). Used only where the dense selection table picks it.
#pragma once
#include "gemm.cuh"
namespace pgb {
template <class T, bool A16, int GT, int U> __global__ void __launch_bounds__(GT * 32 / U) k_gemm2(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int rtiles, const int* __restrict__ perm,
        const uint4* __restrict__ xq, const float* __restrict__ xs, const uint4* __restrict__ tg, float* __restrict__ y, int K, int N, int F, int ks = 1, int kstep = 0, size_t yst = 0) {   // ks > 1 (few tokens): the columns are split over ks blocks of kstep sub-blocks; part p goes to y + p * yst, summed by k_gsum
    typedef Lay<T> L; enum { AW = A16 ? 4 : 2, NT = GT * 32 / U, NX = U / 8, CS = NT / 4 };
    // ax[part][token][sub-block]: the 32 lanes of a store hit 32 different banks
    __shared__ uint4 st[T::TAB / 16], ws[4 * R * 2 * 32], ax[4 * GT * AW]; __shared__ float4 sc[4 * T::NSUB * 32], mn[T::HAS_MIN ? 128 : 1], as[4][GT / 4], am[T::HAS_MIN ? 4 : 1][GT / 4];
    const int t = threadIdx.x, lane = t & 31, cg = t >> 5; const int kp = blockIdx.x % ks, bx = blockIdx.x / ks, kb = kp * kstep; const int4 it = items[bx / rtiles]; const int g0 = bx % rtiles * (GR / R), NG = N / R, nsb = K >> 5, ng = N / (R * F);
    if (T::TAB > 16) { NOUNROLL_G for (int i = t; i < T::TAB / 16; i += NT) st[i] = tg[i]; }
    const uint8_t* M = W + stride * it.x; const int B = L::bytes(32), G = g0 + (t >> 2), l = t & 3, c = t >> 2; const bool wok = t < GR && G < NG; (void)c;
    float acc[R][U];
#pragma unroll
    for (int i = 0; i < R * U; i++) acc[i / U][i % U] = 0.f;
    y += kp * yst; const int ke = ks > 1 ? min(nsb, kb + kstep) : nsb; int v = G % F * nsb + kb + l; const uint8_t* wp = M + ((size_t)(v >> 5) * ng + G / F) * B; v &= 31; const size_t band = (size_t)ng * B; const uint4* xp[NX]; const float* sp[NX];
#pragma unroll
    for (int n = 0; n < NX; n++) { const int cc = c + n * CS; const size_t xr = cc < it.z ? (size_t)(perm ? perm[it.y + cc] : it.y + cc) * nsb : 0; xp[n] = xq + (xr + kb + l) * 4; sp[n] = xs + xr + kb + l; }
    __syncthreads();
    NOUNROLL_G for (int k0 = kb; k0 < ke; k0 += 4) {
        if (wok) { Frag<T> f; load<T>(f, wp, v, 32);
            float s[R][T::NSUB], m[R];
            
#pragma unroll 1
            for (int r = 0; r < R; r++) { const uint32_t e = T::NE == 1 ? f.e & 0xff : T::NE == 2 ? f.e2.x & 0xffff : T::NE == 4 ? f.e4.x : 0u, q = T::HAS_SC ? f.sc & 0xff : 0; float d[T::ND], fs[T::NSUB], fm = 0.f;
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[0][j]);
                T::scale(f.w[0], e, q, v & 31, d, fs, fm); T::prep(f.w[0], e);
#pragma unroll
                for (int h = 0; h < 2; h++) { const uint2 a = T::pair(2 * h, f.w[0], e, (const char*)st), b = T::pair(2 * h + 1, f.w[0], e, (const char*)st); ws[((l * R + r) * 2 + h) * 32 + (t >> 2)] = make_uint4(a.x, a.y, b.x, b.y); }
#pragma unroll
                for (int j = 0; j < T::NSUB; j++) ((float*)&sc[(l * T::NSUB + j) * 32 + (t >> 2)])[r] = fs[j];
                if (T::HAS_MIN) ((float*)&mn[l * 32 + (t >> 2)])[r] = fm;
                next_row<T>(f);
#pragma unroll
                for (int q2 = 0; q2 < R - 1; q2++) for (int j = 0; j < T::ND; j++) f.d[q2][j] = f.d[q2 + 1][j]; }
            v += 4; if (v >= 32) { v -= 32; wp += band; }
        }
#pragma unroll
        for (int n = 0; n < NX; n++) { const int c = t / 4 + n * CS; if (c >= it.z) continue; int h = 0;
            const float s = *sp[n]; sp[n] += 4;
#pragma unroll
            for (int j = 0; j < AW; j++) { const uint4 a = xp[n][j]; ax[j * 4 * GT + c * 4 + l] = a; if (T::HAS_MIN) { if (A16) { h = __dp2a_lo((int)a.x, 0x0101, h); h = __dp2a_lo((int)a.y, 0x0101, h); h = __dp2a_lo((int)a.z, 0x0101, h); h = __dp2a_lo((int)a.w, 0x0101, h); } else { h = __dp4a((int)a.x, 0x01010101, h); h = __dp4a((int)a.y, 0x01010101, h); h = __dp4a((int)a.z, 0x01010101, h); h = __dp4a((int)a.w, 0x01010101, h); } } }
            ((float*)as[l])[c] = A16 ? s : s * 256.f; if (T::HAS_MIN) ((float*)am[l])[c] = (float)h * (A16 ? s : s * 256.f);
            xp[n] += 16;
        }
        __syncthreads();
        if (cg * U < it.z) NOUNROLL_G for (int q = 0; q < 4; q++) { uint4 w[R][2];
#pragma unroll
            for (int r = 0; r < R; r++) for (int h = 0; h < 2; h++) w[r][h] = ws[((q * R + r) * 2 + h) * 32 + lane];
            float4 s[T::NSUB], m;
#pragma unroll
            for (int j = 0; j < T::NSUB; j++) s[j] = sc[(q * T::NSUB + j) * 32 + lane];
            if (T::HAS_MIN) m = mn[q * 32 + lane];
            float4 a0[U / 4], m0[U / 4];
#pragma unroll
            for (int i = 0; i < U / 4; i++) { a0[i] = as[q][cg * (U / 4) + i]; if (T::HAS_MIN) m0[i] = am[q][cg * (U / 4) + i]; }
#pragma unroll
            for (int u = 0; u < U; u++) { const int o = (cg * U + u) * 4 + q; uint4 x[AW]; const float a = ((const float*)a0)[u];
#pragma unroll
                for (int j = 0; j < AW; j++) x[j] = ax[j * 4 * GT + o];
#pragma unroll
                for (int r = 0; r < R; r++) { float v = 0.f;
#pragma unroll
                    for (int j = 0; j < T::NSUB; j++) { int i = 0; const int* X = (const int*)x;
#pragma unroll
                        for (int k = j * 8 / T::NSUB; k < (j + 1) * 8 / T::NSUB; k++) { const int wk = ((const int*)w[r])[k]; if (A16) i = __dp2a_hi(X[2 * k + 1], wk, __dp2a_lo(X[2 * k], wk, i)); else i = __dp4a(wk, X[k], i); }
                        const float z = (float)i;
                        v = j ? fmaf(z, ((const float*)&s[j])[r], v) : z * ((const float*)&s[j])[r]; }
                    acc[r][u] = fmaf(v, a, acc[r][u]); if (T::HAS_MIN) acc[r][u] = fmaf(-((const float*)&m)[r], ((const float*)m0)[u], acc[r][u]); } } }
        __syncthreads();
    }
    if (g0 + lane < NG) {
#pragma unroll
        for (int u = 0; u < U; u++) if (cg * U + u < it.z) *(float4*)(y + (size_t)(it.y + cg * U + u) * N + (g0 + lane) * R) = make_float4(acc[0][u], acc[1][u], acc[2][u], acc[3][u]); }
}
} // namespace pgb
