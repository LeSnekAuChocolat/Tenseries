/* SPDX-License-Identifier: MPL-2.0 */ // gemvn.cuh - GEMV for NC activation vectors (one per sequence): every weight chunk is read and decoded once, then multiplied NC times.
// Same weights, activation format (hi/lo split) and work items as k_gemv. xq rows are K/32 records apart; column c, part s -> y.p[c][s * N + row].
#pragma once
#include "pgb.cuh"
namespace pgb {
struct Cols { float* p[4]; };
template <class T, int NC> __global__ void __launch_bounds__(128) k_gemvn(const uint8_t* __restrict__ W, const uint4* __restrict__ xq, const float* __restrict__ xs, const uint4* __restrict__ tg, Cols y, int K, int N, int F, int ks) {
    typedef Lay<T> L; const int LN = 32 / F; __shared__ uint4 st[T::TAB / 16]; if (T::TAB > 16) {
#pragma unroll 1
        for (int i = threadIdx.x; i < T::TAB / 16; i += 128) st[i] = tg[i]; __syncthreads(); }
    // partial last chunk: nl records; lanes >= nl contribute nothing
    const int lane = threadIdx.x & 31, nsb = K >> 5, ng = N / (R * F), vsb = nsb * F, nch = (vsb + 31) >> 5, nl = vsb - (nch - 1) * 32, cps = nch / ks; const char* t = (const char*)st;
#pragma unroll 1
    for (int i = blockIdx.x * 4 + (threadIdx.x >> 5); i < ng * ks; i += gridDim.x * 4) { const int g = i / ks, s = i % ks; float acc[NC][R];
#pragma unroll
        for (int k = 0; k < NC * R; k++) acc[k / R][k % R] = 0.f;
#pragma unroll 1
        for (int ch = s * cps; ch < (s + 1) * cps; ch++) { const int n = ch == nch - 1 ? nl : 32; const bool lok = lane < n; Frag<T> f; if (lok) load<T>(f, W + L::off(g, ch, ng, vsb), lane, n); else f = Frag<T>{}; uint4 x[NC][4]; float xsc[NC], as[NC][T::NSUB]; const int a = ch * 32 + (lane & (LN - 1));
#pragma unroll
            for (int c = 0; c < NC; c++) { const uint4* xp = xq + (size_t)(c * nsb + a) * 4; xsc[c] = lok ? __ldg(xs + c * nsb + a) : 0.f;
#pragma unroll
                for (int k = 0; k < 4; k++) x[c][k] = lok ? __ldg(xp + k) : make_uint4(0, 0, 0, 0); }
            if constexpr (T::HAS_MIN) {
#pragma unroll
                for (int c = 0; c < NC; c++) { const int* hi = (const int*)&x[c][0], *lo = (const int*)&x[c][2];
#pragma unroll
                    for (int g = 0; g < T::NSUB; g++) { int h = 0, l = 0;
#pragma unroll
                        for (int k = g * 8 / T::NSUB; k < (g + 1) * 8 / T::NSUB; k++) { h = __dp4a(0x01010101, hi[k], h); l = __dp4a(0x01010101, lo[k], l); }
                        as[c][g] = (float)((h << 8) + l) * xsc[c]; } } }
#pragma unroll 1
            for (int r = 0; r < R; r++) { const uint32_t e = T::NE == 1 ? f.e & 0xff : T::NE == 2 ? f.e2.x & 0xffff : T::NE == 4 ? f.e4.x : 0u, sc = T::HAS_SC ? f.sc & 0xff : 0; float d[T::ND], fs[T::NSUB], fm[T::NSUB] = {}, v[NC];
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[0][j]);
                T::scale(f.w[0], e, sc, lane, d, fs, fm); T::prep(f.w[0], e);
#pragma unroll
                for (int c = 0; c < NC; c++) v[c] = acc[c][0];
#pragma unroll
                for (int q = 0; q < T::NSUB; q++) { int h[NC], l[NC];
#pragma unroll
                    for (int c = 0; c < NC; c++) h[c] = l[c] = 0;
#pragma unroll
                    for (int k = q * 4 / T::NSUB; k < (q + 1) * 4 / T::NSUB; k++) { const uint2 p = T::pair(k, f.w[0], e, t);
#pragma unroll
                        for (int c = 0; c < NC; c++) { const int* hi = (const int*)&x[c][0], *lo = (const int*)&x[c][2]; h[c] = __dp4a((int)p.x, hi[2 * k], h[c]); l[c] = __dp4a((int)p.x, lo[2 * k], l[c]); h[c] = __dp4a((int)p.y, hi[2 * k + 1], h[c]); l[c] = __dp4a((int)p.y, lo[2 * k + 1], l[c]); } }
#pragma unroll
                    for (int c = 0; c < NC; c++) v[c] = fmaf((float)((h[c] << 8) + l[c]) * xsc[c], fs[q], v[c]); }
#pragma unroll
                for (int c = 0; c < NC; c++) { if constexpr (T::HAS_MIN) { for (int g = 0; g < T::NSUB; g++) v[c] = fmaf(-fm[g], as[c][g], v[c]); } acc[c][0] = acc[c][1]; acc[c][1] = acc[c][2]; acc[c][2] = acc[c][3]; acc[c][3] = v[c]; }
                next_row<T>(f);
#pragma unroll
                for (int q = 0; q < R - 1; q++) for (int j = 0; j < T::ND; j++) f.d[q][j] = f.d[q + 1][j]; } }
        const int o1 = LN >> 1, o2 = LN >> 2; const bool h = lane & o1, h2 = lane & o2;
#pragma unroll 1
        for (int c = 0; c < NC; c++) { const float* z = acc[0]; float p = h ? z[2] : z[0], q = h ? z[3] : z[1]; p += __shfl_xor_sync(0xffffffff, h ? z[0] : z[2], o1); q += __shfl_xor_sync(0xffffffff, h ? z[1] : z[3], o1);
            float v = h2 ? q : p; v += __shfl_xor_sync(0xffffffff, h2 ? p : q, o2);
#pragma unroll 1
            for (int o = LN >> 3; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
            if ((lane & ((LN >> 2) - 1)) == 0) y.p[c][s * N + (g * F + lane / LN) * R + (h ? 2 : 0) + (h2 ? 1 : 0)] = v;
#pragma unroll
            for (int k = 0; k < (NC - 1) * R; k++) acc[k / R][k % R] = acc[k / R + 1][k % R]; } }
}
__global__ void k_parts(const float* __restrict__ y, int ks, int N, int nc, float* __restrict__ o) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N * nc; i += gridDim.x * blockDim.x) { const int c = i / N, r = i % N; float v = 0.f;   // y[c][part][N] -> o[c][N]
#pragma unroll 1
    for (int k = 0; k < ks; k++) v += y[(size_t)(c * ks + k) * N + r]; o[i] = v; } }
} // namespace pgb
