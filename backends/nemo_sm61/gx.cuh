/* SPDX-License-Identifier: MPL-2.0 */ // gx.cuh (NemoChonk copy: matrix address per item (wt), output distance ld; types without minimum only) - k_gemvx: GEMV-style expert product for short prompt batches. A warp takes one row group of one expert, lane = record;
// the record's weights are decoded once and multiplied with the item's tokens (<= 4 * CG). Per record the same arithmetic as k_gemm (16-bit: DP2A,
// 8-bit: DP4A on the high bytes; NSUB scales; HAS_MIN: one minimum per record times the activation sum), only the order over the records differs.
#pragma once
namespace pgb {
template <class T, int CG, bool A16> __global__ void __launch_bounds__(128) k_gemvx(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int nit, const int* __restrict__ perm,
        const uint4* __restrict__ xq, const float* __restrict__ xs, const uint4* __restrict__ tg, float* __restrict__ y, int K, int N, int F, const uint8_t* const* __restrict__ wt, int ld) { if constexpr (!T::HAS_MIN) {   // F > 1 (folded layout, K < 1024): F * K / 32 == 32 records = one chunk, lane l: row group g * F + l / (K / 32)
    typedef Lay<T> L; enum { NC = 4 * CG, AW = A16 ? 4 : 2 }; __shared__ uint4 st[T::TAB / 16]; if (T::TAB > 16) {
#pragma unroll 1
        for (int i = threadIdx.x; i < T::TAB / 16; i += 128) st[i] = tg[i]; } __syncthreads();
    const int lane = threadIdx.x & 31, nsb = K >> 5, vsb = nsb * F, ng = N / (R * F), nch = (vsb + 31) >> 5, nl = vsb - (nch - 1) * 32, sw = F > 1 ? nsb : 32; const char* t = (const char*)st;
#pragma unroll 1
    for (int wi = blockIdx.x * 4 + (threadIdx.x >> 5); wi < nit * ng; wi += gridDim.x * 4) { const int4 it = items[wi / ng]; const int g = wi % ng; const uint8_t* M = wt ? wt[it.x] : W + stride * it.x; float acc[NC][R];
#pragma unroll
        for (int k = 0; k < NC * R; k++) acc[k / R][k % R] = 0.f;
#pragma unroll 1
        for (int ch = 0; ch < nch; ch++) { const int n = ch == nch - 1 ? nl : 32; const bool lok = lane < n; Frag<T> f; if (lok) load<T>(f, M + L::off(g, ch, ng, vsb), lane, n); else f = Frag<T>{};
            uint32_t w[R][8]; float fs[R][T::NSUB], fm[R];
#pragma unroll
            for (int r = 0; r < R; r++) { const uint32_t e = ebyte<T>(f, r), q = T::HAS_SC ? (f.sc >> (8 * r)) & 0xff : 0; float d[T::ND], m = 0.f;
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[r][j]);
                { float mm[T::NSUB > 1 ? T::NSUB : 1] = {}; T::scale(f.w[r], e, q, lane, d, fs[r], mm); m = mm[0]; } fm[r] = m; T::prep(f.w[r], e);
#pragma unroll
                for (int h = 0; h < 4; h++) { const uint2 p = T::pair(h, f.w[r], e, t); w[r][2 * h] = p.x; w[r][2 * h + 1] = p.y; } }
            const int a = F > 1 ? lane & (nsb - 1) : ch * 32 + lane;
#pragma unroll
            for (int c = 0; c < NC; c++) if (c < it.z) { const size_t xr = perm ? (size_t)perm[it.y + c] : (size_t)(it.y + c); const uint4* xp = xq + (xr * nsb + a) * 4; uint4 x[AW];
#pragma unroll
                for (int k = 0; k < AW; k++) x[k] = lok ? __ldg(xp + k) : make_uint4(0, 0, 0, 0);
                const float xsc = lok ? __ldg(xs + xr * nsb + a) * (A16 ? 1.f : 256.f) : 0.f; const int* X = (const int*)x; int hs = 0;
                if constexpr (T::HAS_MIN) {
#pragma unroll
                    for (int k = 0; k < 4 * AW; k++) hs = A16 ? __dp2a_lo(X[k], 0x0101, hs) : __dp4a(X[k], 0x01010101, hs); }
#pragma unroll
                for (int r = 0; r < R; r++) { float v = 0.f;
#pragma unroll
                    for (int j = 0; j < T::NSUB; j++) { int i = 0;
#pragma unroll
                        for (int k = j * 8 / T::NSUB; k < (j + 1) * 8 / T::NSUB; k++) { if (A16) i = __dp2a_hi(X[2 * k + 1], (int)w[r][k], __dp2a_lo(X[2 * k], (int)w[r][k], i)); else i = __dp4a((int)w[r][k], X[k], i); }
                        const float z = (float)i; v = j ? fmaf(z, fs[r][j], v) : z * fs[r][j]; }
                    acc[c][r] = fmaf(v, xsc, acc[c][r]); if constexpr (T::HAS_MIN) acc[c][r] = fmaf(-fm[r], (float)hs * xsc, acc[c][r]); } } }
#pragma unroll
        for (int c = 0; c < NC; c++) if (c < it.z) {
#pragma unroll
            for (int r = 0; r < R; r++) { float v = acc[c][r];
#pragma unroll
                for (int o = sw >> 1; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
                if ((lane & (sw - 1)) == 0) y[(size_t)(it.y + c) * ld + (g * F + lane / sw) * R + r] = v; } } } }
}
} // namespace pgb
