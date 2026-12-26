/* SPDX-License-Identifier: MPL-2.0 */ // gxs.cuh (lab, NemoChonk) - k_gxs: expert product for 8-24 tokens per expert. Block = 128 rows (32 row groups) of one item, thread = (row group, record % 4)
// as in k_gemm, but the record is decoded into registers (as in k_gemvx) and multiplied directly with the item's <= P tokens, whose activations are
// staged in shared memory once per block and K-step. 16-bit activations, types without minimum, no fold (F = 1). Same integer sums as k_gemm.
#pragma once
namespace pgb {
template <class T, int P> __global__ void __launch_bounds__(128) k_gxs(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int nit, const int* __restrict__ perm,
        const uint4* __restrict__ xq, const float* __restrict__ xs, const uint4* __restrict__ tg, float* __restrict__ y, int K, int N, const uint8_t* const* __restrict__ wt, int ld) { if constexpr (!T::HAS_MIN) {
    typedef Lay<T> L; __shared__ uint4 st[T::TAB / 16], ax[P * 16]; __shared__ float as[P * 4]; if (T::TAB > 16) {
#pragma unroll 1
        for (int i = threadIdx.x; i < T::TAB / 16; i += 128) st[i] = tg[i]; } __syncthreads();
    const int t = threadIdx.x, l = t & 3, nsb = K >> 5, ng = N / R, rt = (ng + 31) >> 5, nch = (nsb + 31) >> 5, nl = nsb - (nch - 1) * 32; const char* tb = (const char*)st;
#pragma unroll 1
    for (int bi = blockIdx.x; bi < nit * rt; bi += gridDim.x) { const int4 it = items[bi / rt]; const int G = (bi % rt) * 32 + (t >> 2); const bool ok = G < ng; const uint8_t* M = wt ? wt[it.x] : W + stride * it.x; float acc[P][R];
#pragma unroll
        for (int k = 0; k < P * R; k++) acc[k / R][k % R] = 0.f;
#pragma unroll 1
        for (int kb = 0; kb < nsb; kb += 4) { __syncthreads();
#pragma unroll 1
            for (int i = t; i < it.z * 16; i += 128) { const int c = i >> 4, j = i & 15, rec = kb + (j >> 2); const size_t xr = perm ? (size_t)perm[it.y + c] : (size_t)(it.y + c); ax[i] = rec < nsb ? __ldg(xq + (xr * nsb + rec) * 4 + (j & 3)) : make_uint4(0, 0, 0, 0); }
#pragma unroll 1
            for (int i = t; i < it.z * 4; i += 128) { const int c = i >> 2, rec = kb + (i & 3); const size_t xr = perm ? (size_t)perm[it.y + c] : (size_t)(it.y + c); as[i] = rec < nsb ? __ldg(xs + xr * nsb + rec) : 0.f; }
            __syncthreads();
            const int v = kb + l; if (!ok || v >= nsb) continue; const int ch = v >> 5; Frag<T> f; load<T>(f, M + L::off(G, ch, ng, nsb), v & 31, ch == nch - 1 ? nl : 32);
            uint32_t w[R][8]; float fs[R][T::NSUB];
#pragma unroll
            for (int r = 0; r < R; r++) { const uint32_t e = ebyte<T>(f, r), q = T::HAS_SC ? (f.sc >> (8 * r)) & 0xff : 0; float d[T::ND];
#pragma unroll
                for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[r][j]);
                { float mm[T::NSUB > 1 ? T::NSUB : 1] = {}; T::scale(f.w[r], e, q, v & 31, d, fs[r], mm); } T::prep(f.w[r], e);
#pragma unroll
                for (int h = 0; h < 4; h++) { const uint2 p = T::pair(h, f.w[r], e, tb); w[r][2 * h] = p.x; w[r][2 * h + 1] = p.y; } }
#pragma unroll
            for (int c = 0; c < P; c++) if (c < it.z) { uint4 x[4];
#pragma unroll
                for (int k = 0; k < 4; k++) x[k] = ax[c * 16 + l * 4 + k];
                const float xsc = as[c * 4 + l]; const int* X = (const int*)x;
#pragma unroll
                for (int r = 0; r < R; r++) { float vv = 0.f;
#pragma unroll
                    for (int j = 0; j < T::NSUB; j++) { int i = 0;
#pragma unroll
                        for (int k = j * 8 / T::NSUB; k < (j + 1) * 8 / T::NSUB; k++) i = __dp2a_hi(X[2 * k + 1], (int)w[r][k], __dp2a_lo(X[2 * k], (int)w[r][k], i));
                        const float z = (float)i; vv = j ? fmaf(z, fs[r][j], vv) : z * fs[r][j]; }
                    acc[c][r] = fmaf(vv, xsc, acc[c][r]); } } }
#pragma unroll
        for (int c = 0; c < P; c++) if (c < it.z) {
#pragma unroll
            for (int r = 0; r < R; r++) { float vv = acc[c][r]; vv += __shfl_xor_sync(0xffffffff, vv, 1); vv += __shfl_xor_sync(0xffffffff, vv, 2); if (l == 0 && ok) y[(size_t)(it.y + c) * ld + G * R + r] = vv; } } } }
}
} // namespace pgb
