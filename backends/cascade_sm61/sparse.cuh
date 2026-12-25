/* SPDX-License-Identifier: MPL-2.0 */ // sparse.cuh - weights times ReLU^2 activations. Cascade 3: only 9 % (experts) and 13 % (shared expert) of these values are not zero, but nearly every
// group of 32 holds one, so the weights are stored by column and only the columns of non-zero values are read / multiplied.
// Layout of a matrix N x K: groups of 32 columns: [N fp16 scales][32 columns x N codes]; a tile is 128 rows. all of tile 0, then tile 1 ... (a column of all tiles together: writing slower)
// Activations, few tokens: row r has a list xv[r * K ..] in column order (fp32), xk = the column index, xs[r * K / 32 + group] = first entry | entries << 16.
#pragma once
struct SpNL { enum { CB = 64, TYPE = 20, TAB = 16 };   // IQ4_NL: 4 rows = 16 bits
    typedef uint16_t W;
    PGB_D static void table(float* t) { const uint64_t a = 0xF6EADDCFBFAD9881ull, b = 0x7159453526190D01ull; const int i = threadIdx.x; if (i < 16) t[i] = (float)(int8_t)((i < 8 ? a : b) >> 8 * (i & 7)); }
    PGB_D static float4 dec(uint32_t w, const float* t) { return make_float4(t[w & 15], t[w >> 4 & 15], t[w >> 8 & 15], t[w >> 12 & 15]); } };
struct SpQ8 { enum { CB = 128, TYPE = 8, TAB = 1 }; typedef uint32_t W;
    PGB_D static void table(float*) {}
    PGB_D static float4 dec(uint32_t w, const float*) { return make_float4((float)(int8_t)w, (float)(int8_t)(w >> 8), (float)(int8_t)(w >> 16), (float)(int8_t)(w >> 24)); } };
template <class Q> __host__ __device__ __forceinline__ size_t sp_s(int tile, int g, int N, int K) {
    return ((size_t)tile * (K / 32) + g) * (256 + 32 * Q::CB);
}
template <class Q> __host__ __device__ __forceinline__ size_t sp_c(int tile, int g, int c, int N, int K) {
    return sp_s<Q>(tile, g, N, K) + 256 + c * Q::CB;
}
struct SpA { float* v; uint16_t* k; uint32_t* s; };
// relu(y)^2 of n rows -> lists. One block per row, K / 32 <= 128
__global__ void k_spact(const float* __restrict__ y, int n, int K, SpA a) { __shared__ int cn[128], top[4]; const int t = threadIdx.x, ln = t & 31, wp = t >> 5, nw = blockDim.x >> 5, ng = K >> 5;
    NOUNROLL for (int r = blockIdx.x; r < n; r += gridDim.x) { const float* Y = y + (size_t)r * K; if (t < 128) cn[t] = 0; __syncthreads();
        NOUNROLL for (int g = wp; g < ng; g += nw) { const uint32_t m = __ballot_sync(0xffffffff, Y[g * 32 + ln] > 0.f); if (ln == 0) cn[g] = __popc(m); }
        __syncthreads();
        if (t < 128) { const int c = cn[t]; int s = c; UNROLL for (int o = 1; o < 32; o <<= 1) { const int q = __shfl_up_sync(0xffffffff, s, o); if (ln >= o) s += q; } if (ln == 31) top[wp] = s; cn[t] = s - c; }
        __syncthreads();
        if (t < 128) { int s = cn[t]; UNROLL for (int w = 0; w < 3; w++) if (w < wp) s += top[w]; cn[t] = s; }
        __syncthreads();
        NOUNROLL for (int g = wp; g < ng; g += nw) { const float v = Y[g * 32 + ln]; const uint32_t m = __ballot_sync(0xffffffff, v > 0.f); const int s = cn[g];
            if (v > 0.f) { const size_t at = (size_t)r * K + s + __popc(m & ((1u << ln) - 1)); a.v[at] = v * v; a.k[at] = g * 32 + ln; }
            if (ln == 0) a.s[(size_t)r * ng + g] = s | __popc(m) << 16; }
        __syncthreads(); } }
// ---- many tokens ----
// Exact like the dense kernel: int16 activations scaled by the maximum of their 32 values, int8 weights, integer sums per group, I2F.
//  - the first 4 non-zeros of every (token, group) are a fixed record ("quad"), padded with zeros: no list head, no count, no branch in the main loop
//  - a quad is ready to use: {x0 | x1 << 16, x2 | x3 << 16, byte offset of column 0 | 1 << 16, 2 | 3 << 16}; two columns per DP2A: 4 instructions = 8 products
//  - further non-zeros are quads of a second list, worked off per warp after the main loop
//  - one step = 4 groups = 128 columns; all warps share the loads, preloaded during the step before
// q[row][K / 32]; s[row][K / 32]; o[row][7 K / 32]: further quads, contiguous per row; h[row][ceil(K / 128)] = first of o | number << 16
#define __syncwarp_() __threadfence_block()   // a warp runs in lock step on sm_6x; this only keeps the order of the shared-memory accesses
struct SpQ { uint4* q; float* s; uint4* o; uint32_t* h; };
// relu(y)^2 of n rows -> quads. One block per row, 128 threads, K / 32 <= 128
__global__ void k_spactq(const float* __restrict__ y, int n, int K, SpQ a) { __shared__ int cn[128], top[4]; __shared__ uint32_t v2[4][32], c2[4][32]; const int t = threadIdx.x, ln = t & 31, wp = t >> 5, ng = K >> 5, nc = (ng + 3) >> 2;
    NOUNROLL for (int r = blockIdx.x; r < n; r += gridDim.x) { const float* Y = y + (size_t)r * K; cn[t] = 0; __syncthreads();
        NOUNROLL for (int g = wp; g < ng; g += 4) { const uint32_t m = __ballot_sync(0xffffffff, Y[g * 32 + ln] > 0.f); if (ln == 0) cn[g] = max((__popc(m) + 3) / 4 - 1, 0); }
        __syncthreads();
        { const int c = cn[t]; int s = c; UNROLL for (int o = 1; o < 32; o <<= 1) { const int q = __shfl_up_sync(0xffffffff, s, o); if (ln >= o) s += q; } if (ln == 31) top[wp] = s; __syncthreads(); s -= c; UNROLL for (int w = 0; w < 3; w++) if (w < wp) s += top[w]; __syncthreads(); cn[t] = s; }   // cn[g] = first further quad of group g
        __syncthreads();
        if (t < nc) { const int s = cn[t * 4]; int e; if (t + 1 < nc) e = cn[t * 4 + 4]; else e = top[0] + top[1] + top[2] + top[3]; a.h[(size_t)r * nc + t] = s | (e - s) << 16; }
        NOUNROLL for (int g = wp; g < ng; g += 4) { const float v = Y[g * 32 + ln], z = v > 0.f ? v * v : 0.f; const uint32_t m = __ballot_sync(0xffffffff, v > 0.f); const int np = __popc(m), nq = (np + 3) / 4;
            const float mx = wmax(z), d = __uint_as_float(__float_as_uint(mx * (1.f / 32640.f)) & ~3u), qs = mx > 1e-30f ? 1.f / d : 0.f;
            v2[wp][ln] = 0; c2[wp][ln] = 0; __syncwarp_();
            if (v > 0.f) { const int k = __popc(m & ((1u << ln) - 1)); v2[wp][k] = (uint32_t)__float2int_rn(z * qs); c2[wp][k] = ((g & 3) * 32 + ln) * 128; } __syncwarp_();
            if (ln < 8 && (ln == 0 || ln < nq)) { const volatile uint32_t* V = v2[wp] + ln * 4, *C = c2[wp] + ln * 4; const uint4 e = make_uint4(V[0] | V[1] << 16, V[2] | V[3] << 16, C[0] | C[1] << 16, C[2] | C[3] << 16);
                *(ln ? a.o + (size_t)r * ng * 7 + cn[g] + ln - 1 : a.q + (size_t)r * ng + g) = e; }
            if (ln == 0) a.s[(size_t)r * ng + g] = qs > 0.f ? d : 0.f; }
        __syncthreads(); } }
PGB_D uint32_t bsel(uint32_t a, uint32_t b) { uint32_t r; asm("lop3.b32 %0, %1, %2, %3, 0xe4;" : "=r"(r) : "r"(a), "r"(b), "r"(0x00ff00ffu)); return r; }   // bytes 0, 2 of a and 1, 3 of b
// 4 non-zeros x 4 rows. lo = lane offset in bytes, in both halves: one addition makes two addresses (offsets < 16384, no carry between the halves)
PGB_D void spq_mul(const uint4 e, const uint32_t* ws, uint32_t lo, float x, const float4& rs, float* acc) {
    const uint32_t p = e.z + lo, q = e.w + lo; const char* w = (const char*)ws;
    const uint32_t A = *(const uint32_t*)(w + (p & 0xffff)), B = *(const uint32_t*)(w + (p >> 16)), C = *(const uint32_t*)(w + (q & 0xffff)), D = *(const uint32_t*)(w + (q >> 16));
    const uint32_t E = bsel(A, B << 8), O = bsel(A >> 8, B), F = bsel(C, D << 8), P = bsel(C >> 8, D);
    acc[0] = fmaf((float)__dp2a_lo((int)e.y, (int)F, __dp2a_lo((int)e.x, (int)E, 0)) * x, rs.x, acc[0]); acc[1] = fmaf((float)__dp2a_lo((int)e.y, (int)P, __dp2a_lo((int)e.x, (int)O, 0)) * x, rs.y, acc[1]);
    acc[2] = fmaf((float)__dp2a_hi((int)e.y, (int)F, __dp2a_hi((int)e.x, (int)E, 0)) * x, rs.z, acc[2]); acc[3] = fmaf((float)__dp2a_hi((int)e.y, (int)P, __dp2a_hi((int)e.x, (int)O, 0)) * x, rs.w, acc[3]); }
// block = 128 rows x 64 tokens, 256 threads (each 4 rows x 8 tokens)
template <class Q, int MINB> __global__ void __launch_bounds__(256, MINB) k_spq(const uint8_t* __restrict__ W, size_t stride, const int4* __restrict__ items, int tiles, SpQ a, float* __restrict__ y, int K, int N) {
    enum { PG = Q::CB / 16, NL = PG / 2, GS = 256 + 32 * Q::CB, WL = Q::TAB > 1 ? 8 : 4 };   // PG warp loads of 512 B per group, NL per warp and step, WL words of 4 rows per load
    __shared__ uint32_t ws[128 * 32], hd[64]; __shared__ uint4 xl[4 * 64], ob[8 * 32]; __shared__ float sx[4 * 64]; __shared__ float4 sr[4 * 32]; __shared__ uint16_t tp[Q::TAB > 1 ? 256 : 1];
    const int t = threadIdx.x, ln = t & 31, cg = t >> 5, tk = t >> 2, ga = t & 3, ng = K >> 5, nc = (ng + 3) >> 2, tile = blockIdx.x % tiles; const int4 it = items[blockIdx.x / tiles]; const bool on = tk < it.z;
    const uint8_t* M = W + stride * it.x + (size_t)tile * ng * GS; const size_t row = it.y + tk;
    float acc[8][4]; UNROLL for (int i = 0; i < 32; i++) acc[i >> 2][i & 3] = 0.f;
    if (Q::TAB > 1) { const uint64_t lo = 0xF6EADDCFBFAD9881ull, hi = 0x7159453526190D01ull; const int n0 = t & 15, n1 = t >> 4; tp[t] = (uint16_t)(((n0 < 8 ? lo : hi) >> 8 * (n0 & 7) & 255) | ((n1 < 8 ? lo : hi) >> 8 * (n1 & 7) & 255) << 8); }
    uint4 nw[NL], nq; uint32_t nr, nh; float ns;
    auto fetch = [&](int c) { const int g0 = c * 4;
        UNROLL for (int j = 0; j < NL; j++) { const int p = cg * NL + j, g = g0 + p / PG; nw[j] = g < ng ? __ldg((const uint4*)(M + g * GS + 256 + (p % PG) * 512) + ln) : make_uint4(0, 0, 0, 0); }
        { const int g = g0 + (t >> 6); nr = g < ng ? __ldg((const uint32_t*)(M + g * GS) + (t & 63)) : 0u; }
        const bool ok = on && g0 + ga < ng; nq = ok ? __ldg(a.q + row * ng + g0 + ga) : make_uint4(0, 0, 0, 0); ns = ok ? __ldg(a.s + row * ng + g0 + ga) : 0.f; nh = t < it.z ? __ldg(a.h + (size_t)(it.y + t) * nc + c) : 0u; };
    fetch(0); __syncthreads();
    NOUNROLL for (int c = 0; c < nc; c++) {
        UNROLL for (int j = 0; j < NL; j++) { const int p = cg * NL + j, col = p / PG * 32 + p % PG * (512 / Q::CB) + ln / (Q::CB / 16), rg = ln % (Q::CB / 16) * WL; const uint32_t* v = (const uint32_t*)&nw[j];   // columns and rows of these 16 bytes
            UNROLL for (int k = 0; k < WL; k += 4) { uint32_t o[4]; UNROLL for (int i = 0; i < 4; i++) { if (Q::TAB > 1) { const uint32_t h = v[(k + i) >> 1] >> (16 * (i & 1)); o[i] = (uint32_t)tp[h & 255] | (uint32_t)tp[h >> 8 & 255] << 16; } else o[i] = v[i]; }
                *(uint4*)&ws[col * 32 + rg + k] = make_uint4(o[0], o[1], o[2], o[3]); } }
        { __half2 h; *(uint32_t*)&h = nr; ((float2*)sr)[t] = make_float2(__low2float(h), __high2float(h)); }
        xl[ga * 64 + tk] = nq; sx[ga * 64 + tk] = ns; if (t < 64) hd[t] = nh;
        __syncthreads();
        if (c + 1 < nc) fetch(c + 1);
        if (cg * 8 < it.z) { const uint32_t lo = ln * 0x40004u;
            NOUNROLL for (int g = 0; g < 4; g++) { const float4 rs = sr[g * 32 + ln], x0 = ((const float4*)sx)[g * 16 + cg * 2], x1 = ((const float4*)sx)[g * 16 + cg * 2 + 1];
                UNROLL for (int u = 0; u < 8; u++) spq_mul(xl[g * 64 + cg * 8 + u], ws, lo, u < 4 ? (&x0.x)[u] : (&x1.x)[u - 4], rs, acc[u]); }
            // further quads of the warp's 8 tokens, 32 at a time: token u owns numbers cu[u] .. cu[u + 1] - 1
            int cu[9]; cu[0] = 0; UNROLL for (int u = 0; u < 8; u++) cu[u + 1] = cu[u] + (int)(hd[cg * 8 + u] >> 16);
            NOUNROLL for (int b = 0; b < cu[8]; b += 32) { const int i = b + ln; int u = 0; UNROLL for (int k = 1; k < 8; k++) u += i >= cu[k]; uint4 e = make_uint4(0, 0, 0, 0);
                if (i < cu[8]) { int f = i; UNROLL for (int k = 1; k < 8; k++) if (u == k) f = i - cu[k]; e = __ldg(a.o + (size_t)(it.y + cg * 8 + u) * ng * 7 + (hd[cg * 8 + u] & 0xffff) + f); }
                ob[cg * 32 + ln] = e; __syncwarp_();
                UNROLL for (int k = 0; k < 8; k++) { const int j1 = min(cu[k + 1], b + 32); NOUNROLL for (int j = max(cu[k], b); j < j1; j++) { const uint4 z = ob[cg * 32 + j - b]; const int g = z.z >> 12 & 3; spq_mul(z, ws, lo, sx[g * 64 + cg * 8 + k], sr[g * 32 + ln], acc[k]); } } } }
        __syncthreads(); }
    UNROLL for (int u = 0; u < 8; u++) if (cg * 8 + u < it.z) *(float4*)(y + (size_t)(it.y + cg * 8 + u) * N + tile * 128 + ln * 4) = make_float4(acc[u][0], acc[u][1], acc[u][2], acc[u][3]); }
// few tokens: block = 128 rows of one activation row r (matrix ids ? ids[r] : 0); the warps share the list, 4 entries in flight each
template <class Q> __global__ void k_spmv(const uint8_t* __restrict__ W, size_t stride, const int* __restrict__ ids, int rows, SpA a, float* __restrict__ y, int K, int N) {
    __shared__ float4 red[16 * 32]; __shared__ float tb[Q::TAB]; const int t = threadIdx.x, ln = t & 31, wp = t >> 5, nw = blockDim.x >> 5, ng = K >> 5, tiles = N / 128; Q::table(tb); __syncthreads();
    NOUNROLL for (int b = blockIdx.x; b < rows * tiles; b += gridDim.x) { const int r = b / tiles, tile = b % tiles; const uint8_t* M = W + stride * (ids ? ids[r] : 0); const uint32_t e = a.s[(size_t)r * ng + ng - 1]; const int n = (e & 0xffff) + (e >> 16), i1 = n * (wp + 1) / nw; const size_t o = (size_t)r * K; float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        NOUNROLL for (int i = n * wp / nw; i < i1; i += 32) { const bool in = i + ln < i1; const int k = in ? a.k[o + i + ln] : -1; const float x = in ? a.v[o + i + ln] : 0.f; const int m = min(32, i1 - i);
            NOUNROLL for (int j = 0; j < m; j += 4) { ushort4 h[4]; uint32_t c[4]; float v[4];
                UNROLL for (int z = 0; z < 4; z++) { int kk = __shfl_sync(0xffffffff, k, j + z); v[z] = __shfl_sync(0xffffffff, x, j + z); if (kk < 0) kk = 0; h[z] = ((const ushort4*)(M + sp_s<Q>(tile, kk >> 5, N, K)))[ln]; c[z] = ((const typename Q::W*)(M + sp_c<Q>(tile, kk >> 5, kk & 31, N, K)))[ln]; }
                UNROLL for (int z = 0; z < 4; z++) { const float4 w = Q::dec(c[z], tb); acc.x = fmaf(w.x * __half2float(*(const __half*)&h[z].x), v[z], acc.x); acc.y = fmaf(w.y * __half2float(*(const __half*)&h[z].y), v[z], acc.y); acc.z = fmaf(w.z * __half2float(*(const __half*)&h[z].z), v[z], acc.z); acc.w = fmaf(w.w * __half2float(*(const __half*)&h[z].w), v[z], acc.w); } } }
        red[wp * 32 + ln] = acc; __syncthreads();
        if (wp == 0) { NOUNROLL for (int w = 1; w < nw; w++) { const float4 v = red[w * 32 + ln]; acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w; } *(float4*)(y + (size_t)r * N + tile * 128 + ln * 4) = acc; }
        __syncthreads(); } }
