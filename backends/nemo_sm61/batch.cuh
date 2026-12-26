/* SPDX-License-Identifier: MPL-2.0 */ // batch.cuh - NemoChonk kernels for T tokens of one sequence (prefill) or one token of T sequences. All arrays are token-major.
// a16 = 1: activations for the batch product (gemm.cuh, plain int16), a16 = 0: for the single-column products (pgb.cuh, gemvn.cuh).
#pragma once
#include "ops.cuh"
#include "gemm.cuh"
#include "gemvn.cuh"
#define FORT(c, T) NOUNROLL for (int c = blockIdx.x; c < (T); c += gridDim.x)
__global__ void b_hc(float* __restrict__ X0, const HcArg a, int T, int a16) {   // like k_hc, one block of 768 per token
    __shared__ float red[2][24]; const int t = threadIdx.x; FORT(c, T) { float* __restrict__ X = X0 + (size_t)c * HC * E; const size_t co = (size_t)c * E; float v[2][4], s2[2] = {0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 4; j++) { const int d = t + j * 768; float x[3] = {X[d], X[E + d], X[2 * E + d]};
            if (a.upd) { float u = a.u0 ? a.u0[co + d] : 0.f; if (a.u1) u += a.u1[co + d]; float n[3];
#pragma unroll
                for (int i = 0; i < 3; i++) n[i] = a.mix[3 * i] * x[0] + a.mix[3 * i + 1] * x[1] + a.mix[3 * i + 2] * x[2] + a.w[i] * u;
#pragma unroll
                for (int i = 0; i < 3; i++) X[i * E + d] = x[i] = n[i]; }
#pragma unroll
            for (int r = 0; r < 2; r++) { v[r][j] = a.rd[r][0] * x[0] + a.rd[r][1] * x[1] + a.rd[r][2] * x[2]; s2[r] += v[r][j] * v[r][j]; } }
#pragma unroll
        for (int r = 0; r < 2; r++) { s2[r] = wsum(s2[r]); if (!(t & 31)) red[r][t >> 5] = s2[r]; }
        __syncthreads();
        NOUNROLL for (int r = 0; r < a.nr; r++) { float s = 0.f; NOUNROLL for (int i = 0; i < 24; i++) s += red[r][i]; s = rsqrtf(s / E + a.eps);
            NOUNROLL for (int j = 0; j < 4; j++) { const int d = t + j * 768; const float z = v[r][j] * s * a.gamma[r][d]; act_batch(z, a.q[r], a.qs[r], c * (E / 32) + (d >> 5), a16); if (a.xf[r]) a.xf[r][co + d] = z; } }
        __syncthreads(); } }
__global__ void b_act(const float* __restrict__ x, size_t n, uint4* __restrict__ q, float* __restrict__ qs, int a16) { NOUNROLL for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) act_batch(x[i], q, qs, (int)(i >> 5), a16); }
// ---- delta-net. cv[token][head] = {key 0, key 1, key 2, query: 128 each | value 0, 1, 2: 64 each}, normalized; gm[token][head] = the six products k0k1 k0k2 k1k2 k0q k1q k2q
enum { CV = 4 * SD + RH * SV };
__global__ void b_conv(const float* __restrict__ Y, const float4* __restrict__ cw, int T, float* __restrict__ cv, float* __restrict__ gm) {   // Y: 3 rows of the past, then the T rows; one block of 256 per token and head
    __shared__ float red[6][4]; const int t = threadIdx.x, w4 = (t >> 5) & 3; enum { RW = QKV + GV };
    FORT(b, T * GH) { const int c = b / GH, hk = b % GH; const float* __restrict__ y0 = Y + (size_t)c * RW; float* __restrict__ o = cv + ((size_t)c * GH + hk) * CV;
        auto conv = [&](int ch) { const float4 w = cw[ch]; const float* y = y0 + ch; return silu(y[0] * w.x + y[RW] * w.y + y[2 * RW] * w.z + y[3 * RW] * w.w); };
        float x[4] = {0.f, 0.f, 0.f, 0.f};
        if (t < SD) {
#pragma unroll
            for (int r = 0; r < 4; r++) { x[r] = conv(((r == 3 ? 0 : GH * (1 + r)) + hk) * SD + t); const float a = wsum(x[r] * x[r]); if (!(t & 31)) red[r][w4] = a; } }
        else if (t < SD + SV) { const int u = t - SD;
#pragma unroll
            for (int r = 0; r < RH; r++) o[4 * SD + r * SV + u] = conv(GH * SD * 4 + (r * GH + hk) * SV + u); }
        __syncthreads();
        if (t < SD) {
#pragma unroll
            for (int r = 0; r < 4; r++) { x[r] *= rsqrtf(red[r][0] + red[r][1] + red[r][2] + red[r][3] + 1e-6f); o[r * SD + t] = x[r]; } }
        __syncthreads();
        if (t < SD) { const float g[6] = {x[0] * x[1], x[0] * x[2], x[1] * x[2], x[0] * x[3], x[1] * x[3], x[2] * x[3]};
#pragma unroll
            for (int i = 0; i < 6; i++) { const float a = wsum(g[i]); if (!(t & 31)) red[i][w4] = a; } }
        __syncthreads(); if (t < 6) gm[((size_t)c * GH + hk) * 6 + t] = red[t][0] + red[t][1] + red[t][2] + red[t][3]; __syncthreads(); } }
// The 64 state columns of a head are independent: block = 32 columns of one head, warp = 8 columns, lane l = rows 4l .. 4l + 3; the 32 state values of a
// thread stay in registers over the whole batch. Register j holds column j ^ (l & 7), so the sums over the lanes are plain exchanges: register j takes
// register j + m of lane l ^ m. Same pending updates as k_gdp, so single steps continue from the stored state.
__global__ void b_gdp(const float* __restrict__ cv, const float* __restrict__ gm, const float* __restrict__ ab, const float* __restrict__ dtb, const float* __restrict__ sa, float dmin, int T, float* __restrict__ S, float* __restrict__ pend, float* __restrict__ out) {   // 128 threads
    enum { TB = 8, G = SD / 4 }; __shared__ float4 sk[TB + 1][RH][G], sq[TB][G]; __shared__ float sv[TB][RH][32], sc[TB][10]; const int t = threadIdx.x, l = t & 31, w = t >> 5, hk = blockIdx.x >> 1, cb = (blockIdx.x & 1) * 32, x7 = l & 7;
    float z[4][8], dl[RH][8]; float* __restrict__ Sv = S + (size_t)hk * SD * SV + l * 4 * SV + cb + w * 8; float* __restrict__ pv = pend + hk * PEND;
#pragma unroll
    for (int i = 0; i < 32; i++) z[i >> 3][i & 7] = Sv[(i >> 3) * SV + ((i & 7) ^ x7)];
#pragma unroll
    for (int j = 0; j < 8 * RH; j++) dl[j >> 3][j & 7] = pv[RH * SD + (j >> 3) * SV + cb + w * 8 + ((j & 7) ^ x7)];
    if (t < RH * G) sk[TB][t / G][t % G] = ((const float4*)pv)[t];
    NOUNROLL for (int c0 = 0; c0 < T; c0 += TB) { const int n = min((int)TB, T - c0); __syncthreads(); if (t < RH * G) sk[0][t / G][t % G] = sk[TB][t / G][t % G]; __syncthreads();
        NOUNROLL for (int c = 0; c < n; c++) { const float4 a = ((const float4*)(cv + ((size_t)(c0 + c) * GH + hk) * CV))[t]; if (w < RH) sk[c + 1][w][l] = a; else sq[c][l] = a; }
        NOUNROLL for (int i = t; i < n * RH * 32; i += 128) { const int c = i / (RH * 32), r = (i >> 5) % RH; sv[c][r][l] = cv[((size_t)(c0 + c) * GH + hk) * CV + 4 * SD + r * SV + cb + l]; }
        if (t < n) { const float* a = ab + (size_t)(c0 + t) * 4 * GH + hk; float lg = softplus(a[0] + dtb[hk]) * sa[hk]; if (dmin < 0.f) lg = fminf(fmaxf(lg, dmin), 0.f); sc[t][0] = __expf(lg);
#pragma unroll
            for (int r = 0; r < RH; r++) sc[t][1 + r] = sigm(a[(1 + r) * GH]);
#pragma unroll
            for (int i = 0; i < 6; i++) sc[t][4 + i] = gm[((size_t)(c0 + t) * GH + hk) * 6 + i]; }
        __syncthreads(); float D = 1.f, iD = 1.f;   // state = D * z
        NOUNROLL for (int c = 0; c < n; c++) { float s[4][8]; const float* p = sc[c];
            { const float4 a0 = sk[c][0][l], a1 = sk[c][1][l], a2 = sk[c][2][l];
#pragma unroll
                for (int j = 0; j < 8; j++) { const float d0 = dl[0][j] * iD, d1 = dl[1][j] * iD, d2 = dl[2][j] * iD; z[0][j] = fmaf(a2.x, d2, fmaf(a1.x, d1, fmaf(a0.x, d0, z[0][j]))); z[1][j] = fmaf(a2.y, d2, fmaf(a1.y, d1, fmaf(a0.y, d0, z[1][j])));
                    z[2][j] = fmaf(a2.z, d2, fmaf(a1.z, d1, fmaf(a0.z, d0, z[2][j]))); z[3][j] = fmaf(a2.w, d2, fmaf(a1.w, d1, fmaf(a0.w, d0, z[3][j]))); } }
            D *= p[0];
#pragma unroll
            for (int r = 0; r < 4; r++) { const float4 k = r < RH ? sk[c + 1][r][l] : sq[c][l];
#pragma unroll
                for (int j = 0; j < 8; j++) s[r][j] = fmaf(z[3][j], k.w, fmaf(z[2][j], k.z, fmaf(z[1][j], k.y, z[0][j] * k.x))); }
            float x[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
#pragma unroll
                for (int m = 4; m; m >>= 1)
#pragma unroll
                    for (int j = 0; j < m; j++) s[r][j] += __shfl_xor_sync(0xffffffff, s[r][j + m], m);
                x[r] = s[r][0]; x[r] += __shfl_xor_sync(0xffffffff, x[r], 8); x[r] += __shfl_xor_sync(0xffffffff, x[r], 16); x[r] *= D; }
            const int col = w * 8 + x7; const float d0 = (sv[c][0][col] - x[0]) * p[1], d1 = (sv[c][1][col] - x[1] - d0 * p[4]) * p[2], d2 = (sv[c][2][col] - x[2] - d0 * p[5] - d1 * p[6]) * p[3];
            if (l < 8) out[(size_t)(c0 + c) * GV + hk * SV + cb + w * 8 + l] = (x[3] + d0 * p[7] + d1 * p[8] + d2 * p[9]) * 0.08838834764831845f;
            dl[0][0] = d0; dl[1][0] = d1; dl[2][0] = d2;
#pragma unroll
            for (int r = 0; r < RH; r++)
#pragma unroll
                for (int m = 1; m < 8; m <<= 1)
#pragma unroll
                    for (int j = 0; j < m; j++) dl[r][j + m] = __shfl_xor_sync(0xffffffff, dl[r][j], m);
            if (c == n - 1 || D < 1e-12f) {
#pragma unroll
                for (int i = 0; i < 32; i++) z[i >> 3][i & 7] *= D;
                D = 1.f; iD = 1.f; } else iD = 1.f / D; } }
#pragma unroll
    for (int i = 0; i < 32; i++) Sv[(i >> 3) * SV + ((i & 7) ^ x7)] = z[i >> 3][i & 7];
    if (l < 8) {
#pragma unroll
        for (int r = 0; r < RH; r++) pv[RH * SD + r * SV + cb + w * 8 + l] = dl[r][0]; } }
__global__ void b_pendk(const float* __restrict__ cv, int T, float* __restrict__ pend) { const int hk = blockIdx.x, t = threadIdx.x; pend[hk * PEND + t] = cv[((size_t)(T - 1) * GH + hk) * CV + t]; }   // 384 threads. After b_gdp: the two blocks of a head read the old keys
__global__ void b_gdpout(const float* __restrict__ o, const float* __restrict__ Y, const float* __restrict__ nw, float eps, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) {   // 64 threads = one head of one token; Y = the rows of this batch
    __shared__ float red[2]; const int t = threadIdx.x; FORT(b, T * GH) { const int c = b / GH, d = b % GH * SV + t; const float v = o[(size_t)c * GV + d] * silu(Y[(size_t)c * (QKV + GV) + QKV + d]); const float a = wsum(v * v); if (!(t & 31)) red[t >> 5] = a; __syncthreads();
        act_batch(v * rsqrtf((red[0] + red[1]) / SV + eps) * nw[d], q, qs, c * (GV / 32) + (d >> 5), a16); __syncthreads(); } }
// ---- attention ----
__global__ void b_lnorm(const float* __restrict__ x0, int ldx, int n, int T, const float* __restrict__ w, const float* __restrict__ b, float eps, __half* __restrict__ ok, uint4* __restrict__ q, float* __restrict__ qs, int a16) {   // k_lnorm for T rows; ok: rows of n, else activations
    __shared__ float r0[24], r1[24]; const int t = threadIdx.x, B = blockDim.x, m = n / B, nw = B >> 5; FORT(c, T) { const float* x = x0 + (size_t)c * ldx; float a = 0.f; NOUNROLL for (int j = 0; j < m; j++) a += x[t + j * B]; a = wsum(a); if (!(t & 31)) r0[t >> 5] = a; __syncthreads();
        float mu = 0.f; NOUNROLL for (int i = 0; i < nw; i++) mu += r0[i]; mu /= n; a = 0.f; NOUNROLL for (int j = 0; j < m; j++) { const float v = x[t + j * B] - mu; a += v * v; } a = wsum(a); if (!(t & 31)) r1[t >> 5] = a; __syncthreads();
        float s = 0.f; NOUNROLL for (int i = 0; i < nw; i++) s += r1[i]; s = rsqrtf(s / n + eps);
        NOUNROLL for (int j = 0; j < m; j++) { const int d = t + j * B; const float v = (x[d] - mu) * s * w[d] + b[d]; if (ok) ok[(size_t)c * n + d] = __float2half(v); else act_batch(v, q, qs, c * (n / 32) + (d >> 5), a16); } __syncthreads(); } }
__global__ void b_kv(const float* __restrict__ y, int ld, int T, __half* __restrict__ K, __half* __restrict__ V) { const int t = threadIdx.x; FORT(c, T) { K[(size_t)c * HD + t] = __float2half(y[(size_t)c * ld + t]); V[(size_t)c * HD + t] = __float2half(y[(size_t)c * ld + HD + t]); } }
// score of position p for token c = sum over the 4 heads of relu(q_h . k_p) * w_h / sqrt(4 * 128). Block = TK tokens x some chunks of 32 positions; warp = one head of one token,
// lane = position; every sum runs in the same order whatever TK is, so a batch and single steps select the same positions.
template <int TK> __global__ void __launch_bounds__(TK * 128) b_score(const float* __restrict__ iq, const float* __restrict__ pw, const __half* __restrict__ ik, int T, int np, float* __restrict__ sc, int stride) {
    __shared__ float sb[4096], su[TK * IH][32]; __shared__ float4 sq[TK * IH][IDIM / 4]; const int t = threadIdx.x, l = t & 31, w = t >> 5, ng = (T + TK - 1) / TK, g = blockIdx.x % ng, nc = (np + 31) / 32, cs = gridDim.x / ng, tok = g * TK + w / IH; const bool ok = tok < T;
    NOUNROLL for (int i = t; i < TK * IH * IDIM / 4; i += TK * 128) { const int r = i / (IDIM / 4); if (g * TK + r / IH < T) sq[r][i % (IDIM / 4)] = ((const float4*)(iq + (size_t)g * TK * IH * IDIM))[i]; }
    const float pwh = ok ? pw[tok * IH + (w & 3)] : 0.f;
    NOUNROLL for (int c = blockIdx.x / ng; c < nc; c += cs) { __syncthreads();
        NOUNROLL for (int p = w; p < 32; p += TK * IH) { const bool in = c * 32 + p < np; const __half* k = ik + (size_t)(c * 32 + p) * IDIM + l;
#pragma unroll
            for (int j = 0; j < 4; j++) sb[(l + 32 * j) * 32 + ((p + l) & 31)] = in ? __half2float(k[32 * j]) : 0.f; }
        __syncthreads(); float s = 0.f; if (ok) {
            NOUNROLL for (int d = 0; d < IDIM; d += 4) { const float4 a = sq[w][d >> 2]; s = fmaf(a.x, sb[d * 32 + ((l + d) & 31)], s); s = fmaf(a.y, sb[(d + 1) * 32 + ((l + d + 1) & 31)], s); s = fmaf(a.z, sb[(d + 2) * 32 + ((l + d + 2) & 31)], s); s = fmaf(a.w, sb[(d + 3) * 32 + ((l + d + 3) & 31)], s); } }
        su[w][l] = fmaxf(s, 0.f) * pwh * 0.044194173824159216f; __syncthreads();
        if (ok && !(w & 3) && c * 32 + l < np) sc[(size_t)tok * stride + c * 32 + l] = ((su[w][l] + su[w + 1][l]) + su[w + 2][l]) + su[w + 3][l]; } }
// exact top `want` of the first p0 + c + 1 scores of token c (causal), equal scores: lower position first; ascending positions. Fewer positions than `want`: all of them. One block of 1024 per token.
__global__ void b_select(const float* __restrict__ sc0, int stride, int p0, int T, int want, int* __restrict__ sel0) {
    __shared__ uint32_t hist[256], pre; __shared__ int left, wc[32], wt[32], base, tb; const int t = threadIdx.x, w = t >> 5; const uint32_t lm = (1u << (t & 31)) - 1;
    FORT(c, T) { const int n = p0 + c + 1; const float* sc = sc0 + (size_t)c * stride; int* sel = sel0 + (size_t)c * want; __syncthreads(); if (n <= want) { NOUNROLL for (int i = t; i < n; i += 1024) sel[i] = i; continue; } if (t == 0) { left = want; pre = 0; base = 0; tb = 0; }
        NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { __syncthreads(); if (t < 256) hist[t] = 0; __syncthreads(); const uint32_t hi = pre;
            NOUNROLL for (int i = t; i < n; i += 1024) { const uint32_t k = fkey(sc[i]); if (sh == 24 || (k >> (sh + 8)) == hi) atomicAdd(&hist[(k >> sh) & 255], 1u); }
            __syncthreads(); if (t == 0) { int a = left, b = 255; NOUNROLL while (a > (int)hist[b]) { a -= hist[b]; b--; } left = a; pre = (hi << 8) | b; } }
        __syncthreads();   // pre = the threshold key, `left` of its equals are taken
        NOUNROLL for (int i0 = 0; i0 < n; i0 += 1024) { const int i = i0 + t; const uint32_t k = i < n ? fkey(sc[i]) : 0; const bool eq = i < n && k == pre; const uint32_t me = __ballot_sync(0xffffffff, eq); if (!(t & 31)) wt[w] = __popc(me); __syncthreads();
            int r = tb + __popc(me & lm); NOUNROLL for (int j = 0; j < w; j++) r += wt[j]; const bool in = i < n && (k > pre || (eq && r < left)); const uint32_t mi = __ballot_sync(0xffffffff, in); if (!(t & 31)) wc[w] = __popc(mi); __syncthreads();
            int o = base + __popc(mi & lm); NOUNROLL for (int j = 0; j < w; j++) o += wc[j]; if (in) sel[o] = i; __syncthreads();
            if (t == 0) { NOUNROLL for (int j = 0; j < 32; j++) { base += wc[j]; tb += wt[j]; } } __syncthreads(); } } }
__global__ void b_attn(const float* __restrict__ q, int ldq, const __half* __restrict__ K, const __half* __restrict__ V, const int* __restrict__ sel, int p0, int T, float* __restrict__ part, float2* __restrict__ pm) {   // one block per token; sel = nullptr: every token sees all positions up to its own
    FORT(c, T) attn_core(q + (size_t)c * ldq, K, V, sel ? sel + (size_t)c * TOPK : nullptr, sel ? min(p0 + c + 1, (int)TOPK) : p0 + c + 1, 0, 1, part + (size_t)c * AH * HD, pm + (size_t)c * AH); }
__global__ void b_attn_fin(const float* __restrict__ part, const float2* __restrict__ pm, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) { NOUNROLL for (size_t i = (size_t)blockIdx.x * HD + threadIdx.x; i < (size_t)T * AH * HD; i += (size_t)gridDim.x * HD) act_batch(part[i] / pm[i / HD].y, q, qs, (int)(i >> 5), a16); }
// ---- mixture of experts ----
__global__ void b_widen(const uint16_t* __restrict__ w, float* __restrict__ o, int n) { NOUNROLL for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) o[i] = __uint_as_float((uint32_t)w[i] << 16); }
__global__ void b_route(const float* __restrict__ l, const float* __restrict__ b, float scale, int T, int* __restrict__ ids, float* __restrict__ w) { __shared__ float s[NX], sp[NU]; const int t = threadIdx.x; FORT(c, T) { const float p = sigm(l[(size_t)c * NX + t]), v = p + b[t]; __syncthreads(); s[t] = v; __syncthreads();
        int r = 0; NOUNROLL for (int k = 0; k < NX; k += 4) {
#pragma unroll
            for (int u = 0; u < 4; u++) { const float o = s[k + u]; r += o > v || (o == v && k + u < t); } }
        if (r < NU) { ids[c * NU + r] = t; sp[r] = p; } __syncthreads(); if (t < NU) { float a = 0.f; NOUNROLL for (int k = 0; k < NU; k++) a += sp[k]; w[c * NU + t] = sp[t] / fmaxf(a, 6.103515625e-5f) * scale; } } }
__global__ void b_relu2(const float* __restrict__ y, size_t n, uint4* __restrict__ q, float* __restrict__ qs, uint64_t* __restrict__ cnt, int a16) { NOUNROLL for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) { const float v = y[i]; const float z = v > 0.f ? 16.f * tanhf(v * 0.0625f) : 0.f, a = z * z; act_batch(a, q, qs, (int)(i >> 5), a16);
        if (cnt) { const uint32_t b = __ballot_sync(0xffffffff, a == 0.f); if (!(threadIdx.x & 31)) { int g = 0;
#pragma unroll
            for (int k = 0; k < 4; k++) g += ((b >> (8 * k)) & 255) == 255; atomicAdd((unsigned long long*)cnt, 32ull); atomicAdd((unsigned long long*)cnt + 1, (unsigned long long)__popc(b)); atomicAdd((unsigned long long*)cnt + 2, 4ull); atomicAdd((unsigned long long*)cnt + 3, (unsigned long long)g); } } } }
// slot[token][k] = row of yd, or -1: computed on the CPU, whose weighted sums come in `cpu`
__global__ void b_moefin(const float* __restrict__ yd, const int* __restrict__ slot, const float* __restrict__ w, const float* __restrict__ cpu, const float* __restrict__ gamma, float eps, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) {
    __shared__ float red[24]; const int t = threadIdx.x; FORT(c, T) { float v = 0.f; NOUNROLL for (int k = 0; k < NU; k++) { const int r = slot[c * NU + k]; if (r >= 0) v += w[c * NU + k] * yd[(size_t)r * LAT + t]; } if (cpu) v += cpu[(size_t)c * LAT + t];
        const float a = wsum(v * v); if (!(t & 31)) red[t >> 5] = a; __syncthreads(); float s = 0.f; NOUNROLL for (int i = 0; i < 24; i++) s += red[i]; act_batch(v * rsqrtf(s / LAT + eps) * gamma[t], q, qs, c * (LAT / 32) + (t >> 5), a16); __syncthreads(); } }
