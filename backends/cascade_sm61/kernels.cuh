/* SPDX-License-Identifier: MPL-2.0 */ // kernels.cuh - Cascade 3 (nemotron_h_moe) on sm_61: everything except the weight GEMV / GEMM.
// Rows c of all per-token arrays: tokens of one sequence (prefill) or one token of each of nc sequences (decode).
#pragma once
#define NOUNROLL _Pragma("unroll 1")
#define UNROLL _Pragma("unroll")
#define LANE (threadIdx.x & 31)
#define FORU(u, n) for (int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); u < (n); u += gridDim.x * (blockDim.x >> 5))   // one warp per work unit
PGB_D float wsum(float v) { UNROLL for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); return v; }
PGB_D float wmax(float v) { UNROLL for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o)); return v; }
PGB_D float bsum(float v, float* red) { v = wsum(v); const int w = threadIdx.x >> 5, nw = blockDim.x >> 5; __syncthreads(); if (!LANE) red[w] = v; __syncthreads(); v = 0.f; NOUNROLL for (int i = 0; i < nw; i++) v += red[i]; __syncthreads(); return v; }
PGB_D float bmax(float v, float* red) { v = wmax(v); const int w = threadIdx.x >> 5, nw = blockDim.x >> 5; __syncthreads(); if (!LANE) red[w] = v; __syncthreads(); v = red[0]; NOUNROLL for (int i = 1; i < nw; i++) v = fmaxf(v, red[i]); __syncthreads(); return v; }
PGB_D float silu(float x) { return x / (1.f + __expf(-x)); }
PGB_D float softplus(float x) { return x > 20.f ? x : log1pf(__expf(x)); }

// X += output of the previous block; xn = rmsnorm(X) * gamma -> activations of the next one (xn itself only if asked for: the router)
struct Res { const float* o; int ks; const float* yd; const int* slot; const float* w; };   // o[c][part][E] and / or sum_k w[c][k] * yd[slot[c][k]][E] (slot null: row 6c + k)
__global__ void k_addnorm(float* __restrict__ X, Res u, const float* __restrict__ gamma, float eps, int T, uint4* __restrict__ q, float* __restrict__ qs, float* __restrict__ xn, int a16) {   // 672 threads x 4 values
    __shared__ float red[32]; const int t = threadIdx.x;
    NOUNROLL for (int c = blockIdx.x; c < T; c += gridDim.x) { float x[4], a = 0.f; int sl[NUSE]; float w[NUSE];
        if (u.yd) { UNROLL for (int k = 0; k < NUSE; k++) { sl[k] = u.slot ? u.slot[c * NUSE + k] : c * NUSE + k; w[k] = u.w[c * NUSE + k]; } }
        UNROLL for (int j = 0; j < 4; j++) { const int d = t + j * 672; float v = X[(size_t)c * E + d];
            if (u.o) { if (u.ks <= 2) { UNROLL for (int k = 0; k < 2; k++) if (k < u.ks) v += u.o[(size_t)(c * u.ks + k) * E + d]; } else NOUNROLL for (int k = 0; k < u.ks; k++) v += u.o[(size_t)(c * u.ks + k) * E + d]; }   // ks <= 2 in practice: loads of both parts issued together, same order of additions
            if (u.yd) { float y[NUSE]; UNROLL for (int k = 0; k < NUSE; k++) y[k] = u.yd[(size_t)sl[k] * E + d]; UNROLL for (int k = 0; k < NUSE; k++) v = fmaf(y[k], w[k], v); }
            x[j] = v; X[(size_t)c * E + d] = v; a = fmaf(v, v, a); }
        const float r = rsqrtf(bsum(a, red) / E + eps);
        UNROLL for (int j = 0; j < 4; j++) { const int d = t + j * 672; const float v = x[j] * r * gamma[d];   // unrolled: the 4 warp reductions of act_batch overlap (k_addnorm 5.9 -> 4.7 us, bit-identical)
 if (xn) xn[(size_t)c * E + d] = v; act_batch(v, q, qs, c * (E / 32) + (d >> 5), a16); } } }
// relu(y)^2 -> activations
__global__ void k_relu2(const float* __restrict__ y, int n, uint4* __restrict__ q, float* __restrict__ qs, int a16) { NOUNROLL FORU(u, n / 32) { const float v = fmaxf(y[(size_t)u * 32 + LANE], 0.f); act_batch(v * v, q, qs, u, a16); } }
// router: top 6 of sigmoid(logits) + bias (ties: lowest index first); weights = 2.5 * p / sum p
__global__ void k_route(const float* __restrict__ rl, const float* __restrict__ bias, float scale, int T, int* __restrict__ ids, float* __restrict__ w) {
    NOUNROLL FORU(u, T) { const float4 l = ((const float4*)(rl + (size_t)u * NEXP))[LANE], b = ((const float4*)bias)[LANE]; float p[4] = {l.x, l.y, l.z, l.w}, v[4]; UNROLL for (int j = 0; j < 4; j++) { p[j] = 1.f / (1.f + __expf(-p[j])); v[j] = p[j] + ((const float*)&b)[j]; }
        float sum = 0.f, mine = 0.f; int id_ = 0;
        NOUNROLL for (int k = 0; k < NUSE; k++) { float m = v[0]; int j = 0; UNROLL for (int q = 1; q < 4; q++) if (v[q] > m) { m = v[q]; j = q; }
            const float g = wmax(m); int id = m == g ? LANE * 4 + j : 1 << 20; UNROLL for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffff, id, o));
            float pv = 0.f; UNROLL for (int q = 0; q < 4; q++) if (id == LANE * 4 + q) { pv = p[q]; v[q] = -INFINITY; }
            pv = wsum(pv); sum += pv; if (LANE == k) { mine = pv; id_ = id; } }
        if (LANE < NUSE) { ids[(size_t)u * NUSE + LANE] = id_; w[(size_t)u * NUSE + LANE] = mine / fmaxf(sum, 6.103515625e-5f) * scale; } } }
template <class U> struct Quad; template <> struct Quad<float> { typedef float4 T; };
// fp32 matrix times nc vectors (decode: router)
__global__ void k_fgemv(const float* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int K, int N, int nc) { __shared__ float red[8];
    NOUNROLL for (int u = blockIdx.x; u < N * nc; u += gridDim.x) { const int r = u / nc, c = u % nc; const float4* w = (const float4*)(W + (size_t)r * K), *v = (const float4*)(x + (size_t)c * K); float a = 0.f;
        NOUNROLL for (int i = threadIdx.x; i < K / 4; i += blockDim.x) { const float4 p = w[i], z = v[i]; a = fmaf(p.x, z.x, a); a = fmaf(p.y, z.y, a); a = fmaf(p.z, z.z, a); a = fmaf(p.w, z.w, a); }
        a = bsum(a, red); if (threadIdx.x == 0) y[c * N + r] = a; } }

// ---- Mamba-2. Y rows: [z DI | xBC XBC | dt NHS]. hist: the 3 last xBC rows of a sequence, oldest first ----
struct SeqP { float* p[4]; };
// causal conv + bias + silu -> cv[c] = [x DI | B 8 x 128 | C 8 x 128]
__global__ void k_conv(const float* __restrict__ Y, SeqP hist, int nseq, const float4* __restrict__ cw, const float* __restrict__ cb, int T, float* __restrict__ cv) {   // nseq > 1: one token per row, own history
    NOUNROLL FORU(u, T * (XBC / 32)) { const int c = u / (XBC / 32), d = u % (XBC / 32) * 32 + LANE; const float4 w = cw[d]; const float* y = Y + (size_t)c * PIN + DI + d; const float x0 = y[0]; float x1, x2, x3;
        if (nseq > 1 || T == 1) { float* h = hist.p[c] + d; x3 = h[0]; x2 = h[XBC]; x1 = h[2 * XBC]; h[0] = x2; h[XBC] = x1; h[2 * XBC] = x0; }
        else { const float* h = hist.p[0] + d; x1 = c >= 1 ? *(y - PIN) : h[(2 + c) * XBC]; x2 = c >= 2 ? *(y - 2 * PIN) : h[(1 + c) * XBC]; x3 = c >= 3 ? *(y - 3 * PIN) : h[c * XBC]; }
        cv[(size_t)c * XBC + d] = silu(x3 * w.x + x2 * w.y + x1 * w.z + x0 * w.w + cb[d]); } }
__global__ void k_hist(const float* __restrict__ Y, float* __restrict__ h, int T) {   // after a batch of T >= 2 tokens
    NOUNROLL FORU(u, XBC / 32) { const int d = u * 32 + LANE; float v[3]; UNROLL for (int k = 0; k < 3; k++) { const int c = T - 3 + k; v[k] = c >= 0 ? Y[(size_t)c * PIN + DI + d] : h[(3 + c) * XBC + d]; } UNROLL for (int k = 0; k < 3; k++) h[k * XBC + d] = v[k]; } }
// state S[head][128 (n)][64 (i)]: S = a S + B[n] x[i] dt;  y[i] = sum_n S C[n] + d x[i]. Nothing feeds back from y, so every thread keeps its 32 state values
// (32 n for one i) in registers over the whole batch and the sums over the 4 warps of an i are done once per TB tokens.
// Rows: sequence s, token t -> row s + t (either one sequence or one token).
enum { TB = 8 };
__global__ void __launch_bounds__(256) k_ssm(const float* __restrict__ cv, const float* __restrict__ Y, SeqP st, int nseq, int T, const float* __restrict__ A, const float* __restrict__ dtb, const float* __restrict__ sd, float* __restrict__ o) {   // blocks: NHS per sequence
    __shared__ float4 sb[TB][DST / 4], sc[TB][DST / 4]; __shared__ float sx[TB][HD], ps[4][TB][HD]; __shared__ float2 sa[TB]; const int t = threadIdx.x, l = t & 31, w = t >> 5, h = blockIdx.x % NHS, s = blockIdx.x / NHS, g = h / (NHS / NGR), i = (w & 1) * 32 + l, n0 = (w >> 1) * 32;
    float z[32]; float* Sv = st.p[s] + (size_t)h * DST * HD + n0 * HD + i;
    UNROLL for (int n = 0; n < 32; n++) z[n] = Sv[n * HD];
    float D = 1.f; const float dd = sd[h];
    NOUNROLL for (int c0 = 0; c0 < T; c0 += TB) { const int nt = min((int)TB, T - c0); const size_t r0 = s + c0; __syncthreads();
        NOUNROLL for (int k = t; k < nt * 64; k += 256) { const int c = k >> 6, e = k & 63; const float4 v = ((const float4*)(cv + (r0 + c) * XBC + DI + (e < 32 ? 0 : NGR * DST) + g * DST))[e & 31]; (e < 32 ? sb : sc)[c][e & 31] = v; }
        NOUNROLL for (int k = t; k < nt * HD; k += 256) sx[k / HD][k % HD] = cv[(r0 + k / HD) * XBC + h * HD + k % HD];
        if (t < nt) { const float dt = softplus(Y[(r0 + t) * PIN + DI + XBC + h] + dtb[h]); sa[t] = make_float2(__expf(A[h] * dt), dt); }
        __syncthreads(); float y[TB];
        NOUNROLL for (int c = 0; c < nt; c++) { const float2 a = sa[c]; D *= a.x;
            if (D < 1e-12f) { UNROLL for (int n = 0; n < 32; n++) z[n] *= D; D = 1.f; }
            const float x = sx[c][i] * a.y * (1.f / D); float y0 = 0.f, y1 = 0.f;
            UNROLL for (int n = 0; n < 8; n++) { const float4 b = sb[c][w / 2 * 8 + n], k = sc[c][w / 2 * 8 + n]; float* v = z + 4 * n;
                v[0] = fmaf(b.x, x, v[0]); v[1] = fmaf(b.y, x, v[1]); v[2] = fmaf(b.z, x, v[2]); v[3] = fmaf(b.w, x, v[3]);
                y0 = fmaf(v[0], k.x, y0); y1 = fmaf(v[1], k.y, y1); y0 = fmaf(v[2], k.z, y0); y1 = fmaf(v[3], k.w, y1); }
            ps[w >> 1][c][i] = (y0 + y1) * D; }
        __syncthreads();
        NOUNROLL for (int k = t; k < nt * HD; k += 256) { const int c = k / HD, e = k % HD; o[(r0 + c) * DI + h * HD + e] = (ps[0][c][e] + ps[1][c][e]) + (ps[2][c][e] + ps[3][c][e]) + dd * sx[c][e]; } }
    UNROLL for (int n = 0; n < 32; n++) Sv[n * HD] = z[n] * D; }
// y * silu(z), RMS norm over groups of 512 -> activations of ssm_out
__global__ void k_ssmout(const float* __restrict__ o, const float* __restrict__ Y, const float* __restrict__ nw, float eps, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) {   // 256 threads x 2
    __shared__ float red[8]; const int t = threadIdx.x;
    NOUNROLL for (int b = blockIdx.x; b < T * NGR; b += gridDim.x) { const int c = b / NGR, g = b % NGR; float v[2], a = 0.f;
        UNROLL for (int j = 0; j < 2; j++) { const int d = g * 512 + j * 256 + t; v[j] = o[(size_t)c * DI + d] * silu(Y[(size_t)c * PIN + d]); a += v[j] * v[j]; }
        const float r = rsqrtf(bsum(a, red) / 512 + eps);
        UNROLL for (int j = 0; j < 2; j++) { const int d = g * 512 + j * 256 + t; act_batch(v[j] * r * nw[d], q, qs, c * (DI / 32) + (d >> 5), a16); } } }

// ---- attention: no positions (NoPE), 32 heads, 2 KV heads of 128. Cache [pos][kh][128] fp16 ----
struct KvP { __half *k[4], *v[4]; int pos[4]; };
__global__ void k_kvput(const float* __restrict__ kv, KvP a, int nseq, int T) {   // kv[c] = [k 256 | v 256]
    NOUNROLL FORU(u, T * 8) { const int c = u / 8, d = u % 8 * 32 + LANE, s = nseq > 1 ? c : 0; const size_t p = ((size_t)a.pos[s] + (nseq > 1 ? 0 : c)) * 256 + d; a.k[s][p] = __float2half(kv[(size_t)c * 512 + d]); a.v[s][p] = __float2half(kv[(size_t)c * 512 + 256 + d]); } }
// one query token per sequence; block = (KV head, range of positions): 16 heads x 16 threads, partial softmax
__global__ void __launch_bounds__(256) k_dattn(const float* __restrict__ q, KvP a, int nsplit, float scale, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    enum { G = 16, DPT = 8, KCH = 32 }; __shared__ __half2 sk[KCH][64], sv[KCH][64]; const int c = blockIdx.x / (2 * nsplit), kh = blockIdx.x / nsplit % 2, sp = blockIdx.x % nsplit, t = threadIdx.x, qi = t / 16, part = t % 16, hq = kh * G + qi;
    const int n = a.pos[c] + 1, L = ((n + nsplit - 1) / nsplit + KCH - 1) / KCH * KCH, s0 = sp * L, s1 = min(n, s0 + L); const __half* kc = a.k[c] + kh * 128, *vc = a.v[c] + kh * 128; float qv[DPT], acc[DPT];
    UNROLL for (int i = 0; i < DPT; i++) { qv[i] = q[(size_t)c * 4096 + hq * 128 + part * DPT + i] * scale; acc[i] = 0.f; }
    float m = -INFINITY, l = 0.f;
    NOUNROLL for (int c0 = s0; c0 < s1; c0 += KCH) { const int nk = min((int)KCH, s1 - c0); __syncthreads();
        NOUNROLL for (int i = t; i < nk * 64; i += 256) { const size_t b = (size_t)(c0 + i / 64) * 128 + i % 64; sk[i / 64][i % 64] = ((const __half2*)kc)[b]; sv[i / 64][i % 64] = ((const __half2*)vc)[b]; }
        __syncthreads(); float s[KCH], cm = m;
        _Pragma("unroll 4") for (int j = 0; j < KCH; j++) { float v = 0.f; UNROLL for (int i = 0; i < DPT; i += 2) { const float2 k = __half22float2(sk[j][(part * DPT + i) / 2]); v += qv[i] * k.x + qv[i + 1] * k.y; }
            UNROLL for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o); s[j] = j < nk ? v : -INFINITY; cm = fmaxf(cm, s[j]); }
        const float r = __expf(m - cm); l *= r; UNROLL for (int i = 0; i < DPT; i++) acc[i] *= r;
        _Pragma("unroll 4") for (int j = 0; j < KCH; j++) if (j < nk) { const float w = __expf(s[j] - cm); l += w; UNROLL for (int i = 0; i < DPT; i += 2) { const float2 v = __half22float2(sv[j][(part * DPT + i) / 2]); acc[i] = fmaf(w, v.x, acc[i]); acc[i + 1] = fmaf(w, v.y, acc[i + 1]); } }
        m = cm; }
    const size_t p = ((size_t)c * 32 + hq) * nsplit + sp; if (part == 0) { pm[p] = m; pl[p] = l; } UNROLL for (int i = 0; i < DPT; i++) pacc[p * 128 + part * DPT + i] = acc[i]; }
// The same, limited by arithmetic instead of shared memory (~29 words per clock and SM): a thread holds 8 dimensions of H query heads, so every key /
// value loaded once serves H heads. 16 dot products are summed in 15 shuffles (thread i ends up with the score of key i), weights come by shuffle.
// one butterfly step of k_dattn3 with a compile-time width: the runtime-bound inner loop was not unrolled, so v[][16] lived in local memory
// inside the key loop (112 LDL/STL per pass). Same operations, same order: bit-identical, 35-58 % faster.
template <int O> __device__ __forceinline__ void bfly3(float* v, int part) { const bool up = part & O;
    UNROLL for (int i = 0; i < O; i++) { const float lo = v[i], hi = v[i + O]; v[i] = (up ? hi : lo) + __shfl_xor_sync(0xffffffff, up ? lo : hi, O); } }
template<int H> __global__ void __launch_bounds__(256 / H) k_dattn3(const float* __restrict__ q, KvP a, int nsplit, float scale, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    enum { NT = 256 / H, KCH = 16, LD = KCH * 16 / NT }; __shared__ float4 buf[KCH][32]; const int c = blockIdx.x / (2 * nsplit), kh = blockIdx.x / nsplit % 2, sp = blockIdx.x % nsplit, t = threadIdx.x, part = t % 16, h0 = kh * 16 + t / 16 * H, hi16 = t & 16, e = part * 2;
    const int n = a.pos[c] + 1, L = ((n + nsplit - 1) / nsplit + KCH - 1) / KCH * KCH, s0 = sp * L, s1 = min(n, s0 + L); const uint4* kc = (const uint4*)(a.k[c] + kh * 128), *vc = (const uint4*)(a.v[c] + kh * 128); float qv[H][8], acc[H][8], m[H], l[H];
    UNROLL for (int h = 0; h < H; h++) { m[h] = -INFINITY; l[h] = 0.f; UNROLL for (int i = 0; i < 8; i++) { qv[h][i] = q[(size_t)c * 4096 + (h0 + h) * 128 + part * 8 + i] * scale; acc[h][i] = 0.f; } }
    auto fill = [&](const uint4* x, int c0) { UNROLL for (int i = 0; i < LD; i++) { const int u = i * NT + t, j = u / 16, d = u % 16; float4 f0 = make_float4(0.f, 0.f, 0.f, 0.f), f1 = f0;
        if (c0 + j < s1) { const uint4 w = x[(size_t)(c0 + j) * 32 + d]; const float2 A = __half22float2(*(const __half2*)&w.x), B = __half22float2(*(const __half2*)&w.y), C = __half22float2(*(const __half2*)&w.z), D = __half22float2(*(const __half2*)&w.w); f0 = make_float4(A.x, A.y, B.x, B.y); f1 = make_float4(C.x, C.y, D.x, D.y); }
        buf[j][2 * d] = f0; buf[j][2 * d + 1] = f1; } };
    NOUNROLL for (int c0 = s0; c0 < s1; c0 += KCH) { __syncthreads(); fill(kc, c0); __syncthreads(); float v[H][16], w[H];
        UNROLL for (int j = 0; j < 16; j++) { const float4 x = buf[j][e], y = buf[j][e + 1];
            UNROLL for (int h = 0; h < H; h++) { const float* g = qv[h]; float r = g[0] * x.x; r = fmaf(g[1], x.y, r); r = fmaf(g[2], x.z, r); r = fmaf(g[3], x.w, r); r = fmaf(g[4], y.x, r); r = fmaf(g[5], y.y, r); r = fmaf(g[6], y.z, r); v[h][j] = fmaf(g[7], y.w, r); } }
        UNROLL for (int h = 0; h < H; h++) { bfly3<8>(v[h], part); bfly3<4>(v[h], part); bfly3<2>(v[h], part); bfly3<1>(v[h], part);
            const float s = c0 + part < s1 ? v[h][0] : -INFINITY; float cm = s; UNROLL for (int o = 8; o; o >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffff, cm, o)); cm = fmaxf(cm, m[h]);
            const float r = __expf(m[h] - cm); w[h] = __expf(s - cm); l[h] = l[h] * r + w[h]; m[h] = cm; UNROLL for (int i = 0; i < 8; i++) acc[h][i] *= r; }
        __syncthreads(); fill(vc, c0); __syncthreads();
        UNROLL for (int j = 0; j < 16; j++) { const float4 x = buf[j][e], y = buf[j][e + 1];
            UNROLL for (int h = 0; h < H; h++) { const float u = __shfl_sync(0xffffffff, w[h], hi16 | j); float* g = acc[h]; g[0] = fmaf(u, x.x, g[0]); g[1] = fmaf(u, x.y, g[1]); g[2] = fmaf(u, x.z, g[2]); g[3] = fmaf(u, x.w, g[3]); g[4] = fmaf(u, y.x, g[4]); g[5] = fmaf(u, y.y, g[5]); g[6] = fmaf(u, y.z, g[6]); g[7] = fmaf(u, y.w, g[7]); } } }
    UNROLL for (int h = 0; h < H; h++) { UNROLL for (int o = 8; o; o >>= 1) l[h] += __shfl_xor_sync(0xffffffff, l[h], o); const size_t p = ((size_t)c * 32 + h0 + h) * nsplit + sp; if (part == 0) { pm[p] = m[h]; pl[p] = l[h]; } UNROLL for (int i = 0; i < 8; i++) pacc[p * 128 + part * 8 + i] = acc[h][i]; } }
__global__ void k_dattn_fin(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc, int nsplit, uint4* __restrict__ q, float* __restrict__ qs) {   // block = head of a sequence, 128 threads
    const int d = threadIdx.x; const size_t b = (size_t)blockIdx.x * nsplit; float m = -INFINITY, l = 0.f, o = 0.f; NOUNROLL for (int s = 0; s < nsplit; s++) m = fmaxf(m, pm[b + s]);
    NOUNROLL for (int s = 0; s < nsplit; s++) if (pm[b + s] != -INFINITY) { const float w = __expf(pm[b + s] - m); l += w * pl[b + s]; o += w * pacc[(b + s) * 128 + d]; }
    act_store(o / l, q, qs, blockIdx.x * 4 + (d >> 5)); }
__global__ void k_act(const float* __restrict__ y, int n, uint4* __restrict__ q, float* __restrict__ qs, int a16) { NOUNROLL FORU(u, n / 32) act_batch(y[(size_t)u * 32 + LANE], q, qs, u, a16); }
__global__ void k_argmax(const float* __restrict__ l, int n, float* __restrict__ pv, int* __restrict__ out) {
    const int per = (n + gridDim.x - 1) / gridDim.x, lo = blockIdx.x * per, hi = min(n, lo + per); __shared__ float red[8]; __shared__ int who; float m = -INFINITY; int id = 1 << 30;
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) if (l[i] > m) { m = l[i]; id = i; } const float b = bmax(m, red); who = 1 << 30; __syncthreads(); if (m == b) atomicMin(&who, id); __syncthreads(); if (threadIdx.x == 0) { pv[blockIdx.x] = b; out[blockIdx.x] = who; } }
