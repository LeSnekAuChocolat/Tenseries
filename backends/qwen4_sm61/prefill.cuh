/* SPDX-License-Identifier: MPL-2.0 */ // prefill.cuh - batched prompt processing (T tokens of one sequence) and the attention kernels shared with decode.
// All per-token arrays are token-major. Included by qwen4.cu after its enums and helpers.
#pragma once
#define FORU(u, n) for (int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); u < (n); u += gridDim.x * (blockDim.x >> 5))   // one warp per work unit
#define LANE (threadIdx.x & 31)
__global__ void p_embed(const float* __restrict__ e, int est, int T, float* __restrict__ X) { NOUNROLL FORU(u, T * (E / 32)) { const int c = u / (E / 32), d = u % (E / 32) * 32 + LANE; const float v = e[(size_t)c * est + d]; for (int s = 0; s < HC; s++) X[(size_t)c * HD + s * E + d] = v; } }
// X[c][s] += inj[c][s] * out[c]; out = o[c] (KO = 1) or the weighted sum of the 8 expert rows + sigmoid(g2) * shared expert (KO = 8).
// The last 4 rows of the hc_down matrix (stream weights, wi as floats) are multiplied here: pi = partial sums per record.
// Then gamma * X -> activations, partial sums of squares -> ss[c][s][64] (p_rs turns them into the RMS factors)
struct PUpd { const float* o; const int* slot; const float* wo; const float* o2; const float* g2; const float* inj; };
template <int KO> __global__ void p_update(float* __restrict__ X, PUpd p, const float* __restrict__ gamma, int T, uint4* __restrict__ q, float* __restrict__ qs, float* __restrict__ ss, const float4* __restrict__ wi, float4* __restrict__ pi, int a16) {
    NOUNROLL FORU(u, T * (E / 32)) { const int c = u / (E / 32), db = u % (E / 32), d = db * 32 + LANE; float v = 0.f, xv[HC], in[HC];   // KO = 8: all loads first, one round trip instead of one per stream (slower for KO = 1)
        if (KO == 8)
#pragma unroll
        for (int s = 0; s < HC; s++) { xv[s] = X[(size_t)c * HD + s * E + d]; in[s] = p.inj[c * HC + s]; }
        if (KO == 1) v = p.o[(size_t)c * E + d];
        if (KO == 8) { float a[8], b[8];
#pragma unroll
            for (int k = 0; k < 8; k++) { a[k] = p.o[(size_t)p.slot[c * 8 + k] * E + d]; b[k] = p.wo[c * 8 + k]; }
            v = p.o2[(size_t)c * E + d] * sigm(p.g2[c]);
#pragma unroll
            for (int k = 0; k < 8; k++) v = fmaf(a[k], b[k], v); }
        NOUNROLL for (int s = 0; s < HC; s++) { float x, ix = 0.f; if (KO == 8) { x = xv[0]; ix = in[0]; xv[0] = xv[1]; xv[1] = xv[2]; xv[2] = xv[3]; in[0] = in[1]; in[1] = in[2]; in[2] = in[3]; } else { x = X[(size_t)c * HD + s * E + d]; if (KO) ix = p.inj[c * HC + s]; } if (KO) { x = fmaf(ix, v, x); X[(size_t)c * HD + s * E + d] = x; }
            if (gamma) { const int rec = (c * HC + s) * (E / 32) + db; const float g = x * gamma[s * E + d]; act_batch(g, q, qs, rec, a16); const float a = wsum(x * x); const float4 k = wi[s * E + d]; const bool h = LANE & 16, h2 = LANE & 8;   // transposed sum of the 4 products: 6 shuffles, results in lanes 0, 8, 16, 24
                float a1 = (h ? k.z : k.x) * g, b1 = (h ? k.w : k.y) * g; a1 += __shfl_xor_sync(0xffffffff, (h ? k.x : k.z) * g, 16); b1 += __shfl_xor_sync(0xffffffff, (h ? k.y : k.w) * g, 16);
                float i = h2 ? b1 : a1; i += __shfl_xor_sync(0xffffffff, h2 ? a1 : b1, 8);
#pragma unroll
                for (int o = 4; o; o >>= 1) i += __shfl_xor_sync(0xffffffff, i, o);
                if (!(LANE & 7)) ((float*)(pi + rec))[LANE >> 3] = i; if (LANE == 0) ss[rec] = a; } } } }
__global__ void p_rs(const float* __restrict__ ss, float eps, int T, float* __restrict__ qs, float* __restrict__ rs, const float4* __restrict__ pi, float4* __restrict__ ps) {   // RMS factor per stream, applied to the activation scales
    FORU(u, T * HC) { const size_t o = (size_t)u * (E / 32) + LANE; const float r = rsqrtf(wsum(ss[o] + ss[o + 32]) / E + eps); if (LANE == 0) rs[u] = r; qs[o] *= r; qs[o + 32] *= r; const float4 a = pi[o], b = pi[o + 32]; const float4 v = make_float4(wsum(a.x + b.x) * r, wsum(a.y + b.y) * r, wsum(a.z + b.z) * r, wsum(a.w + b.w) * r); if (LANE == 0) ps[u] = v; } }
__global__ void p_lo(const float* __restrict__ lo, const float4* __restrict__ ps, int T, uint4* __restrict__ q, float* __restrict__ qs, float* __restrict__ inj, int a16) {
    FORU(u, T * (LR / 32)) { const int c = u / (LR / 32), b = u % (LR / 32); act_batch(silu(lo[(size_t)c * (LR + HC) + b * 32 + LANE] * (1.f / HC)), q, qs, u, a16);
        if (b == 0 && LANE < HC) { float v = 0.f; for (int s = 0; s < HC; s++) v += ((const float*)(ps + c * HC + s))[LANE]; inj[c * HC + LANE] = 2.f * sigm(v * (1.f / HC)); } } }
__global__ void p_mix(const float* __restrict__ X, const float* __restrict__ gamma, const float* __restrict__ rs, const float* __restrict__ gate, int T, float* __restrict__ mix, uint4* __restrict__ q, float* __restrict__ qs, int a16) {
    FORU(u, T * (E / 32)) { const int c = u / (E / 32), d = u % (E / 32) * 32 + LANE; float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; s++) v += X[(size_t)c * HD + s * E + d] * gamma[s * E + d] * rs[c * HC + s] * sigm(gate[(size_t)c * HD + (d >> 2) * 16 + s * 4 + (d & 3)]);
        v *= 1.f / HC; mix[(size_t)c * E + d] = v; act_batch(v, q, qs, u, a16); } }
// top NUSE of NEXP router logits for T tokens, a warp per token: 8 rounds of "largest value left, lowest index first" (same order as k_route)
__global__ void p_route(const float* __restrict__ rl, int T, int* __restrict__ ids, float* __restrict__ w) {
    FORU(u, T) { const float4* r = (const float4*)(rl + (size_t)u * NEXP); const float4 a = r[LANE], b = r[LANE + 32]; float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; float top = 0.f, sum = 0.f, mine = 0.f;
        // value of lane l, register j: index l * 4 + j (j < 4), 128 + l * 4 + j - 4
        NOUNROLL for (int k = 0; k < NUSE; k++) { float m = v[0]; int j = 0;
#pragma unroll
            for (int q = 1; q < 8; q++) if (v[q] > m) { m = v[q]; j = q; }
            const float g = wmax(m); int id = m == g ? LANE * 4 + (j & 3) + (j >> 2) * 128 : 1 << 20;
#pragma unroll
            for (int o = 16; o; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffff, id, o));
            if (((id & 127) >> 2) == LANE) { const int h = (id & 3) + (id >> 7) * 4;
#pragma unroll
                for (int q = 0; q < 8; q++) if (q == h) v[q] = -INFINITY; }
            if (k == 0) top = g; const float e = __expf(g - top); sum += e; if (LANE == k) { ids[(size_t)u * NUSE + k] = id; mine = e; } }
        if (LANE < NUSE) w[(size_t)u * NUSE + LANE] = mine / sum; } }
// the same from the 16 bit activations: their scales already contain the RMS factors (half the memory traffic)
__global__ void p_mix16(const int16_t* __restrict__ x, const float* __restrict__ xs, const float* __restrict__ gate, int T, float* __restrict__ mix, uint4* __restrict__ q, float* __restrict__ qs) {
    FORU(u, T * (E / 32)) { const int c = u / (E / 32), b = u % (E / 32), d = b * 32 + LANE; float v = 0.f;
#pragma unroll
        for (int s = 0; s < HC; s++) v += (float)x[(size_t)c * HD + s * E + d] * xs[(size_t)c * (HD / 32) + s * (E / 32) + b] * sigm(gate[(size_t)c * HD + (d >> 2) * 16 + s * 4 + (d & 3)]);
        v *= 1.f / HC; mix[(size_t)c * E + d] = v; act_batch(v, q, qs, u, 1); } }
// ---- gated delta net. Y = [3 earlier rows | T rows] of QKV + ZD values ----
// p_conv: causal conv + silu for q, k, v; q and k normalised; kq = k . q.  out[c] = [q 16x128 | k 16x128 | v 32x128]
__global__ void p_conv(const float* __restrict__ Y, const float* __restrict__ cw, float eps, int T, float* __restrict__ out, float* __restrict__ kq) {   // block of 256: q (4 warps) and k (4 warps) of one head, or two v heads
    __shared__ float red[8], sh[2 * SD]; const int t = threadIdx.x; enum { RW = QKV + ZD };
    for (int b = blockIdx.x; b < T * (SHK + SHV / 2); b += gridDim.x) { const int c = b / (SHK + SHV / 2), h = b % (SHK + SHV / 2);
        const int ch = h < SHK ? (t < SD ? h * SD + t : (SHK + h) * SD + t - SD) : (2 * SHK + 2 * (h - SHK)) * SD + t; const float4 w = ((const float4*)cw)[ch]; const float* y = Y + (size_t)c * RW + ch;
        float x = silu(y[0] * w.x + y[RW] * w.y + y[2 * RW] * w.z + y[3 * RW] * w.w);
        if (h < SHK) { const float a = wsum(x * x); __syncthreads(); if (LANE == 0) red[t >> 5] = a; __syncthreads(); const float* p = red + (t < SD ? 0 : 4); x *= rsqrtf(p[0] + p[1] + p[2] + p[3] + eps); sh[t] = x; __syncthreads();
            const float d = bsum(t < SD ? sh[t] * sh[t + SD] : 0.f, red); if (t == 0) kq[c * SHK + h] = d; }
        out[(size_t)c * QKV + ch] = x; } }
// p_gdn: the state columns are independent: s1_j = sum_i S_ij k_i etc. Block = 32 columns of one head; warp = a quarter of the 128 rows (so its loads
// of k and q are broadcasts, 4x cheaper than four different addresses), lane = column. 32 state values per thread stay in registers over the whole
// batch. Same pending rank-1 update as k_gdn, so decode continues from the stored state.
__global__ void p_gdn(const float* __restrict__ cv, const float* __restrict__ kq, const float* __restrict__ ba, const float* __restrict__ dtb, const float* __restrict__ sa, int T, float* __restrict__ S, float* __restrict__ pend, float* __restrict__ o) {   // 128 threads
    enum { TB = 8, G = SD / 4 }; __shared__ float4 sk[TB + 1][G], sq[TB][G]; __shared__ float2 ps[2][4][32]; __shared__ float sv[TB][32], sg[TB], sb[TB], sn[TB]; const int t = threadIdx.x, l = t & 31, w = t >> 5, v = blockIdx.x >> 2, hk = v % SHK, col = (blockIdx.x & 3) * 32 + l;
    float z[32]; float* Sv = S + (size_t)v * SD * SD + (size_t)w * 32 * SD + col;
#pragma unroll
    for (int i = 0; i < 32; i++) z[i] = Sv[i * SD];
    float del = pend[v * 2 * SD + SD + col]; if (t < G) sk[TB][t] = ((const float4*)(pend + v * 2 * SD))[t];
    NOUNROLL for (int c0 = 0; c0 < T; c0 += TB) { const int n = min((int)TB, T - c0); __syncthreads();
        if (t < G) sk[0][t] = sk[TB][t]; __syncthreads();
        NOUNROLL for (int i = t; i < n * G; i += 128) { const int c = i / G, e = i % G; const float4* p = (const float4*)(cv + (size_t)(c0 + c) * QKV + hk * SD) + e; const float4 a = p[0], b = p[SHK * G]; sq[c][e] = a; sk[c + 1][e] = b; }
        NOUNROLL for (int i = t; i < n * 32; i += 128) sv[i >> 5][l] = cv[(size_t)(c0 + (i >> 5)) * QKV + (2 * SHK + v) * SD + col];
        if (t < n) { const float* b = ba + (size_t)(c0 + t) * 64; const float u = b[SHV + v] + dtb[v]; sg[t] = __expf((log1pf(__expf(-fabsf(u))) + fmaxf(u, 0.f)) * sa[v]); sb[t] = sigm(b[v]); sn[t] = kq[(c0 + t) * SHK + hk]; }
        __syncthreads();
        // the decay g multiplies the whole state: kept as one factor D within the chunk (state = D * z), so an update is one FMA per value
        float D = 1.f;
        NOUNROLL for (int c = 0; c < n; c++) { const float g = sg[c], dl = del * (1.f / D); float s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f; D *= g;
#pragma unroll
            for (int i = 0; i < 8; i++) { const float4 a = sk[c][w * 8 + i], k = sk[c + 1][w * 8 + i], q = sq[c][w * 8 + i]; float* x = z + 4 * i;
                x[0] = fmaf(a.x, dl, x[0]); x[1] = fmaf(a.y, dl, x[1]); x[2] = fmaf(a.z, dl, x[2]); x[3] = fmaf(a.w, dl, x[3]);
                s1 = fmaf(x[0], k.x, s1); s2 = fmaf(x[0], q.x, s2); s3 = fmaf(x[1], k.y, s3); s4 = fmaf(x[1], q.y, s4); s1 = fmaf(x[2], k.z, s1); s2 = fmaf(x[2], q.z, s2); s3 = fmaf(x[3], k.w, s3); s4 = fmaf(x[3], q.w, s4); }
            float2* P = &ps[c & 1][0][l]; P[w * 32] = make_float2((s1 + s3) * D, (s2 + s4) * D); __syncthreads();   // two buffers: the next token's sums never overwrite sums still being read
            const float2 a = P[0], b = P[32], d = P[64], e = P[96]; s1 = (a.x + b.x) + (d.x + e.x); s2 = (a.y + b.y) + (d.y + e.y);
            del = (sv[c][l] - s1) * sb[c]; if (w == 0) o[(size_t)(c0 + c) * ZD + v * SD + col] = (s2 + del * sn[c]) * 0.08838834764831845f;
            if (c == n - 1 || D < 1e-12f) {
#pragma unroll
                for (int i = 0; i < 32; i++) z[i] *= D;
                D = 1.f; } } }
#pragma unroll
    for (int i = 0; i < 32; i++) Sv[i * SD] = z[i];
    if (w == 0) pend[v * 2 * SD + SD + col] = del; }   // the pending keys are written afterwards (p_pendk): the 8 blocks of a head read them at different times
// p_gdn8: the same with a warp per 8 columns, independent of the other warps (no barrier per token). Lane l holds rows 4l..4l+3, so k and q are contiguous
// loads; register j holds column j ^ (l & 7). With this order the sums over the lanes are plain exchanges: register j takes register j + m of lane l ^ m.
template <int WB> __global__ void __launch_bounds__(WB * 32) p_gdn8(const float* __restrict__ cv, const float* __restrict__ kq, const float* __restrict__ ba, const float* __restrict__ dtb, const float* __restrict__ sa, int T, float* __restrict__ S, float* __restrict__ pend, float* __restrict__ o) {
    enum { TB = 8, G = SD / 4, NT = WB * 32, NB = SD / 8 / WB }; __shared__ float4 sk[TB + 1][G], sq[TB][G], sc[TB]; __shared__ float sv[TB][WB * 8]; const int t = threadIdx.x, l = t & 31, w = t >> 5, v = blockIdx.x / NB, hk = v % SHK, cb = blockIdx.x % NB * WB * 8, x7 = l & 7;
    float z[4][8], dl[8]; float* Sv = S + (size_t)v * SD * SD + (size_t)l * 4 * SD + cb + w * 8; float* pv = pend + v * 2 * SD;
#pragma unroll
    for (int i = 0; i < 32; i++) z[i >> 3][i & 7] = Sv[(i >> 3) * SD + ((i & 7) ^ x7)];
#pragma unroll
    for (int j = 0; j < 8; j++) dl[j] = pv[SD + cb + w * 8 + (j ^ x7)];
    NOUNROLL for (int i = t; i < G; i += NT) sk[TB][i] = ((const float4*)pv)[i];
    NOUNROLL for (int c0 = 0; c0 < T; c0 += TB) { const int n = min((int)TB, T - c0); __syncthreads();
        NOUNROLL for (int i = t; i < G; i += NT) sk[0][i] = sk[TB][i]; __syncthreads();
        NOUNROLL for (int i = t; i < n * G; i += NT) { const int c = i / G, e = i % G; const float4* p = (const float4*)(cv + (size_t)(c0 + c) * QKV + hk * SD) + e; const float4 a = p[0], b = p[SHK * G]; sq[c][e] = a; sk[c + 1][e] = b; }
        NOUNROLL for (int i = t; i < n * WB * 8; i += NT) sv[i / (WB * 8)][i % (WB * 8)] = cv[(size_t)(c0 + i / (WB * 8)) * QKV + (2 * SHK + v) * SD + cb + i % (WB * 8)];
        if (t < n) { const float* b = ba + (size_t)(c0 + t) * 64; const float u = b[SHV + v] + dtb[v]; sc[t] = make_float4(__expf((log1pf(__expf(-fabsf(u))) + fmaxf(u, 0.f)) * sa[v]), sigm(b[v]), kq[(c0 + t) * SHK + hk], 0.f); }
        __syncthreads(); float D = 1.f, iD = 1.f;   // state = D * z
        NOUNROLL for (int c = 0; c < n; c++) { const float4 a = sk[c][l], k = sk[c + 1][l], q = sq[c][l], pr = sc[c]; float s1[8], s2[8]; D *= pr.x;
#pragma unroll
            for (int j = 0; j < 8; j++) { const float d = dl[j] * iD; z[0][j] = fmaf(a.x, d, z[0][j]); z[1][j] = fmaf(a.y, d, z[1][j]); z[2][j] = fmaf(a.z, d, z[2][j]); z[3][j] = fmaf(a.w, d, z[3][j]);
                s1[j] = fmaf(z[3][j], k.w, fmaf(z[2][j], k.z, fmaf(z[1][j], k.y, z[0][j] * k.x))); s2[j] = fmaf(z[3][j], q.w, fmaf(z[2][j], q.z, fmaf(z[1][j], q.y, z[0][j] * q.x))); }
#pragma unroll
            for (int m = 4; m; m >>= 1)
#pragma unroll
                for (int j = 0; j < m; j++) { s1[j] += __shfl_xor_sync(0xffffffff, s1[j + m], m); s2[j] += __shfl_xor_sync(0xffffffff, s2[j + m], m); }
            float x = s1[0], y = s2[0]; x += __shfl_xor_sync(0xffffffff, x, 8); y += __shfl_xor_sync(0xffffffff, y, 8); x += __shfl_xor_sync(0xffffffff, x, 16); y += __shfl_xor_sync(0xffffffff, y, 16);
            const float d = (sv[c][w * 8 + x7] - x * D) * pr.y; if (l < 8) o[(size_t)(c0 + c) * ZD + v * SD + cb + w * 8 + l] = (y * D + d * pr.z) * 0.08838834764831845f;
            dl[0] = d;
#pragma unroll
            for (int m = 1; m < 8; m <<= 1)
#pragma unroll
                for (int j = 0; j < m; j++) dl[j + m] = __shfl_xor_sync(0xffffffff, dl[j], m);
            if (c == n - 1 || D < 1e-12f) {
#pragma unroll
                for (int i = 0; i < 32; i++) z[i >> 3][i & 7] *= D;
                D = 1.f; iD = 1.f; } else iD = 1.f / D; } }
#pragma unroll
    for (int i = 0; i < 32; i++) Sv[(i >> 3) * SD + ((i & 7) ^ x7)] = z[i >> 3][i & 7];
    if (l < 8) pv[SD + cb + w * 8 + l] = dl[0]; }
__global__ void p_pendk(const float* __restrict__ cv, int T, float* __restrict__ pend) { const int v = blockIdx.x; pend[v * 2 * SD + threadIdx.x] = cv[(size_t)(T - 1) * QKV + (SHK + v % SHK) * SD + threadIdx.x]; }
__global__ void p_gdnout(const float* __restrict__ o, const float* __restrict__ Y, const float* __restrict__ nw, float eps, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) {   // 128 threads = one head of one token
    __shared__ float red[4]; const int j = threadIdx.x;
    for (int b = blockIdx.x; b < T * SHV; b += gridDim.x) { const int c = b / SHV, v = b % SHV; const float x = o[(size_t)c * ZD + v * SD + j], r = rsqrtf(bsum(x * x, red) / SD + eps);
        act_batch(x * r * nw[j] * sigm(Y[(size_t)(c + 3) * (QKV + ZD) + QKV + v * SD + j]), q, qs, b * (SD / 32) + (j >> 5), a16); } }

// ---- full attention with QSA (prefill and decode) ----
// Cache per slot and layer, by pools of KPOOL = 4 cells: k[(pool * NKV + kh) * 4 + cell][256] signed bytes, v[pool * NKV + kh][256 dims][4 cells] signed
// bytes (one word = 4 cells of one dim, so the value sums are DP4A too), one float scale per cell for each; pk: pooled indexer keys (fp16).
// ks / vs and pk of all nl attention layers of a slot are interleaved (blocks of 8 cells = one pool, tiles of 256 pools), so a slot's memory grows in few
// arrays: ks, vs, pk point to the layer's first block; ksi / pki turn a cell / pool number into the index.
struct AttnW { const float *qn, *kn, *iqn, *ikn; }; struct AttnC { int8_t *k, *v; float *ks, *vs, *ik; __half* pk; int nl; };
enum { PKT = 256 }; PGB_HD size_t ksi(size_t r, int nl) { return (r >> 3) * (size_t)(16 * nl) + (r & 7); } PGB_HD size_t pki(size_t p, int nl) { return ((p >> 8) * (size_t)(PKT * nl) + (p & (PKT - 1))) * IDIM; }
// rows of an attention batch: prefill = consecutive tokens of one cache (multi = 0), decode = one token of each of up to 4 caches (multi = 1)
// pos = cell in the cache (counts tokens). The rotary position differs once a slot holds an image: {time, row, column} per token, a pool has that of its first token.
// mp 0: the cell number, 1: table rp of the batch from the pool of its first token on, 2 (decode): cur / first per slot
struct ARows { AttnC c[4]; int pos[4], multi; int mp; const int3* rp; int3 cur[4], first[4];
    PGB_HD int3 rope(int t, int cell, bool pool) const { return mp == 0 ? make_int3(cell, cell, cell) : mp == 1 ? rp[cell - (pos[0] & ~(KPOOL - 1))] : pool ? first[t] : cur[t]; }
    PGB_HD const AttnC& cache(int t) const { return c[multi ? t : 0]; } PGB_HD int at(int t) const { return multi ? pos[t] : pos[0] + t; } };
// y[c] = [k NKV*256 | v NKV*256 | iq IH*128 | ik 128], qg[c] = ks parts of [q 256 | gate 256] per head. q -> 16 bit split: q[c][h] = {hi 256 B, lo 256 B}, one scale
__global__ void p_qk(const float* __restrict__ qg, int ks, const float* __restrict__ y, AttnW w, ARows A, int T, float eps, float base, uint8_t* __restrict__ q, float* __restrict__ qs) {
    __shared__ float red[32], buf[HDIM]; const int i = threadIdx.x; enum { NB = NH + NKV };
    NOUNROLL for (int u = blockIdx.x; u < T * NB; u += gridDim.x) { const int t = u / NB, b = u % NB, pos = A.at(t); const AttnC& c = A.cache(t); const float* yt = y + (size_t)t * 1664; float v = 0.f;
        if (b < NH) NOUNROLL for (int k = 0; k < ks; k++) v += qg[((size_t)(t * ks + k) * NH * 2 + b * 2) * HDIM + i]; else v = yt[(b - NH) * HDIM + i];
        v *= rsqrtf(bsum(v * v, red) / HDIM + eps) * (b < NH ? w.qn : w.kn)[i]; buf[i] = v; __syncthreads(); v = ropev(buf, i, A.rope(t, pos, false), base); float m = bmax(fabsf(v), red);
        if (b < NH) { const int x = __float2int_rn(v * (m > 0.f ? 32639.f / m : 0.f)), l = (int)(int8_t)(x & 0xff); uint8_t* o = q + (size_t)(t * NH + b) * 2 * HDIM; o[i] = (uint8_t)((x - l) >> 8); o[HDIM + i] = (uint8_t)l; if (i == 0) qs[t * NH + b] = m * (1.f / 32639.f / 16.f); }   // 1 / sqrt(256) included
        else { const size_t r = (size_t)(pos / KPOOL) * NKV + b - NH, cell = r * KPOOL + pos % KPOOL; c.k[cell * HDIM + i] = (int8_t)__float2int_rn(v * (m > 0.f ? 127.f / m : 0.f)); if (i == 0) c.ks[ksi(cell, c.nl)] = m * (1.f / 127.f);
            v = yt[(NKV + b - NH) * HDIM + i]; m = bmax(fabsf(v), red); c.v[(r * HDIM + i) * KPOOL + pos % KPOOL] = (int8_t)__float2int_rn(v * (m > 0.f ? 127.f / m : 0.f)); if (i == 0) c.vs[ksi(cell, c.nl)] = m * (1.f / 127.f); } } }
// indexer: queries and the pools completed by this batch (p_idx), afterwards the last raw keys go to the ring (p_ik). Pool = mean of 4 raw keys
__global__ void p_idx(const float* __restrict__ y, AttnW w, ARows A, int T, float eps, float base, float* __restrict__ iq) {   // 128 threads
    __shared__ float red[4], buf[IDIM]; const int i = threadIdx.x, NC = A.multi ? T : 1, TS = A.multi ? 1 : T; int nq = T * IH, np = 0, s = 0, p0 = A.pos[0];   // pools completed by slot s: TS tokens from A.pos[s]
    NOUNROLL for (int k = 0; k < NC; k++) np = max(np, (A.pos[k] + TS) / KPOOL - A.pos[k] / KPOOL);
    auto raw = [&](int pos) { const AttnC& c = A.c[s]; return pos >= p0 ? y[(size_t)(s + pos - p0) * 1664 + 2 * NKV * HDIM + IH * IDIM + i] : c.ik[(pos % KPOOL) * IDIM + i]; };
    NOUNROLL for (int u = blockIdx.x; u < nq + np * NC; u += gridDim.x) { const bool isq = u < nq; float v = 0.f; int p; if (isq) { p = A.at(u / IH); v = y[(size_t)(u / IH) * 1664 + 2 * NKV * HDIM + u % IH * IDIM + i]; } else { s = (u - nq) / np; p0 = A.pos[s]; p = (p0 / KPOOL + (u - nq) % np) * KPOOL; if (p + KPOOL > p0 + TS) continue; for (int k = 0; k < KPOOL; k++) v += raw(p + k); v *= 1.f / KPOOL; }
        v *= rsqrtf(bsum(v * v, red) / IDIM + eps) * (isq ? w.iqn : w.ikn)[i]; buf[i] = v; __syncthreads(); v = ropev(buf, i, isq ? A.rope(u / IH, p, false) : A.rope(s, p, true), base); if (isq) iq[(size_t)u * IDIM + i] = v; else A.c[s].pk[pki(p / KPOOL, A.c[s].nl) + i] = __float2half_rn(v); __syncthreads(); } }
__global__ void p_ik(const float* __restrict__ y, ARows A, int T) { const int i = threadIdx.x; for (int t = max(0, T - KPOOL); t < T; t++) A.cache(t).ik[(A.at(t) % KPOOL) * IDIM + i] = y[(size_t)t * 1664 + 2 * NKV * HDIM + IH * IDIM + i]; }
// scores[c][p] = sum_h max(0, iq[c][h] . pk[p]): block = 8 tokens x SPB pools, 128 threads; warp = 2 tokens (8 queries), lane = 8 pools.
// The shared-memory loads are the limit, hence the 8 x 8 register tile; the 128 dims go through shared memory in 4 steps of 32.
enum { SPB = 256 };
__global__ void p_score(const float* __restrict__ iq, ARows A, int np, int T, float* __restrict__ sc, int stride) {
    enum { ST = 8 }; __shared__ float4 sp[ST][SPB], sq[4][2 * IH][ST]; const int t = threadIdx.x, l = t & 31, w = t >> 5; const int npb = (np + SPB - 1) / SPB, tb = blockIdx.x / npb, pb = blockIdx.x % npb, TT = A.multi ? 1 : 8, t0 = tb * TT; const __half* pk = A.cache(tb).pk; const int nl = A.cache(tb).nl; float s[8][2 * IH];   // multi: one token per tile, np = longest slot
#pragma unroll
    for (int i = 0; i < 16 * IH; i++) s[i / (2 * IH)][i % (2 * IH)] = 0.f;
    NOUNROLL for (int d0 = 0; d0 < IDIM / 4; d0 += ST) { __syncthreads();
        NOUNROLL for (int i = t; i < SPB * ST / 2; i += 128) { const int p = i / (ST / 2), e = i % (ST / 2) * 2; const bool ok = pb * SPB + p < np; uint4 r = make_uint4(0, 0, 0, 0); if (ok) r = *(const uint4*)(pk + pki(pb * SPB + p, nl) + (d0 + e) * 4); const __half2* h = (const __half2*)&r;
            const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]); sp[e][p] = make_float4(a.x, a.y, b.x, b.y); sp[e + 1][p] = make_float4(c.x, c.y, d.x, d.y); }
        NOUNROLL for (int i = t; i < 8 * IH * ST; i += 128) { const int q = i / ST; if (q / IH < TT && t0 + q / IH < T) ((float4*)sq)[i] = ((const float4*)iq)[((size_t)t0 * IH + q) * (IDIM / 4) + d0 + i % ST]; }
        __syncthreads();
        NOUNROLL for (int e = 0; e < ST; e++) { float4 q[2 * IH];
#pragma unroll
            for (int h = 0; h < 2 * IH; h++) q[h] = sq[w][h][e];
#pragma unroll
            for (int k = 0; k < 8; k++) { const float4 a = sp[e][l + 32 * k];
#pragma unroll
                for (int h = 0; h < 2 * IH; h++) s[k][h] = fmaf(a.w, q[h].w, fmaf(a.z, q[h].z, fmaf(a.y, q[h].y, fmaf(a.x, q[h].x, s[k][h])))); } } }
#pragma unroll
    for (int c = 0; c < 2; c++) for (int k = 0; k < 8; k++) { const int tk = t0 + w * 2 + c, p = pb * SPB + l + 32 * k; float v = 0.f;
#pragma unroll
        for (int h = 0; h < IH; h++) v += fmaxf(s[k][c * IH + h], 0.f);
        if (w * 2 + c < TT && tk < T && p < np) sc[(size_t)tk * stride + p] = v; } }
// top `want` pools of token c among its first (p0 + c + 1) / KPOOL, deterministic: ties by lower index, output in index order
__global__ void p_select(const float* __restrict__ sc, int stride, ARows A, int want, int* __restrict__ sel, int maxw) {   // one block of 1024 per token
    __shared__ int hist[256]; __shared__ uint32_t gt[2048], eq[2048]; __shared__ int cs[2][2048]; const int t = threadIdx.x, np = (A.at(blockIdx.x) + 1) / KPOOL, nw = (np + 31) >> 5; uint32_t pre = 0; int need = want; const uint32_t* b = (const uint32_t*)sc + (size_t)blockIdx.x * stride;
    NOUNROLL for (int sh = 24; sh >= 0; sh -= 8) { if (t < 256) hist[t] = 0; __syncthreads();
        NOUNROLL for (int i = t; i < np; i += 1024) { const uint32_t v = b[i]; if (sh == 24 || (v >> (sh + 8)) == pre) atomicAdd(&hist[(v >> sh) & 255], 1); }
        __syncthreads(); int d = 255, n = need; NOUNROLL while (d > 0 && hist[d] < n) { n -= hist[d]; d--; } need = n; pre = pre << 8 | d; __syncthreads(); }
    NOUNROLL for (int i = t; i < (nw + 31 & ~31) * 32 && i < 65536; i += 1024) { const uint32_t v = i < np ? b[i] : 0; const uint32_t g = __ballot_sync(0xffffffff, i < np && v > pre), e = __ballot_sync(0xffffffff, i < np && v == pre); if (LANE == 0) { gt[i >> 5] = g; eq[i >> 5] = e; } }
    __syncthreads();
    auto scan = [&](const uint32_t* m) { int k = 0; NOUNROLL for (int i = t; i < 2048; i += 1024) cs[0][i] = i && i <= nw ? __popc(m[i - 1]) : 0; __syncthreads();   // exclusive prefix of the popcounts
        NOUNROLL for (int o = 1; o < nw + 1; o <<= 1) { NOUNROLL for (int i = t; i < 2048; i += 1024) cs[k ^ 1][i] = cs[k][i] + (i >= o ? cs[k][i - o] : 0); __syncthreads(); k ^= 1; } return k; };
    int k = scan(eq); NOUNROLL for (int i = t; i < nw; i += 1024) { uint32_t m = eq[i], o = 0; int r = cs[k][i]; NOUNROLL while (m && r < need) { o |= m & -m; m &= m - 1; r++; } gt[i] |= o; }
    __syncthreads(); k = scan(gt); NOUNROLL for (int i = t; i < nw; i += 1024) { uint32_t m = gt[i]; int r = cs[k][i]; NOUNROLL while (m) { if (r < want) sel[(size_t)blockIdx.x * maxw + r] = i * 32 + __ffs(m) - 1; m &= m - 1; r++; } } }
// block = (token, kv head, chunk of `cp` pools), 256 threads: softmax attention of the QH query heads over the cells, 16 pools at a time, all products DP4A.
// pool list of a token at position pos: its selected pools (or 0..np-1), then the open pool with (pos + 1) % 4 cells.
__global__ void p_attn(const uint8_t* __restrict__ q, const float* __restrict__ qs, ARows A, const int* __restrict__ sel, int T, int cp, int nch, float* __restrict__ part, float* __restrict__ pm) {
    enum { QH = NH / NKV, SP = 16, SC = SP * KPOOL }; __shared__ uint4 sk[HDIM / 16][SC], sq[QH][2][HDIM / 16], wt[QH][2][SP / 4]; __shared__ float kss[SC], vss[SC], fa[QH], fb[QH];
    const int t = threadIdx.x, l = t & 31, w = t >> 5, kh = blockIdx.x % NKV, ch = blockIdx.x / NKV % nch, tk = blockIdx.x / NKV / nch; if (tk >= T) return; const int pos = A.at(tk); const AttnC& c = A.cache(tk);
    const int np = (pos + 1) / KPOOL, ns = min(np, TOPK / KPOOL), tail = (pos + 1) % KPOOL, n1 = min(ns + (tail > 0), (ch + 1) * cp); const int* sl = np > ns ? sel + (size_t)tk * (TOPK / KPOOL) : nullptr; auto pool = [&](int j) { return j < ns ? (sl ? sl[j] : j) : np; };
    ((uint4*)sq)[t] = ((const uint4*)(q + (size_t)(tk * NH + kh * QH) * 2 * HDIM))[t]; float a[QH], M = -1e30f, Z = 0.f; const float qsc = qs[tk * NH + kh * QH + w];
#pragma unroll
    for (int h = 0; h < QH; h++) a[h] = 0.f;
    NOUNROLL for (int j0 = ch * cp; j0 < n1; j0 += SP) { const int cell = t >> 2, j = j0 + (cell >> 2); const bool ok = j < n1; const bool cok = ok && (j < ns || (cell & 3) < tail);
        if (ok) { const size_t r = ((size_t)pool(j) * NKV + kh) * KPOOL + (cell & 3); const uint4* p = (const uint4*)(c.k + r * HDIM) + (t & 3) * 4;
#pragma unroll
            for (int u = 0; u < 4; u++) sk[(t & 3) * 4 + u][cell] = p[u];
            if (!(t & 3)) { kss[cell] = cok ? c.ks[ksi(r, c.nl)] : -1.f; vss[cell] = cok ? c.vs[ksi(r, c.nl)] : 0.f; } } else if (!(t & 3)) { kss[cell] = -1.f; vss[cell] = 0.f; }
        __syncthreads(); int h0 = 0, h1 = 0, l0 = 0, l1 = 0;   // warp = query head, lane = cells l and l + 32
#pragma unroll 8
        for (int e = 0; e < HDIM / 16; e++) { const uint4 X = sk[e][l], B = sk[e][l + 32], H = sq[w][0][e], L = sq[w][1][e];
            h0 = __dp4a((int)X.x, (int)H.x, h0); h1 = __dp4a((int)B.x, (int)H.x, h1); l0 = __dp4a((int)X.x, (int)L.x, l0); l1 = __dp4a((int)B.x, (int)L.x, l1); h0 = __dp4a((int)X.y, (int)H.y, h0); h1 = __dp4a((int)B.y, (int)H.y, h1); l0 = __dp4a((int)X.y, (int)L.y, l0); l1 = __dp4a((int)B.y, (int)L.y, l1);
            h0 = __dp4a((int)X.z, (int)H.z, h0); h1 = __dp4a((int)B.z, (int)H.z, h1); l0 = __dp4a((int)X.z, (int)L.z, l0); l1 = __dp4a((int)B.z, (int)L.z, l1); h0 = __dp4a((int)X.w, (int)H.w, h0); h1 = __dp4a((int)B.w, (int)H.w, h1); l0 = __dp4a((int)X.w, (int)L.w, l0); l1 = __dp4a((int)B.w, (int)L.w, l1); }
        const float k0 = kss[l], k1 = kss[l + 32]; float s0 = k0 >= 0.f ? (float)((h0 << 8) + l0) * k0 * qsc : -1e30f, s1 = k1 >= 0.f ? (float)((h1 << 8) + l1) * k1 * qsc : -1e30f; const float m = wmax(fmaxf(s0, s1)); s0 = k0 >= 0.f ? __expf(s0 - m) : 0.f; s1 = k1 >= 0.f ? __expf(s1 - m) : 0.f;
        const float nm = fmaxf(M, m), ea = __expf(M - nm), eb = __expf(m - nm); Z = Z * ea + wsum(s0 + s1) * eb; M = nm; s0 *= vss[l]; s1 *= vss[l + 32]; const float mw = wmax(fmaxf(s0, s1)), iw = mw > 0.f ? 32639.f / mw : 0.f;
        { const int x = __float2int_rn(s0 * iw), y = __float2int_rn(s1 * iw), xl = (int)(int8_t)(x & 255), yl = (int)(int8_t)(y & 255); uint8_t* o = (uint8_t*)wt[w]; o[l] = (uint8_t)((x - xl) >> 8); o[l + 32] = (uint8_t)((y - yl) >> 8); o[64 + l] = (uint8_t)xl; o[96 + l] = (uint8_t)yl; if (l == 0) { fa[w] = ea; fb[w] = eb * mw * (1.f / 32639.f); } }
        __syncthreads(); int v[SP];   // thread = value dim; word of pool j = its 4 cells
#pragma unroll
        for (int u = 0; u < SP; u++) v[u] = j0 + u < n1 ? ((const int*)c.v)[((size_t)pool(j0 + u) * NKV + kh) * HDIM + t] : 0;
#pragma unroll
        for (int h = 0; h < QH; h++) { int hi = 0, lo = 0;
#pragma unroll
            for (int g = 0; g < SP / 4; g++) { const uint4 H = wt[h][0][g], L = wt[h][1][g]; hi = __dp4a(v[4 * g], (int)H.x, hi); lo = __dp4a(v[4 * g], (int)L.x, lo); hi = __dp4a(v[4 * g + 1], (int)H.y, hi); lo = __dp4a(v[4 * g + 1], (int)L.y, lo); hi = __dp4a(v[4 * g + 2], (int)H.z, hi); lo = __dp4a(v[4 * g + 2], (int)L.z, lo); hi = __dp4a(v[4 * g + 3], (int)H.w, hi); lo = __dp4a(v[4 * g + 3], (int)L.w, lo); }
            a[h] = a[h] * fa[h] + (float)((hi << 8) + lo) * fb[h]; }
        __syncthreads(); }
    const size_t o = ((size_t)tk * nch + ch) * NH + kh * QH; if (l == 0) { pm[(o + w) * 2] = M; pm[(o + w) * 2 + 1] = Z; } for (int h = 0; h < QH; h++) part[(o + h) * HDIM + t] = a[h]; }
__global__ void p_attn_fin(const float* __restrict__ part, const float* __restrict__ pm, int nch, const float* __restrict__ qg, int ks, int T, uint4* __restrict__ q, float* __restrict__ qs, int a16) {   // block per (token, head), 256 threads
    const int t = threadIdx.x; for (int b = blockIdx.x; b < T * NH; b += gridDim.x) { const int c = b / NH, h = b % NH; float m = -INFINITY, a = 0.f, z = 0.f, g = 0.f; auto id = [&](int k) { return ((size_t)c * nch + k) * NH + h; };
        NOUNROLL for (int k = 0; k < nch; k++) m = fmaxf(m, pm[id(k) * 2]); NOUNROLL for (int k = 0; k < nch; k++) { const float e = __expf(pm[id(k) * 2] - m); z += e * pm[id(k) * 2 + 1]; a += e * part[id(k) * HDIM + t]; }
        NOUNROLL for (int k = 0; k < ks; k++) g += qg[((size_t)(c * ks + k) * NH * 2 + h * 2 + 1) * HDIM + t]; act_batch(a / z * sigm(g), q, qs, b * (HDIM / 32) + (t >> 5), a16); } }

// ---- mixture of experts, rows by slot = (expert, token) pair ----
__global__ void p_ffact(const float* __restrict__ y, int n, uint4* __restrict__ q, float* __restrict__ qs, int a16) { FORU(u, n * (FF / 32)) { const float* r = y + (size_t)(u / (FF / 32)) * 2 * FF + u % (FF / 32) * 32 + LANE; act_batch(silu(r[0]) * r[FF], q, qs, u, a16); } }
__global__ void p_ffact2(const float* __restrict__ g, const float* __restrict__ v, int n, uint4* __restrict__ q, float* __restrict__ qs, int a16) { FORU(u, n * (FF / 32)) { const size_t i = (size_t)u * 32 + LANE; act_batch(silu(g[i]) * v[i], q, qs, u, a16); } }
__global__ void p_dot(const float* __restrict__ mix, const float* __restrict__ w, int T, float* __restrict__ o) { FORU(c, T) { float a = 0.f; NOUNROLL for (int d = LANE; d < E; d += 32) a += mix[(size_t)c * E + d] * w[d]; a = wsum(a); if (LANE == 0) o[c] = a; } }
// ---- PLE: hist = [9 earlier rows | T rows] ----
__global__ void p_ple(float* __restrict__ X, const float* __restrict__ kv, const float* __restrict__ nk, const float* __restrict__ nq, const float* __restrict__ nc, int T, float* __restrict__ hist, float eps) {   // block per (token, stream), 512 threads
    __shared__ float red[32]; enum { n = E / 512 }; for (int u = blockIdx.x; u < T * HC; u += gridDim.x) { const int c = u / HC, s = u % HC; const float* kc = kv + (size_t)c * (HD + E); float* Xc = X + (size_t)c * HD; float k[n], x[n], a = 0.f, b = 0.f;
        for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; k[j] = kc[d]; x[j] = Xc[d]; a += k[j] * k[j]; b += x[j] * x[j]; }
        const float ra = rsqrtf(bsum(a, red) / E + eps), rb = rsqrtf(bsum(b, red) / E + eps); a = 0.f;
        for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; a += k[j] * ra * nk[d] * x[j] * rb * nq[d]; }
        a = bsum(a, red) / sqrtf((float)E); const float g = sigm((a > 0.f ? 1.f : a < 0.f ? -1.f : 0.f) * sqrtf(fmaxf(fabsf(a), 1e-6f))); b = 0.f;
        for (int j = 0; j < n; j++) { k[j] = kc[HD + threadIdx.x + j * 512] * g; b += k[j] * k[j]; }
        const float r = rsqrtf(bsum(b, red) / E + eps); for (int j = 0; j < n; j++) { const int d = s * E + threadIdx.x + j * 512; hist[(size_t)(c + 9) * HD + d] = k[j] * r * nc[d]; Xc[d] = x[j] + k[j]; } } }
__global__ void p_pleconv(float* __restrict__ X, const float* __restrict__ hist, const float* __restrict__ cw, int p0, int T) { FORU(u, T * (HD / 32)) { const int c = u / (HD / 32), d = u % (HD / 32) * 32 + LANE; const float* h = hist + (size_t)(c + 9) * HD + d; float o = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) if (p0 + c >= 3 * k) o += h[-(ptrdiff_t)3 * k * HD] * cw[d * 4 + 3 - k];
        X[(size_t)c * HD + d] += silu(o); } }
__global__ void p_widen(const uint16_t* __restrict__ w, float* __restrict__ o, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) o[i] = __uint_as_float((uint32_t)w[i] << 16); }
