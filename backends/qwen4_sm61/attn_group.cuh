/* SPDX-License-Identifier: MPL-2.0 */ // attn_group.cuh - prefill attention for groups of G consecutive tokens. Neighbouring tokens select mostly the same pools (4 tokens together
// need ~1.8x the pools of one), so a group reads the union of its pools once; each token sees its own cells through a mask.
#pragma once
// un[g * mx + i] = {pool, cell masks: 4 bits per token}; nun[g] = entries. Entries are ordered by the set of tokens that use them (then by pool), so
// that whole chunks of 16 pools are unused by some tokens and p_attng can skip them. sel as in p_attn (only used for tokens with more than TOPK cells)
enum { AGR = 4 };
#ifndef ROT
#define ROT 8
#define VE 0
#endif
#ifndef ABA
#define ABA 0
#endif
// Works on the G sorted pool lists themselves (512 selected pools + the open one), so its cost and memory do not depend on the context length.
__global__ void __launch_bounds__(1024) p_union(ARows A, const int* __restrict__ sel, int T, int2* __restrict__ un, int* __restrict__ nun, int mx) {
    enum { G = AGR, Q = TOPK / KPOOL, LQ = Q + 1, BW = Q / 32 + 1 }; __shared__ int L[G][LQ], cnt[1 << G], base[1 << G]; __shared__ uint32_t bits[1 << G][BW]; __shared__ uint8_t own[G][LQ];
    const int t = threadIdx.x, t0 = blockIdx.x * G; int op[G], tl[G], len[G];   // op: open pool, tl: its cells
#pragma unroll
    for (int g = 0; g < G; g++) { const int n = t0 + g < T ? A.at(t0 + g) + 1 : 0; op[g] = n / KPOOL; tl[g] = n % KPOOL; len[g] = min(op[g], (int)Q) + (tl[g] > 0); }
    NOUNROLL for (int i = t; i < G * LQ; i += 1024) { const int g = i / LQ, j = i % LQ, ns = min(op[g], (int)Q); L[g][j] = j < ns ? (op[g] > Q ? sel[(size_t)(t0 + g) * Q + j] : j) : op[g]; own[g][j] = 0; }
    NOUNROLL for (int i = t; i < (1 << G) * BW; i += 1024) ((uint32_t*)bits)[i] = 0;
    __syncthreads();
    // which tokens use this pool; the lowest one writes the entry
    NOUNROLL for (int i = t; i < G * LQ; i += 1024) { const int g = i / LQ, j = i % LQ; if (j >= len[g]) continue; const int p = L[g][j]; int s = 1 << g;
        NOUNROLL for (int h = 0; h < G; h++) if (h != g) { int lo = 0, hi = len[h]; NOUNROLL while (lo < hi) { const int m = (lo + hi) >> 1; if (L[h][m] < p) lo = m + 1; else hi = m; } if (lo < len[h] && L[h][lo] == p) s |= 1 << h; }
        if (!(s & ((1 << g) - 1))) { own[g][j] = (uint8_t)s; atomicOr(&bits[s][j >> 5], 1u << (j & 31)); } }
    __syncthreads(); const uint64_t order = 0x842159a63c7bdefull; auto set = [&](int o) { return (int)(order >> (4 * o)) & 15; };   // token sets: all 4, three, pairs, single ones
    if (t < 1 << G) { int n = 0; NOUNROLL for (int i = 0; i < BW; i++) n += __popc(bits[t][i]); cnt[t] = n; }
    __syncthreads(); if (t < 16) { int n = 0; NOUNROLL for (int o = 0; o < t; o++) n += cnt[set(o)]; if (t < 15) base[set(t)] = n; else nun[blockIdx.x] = n; }
    __syncthreads();
    NOUNROLL for (int i = t; i < G * LQ; i += 1024) { const int g = i / LQ, j = i % LQ; const int s = j < len[g] ? own[g][j] : 0; if (!s) continue; const int p = L[g][j]; int r = base[s] + __popc(bits[s][j >> 5] & ((1u << (j & 31)) - 1)), c = 0;
        NOUNROLL for (int k = 0; k < j >> 5; k++) r += __popc(bits[s][k]);
#pragma unroll
        for (int h = 0; h < G; h++) if (s >> h & 1) c |= (tl[h] && op[h] == p ? (1 << tl[h]) - 1 : 15) << (4 * h);
        un[(size_t)blockIdx.x * mx + r] = make_int2(p, c); } }
// block = (group, kv head), 256 threads; same arithmetic as p_attn. K phase: warp = query head, lanes = cells, one load of the keys for two tokens
__global__ void __launch_bounds__(256) p_attng(const uint8_t* __restrict__ q, const float* __restrict__ qs, AttnC c, const int2* __restrict__ un, const int* __restrict__ nun, int mx, int T, float* __restrict__ part, float* __restrict__ pm) {
    enum { G = AGR, QH = NH / NKV, SP = 16, SC = SP * KPOOL }; __shared__ uint4 sk[HDIM / 16][SC], sq[G][QH][2][HDIM / 16], wt[G][QH][2][SP / 4]; __shared__ float kss[SC], vss[SC], fa[G][QH], fb[G][QH]; __shared__ float4 mz[G][QH]; __shared__ int cm[SP];
    const int t = threadIdx.x, l = t & 31, w = t >> 5, kh = blockIdx.x % NKV, gr = blockIdx.x / NKV, t0 = gr * G, n1 = nun[gr]; const int2* U = un + (size_t)gr * mx; float a[G][QH];
    NOUNROLL for (int g = 0; g < G; g++) if (t0 + g < T) { ((uint4*)sq[g])[t] = ((const uint4*)(q + (size_t)((t0 + g) * NH + kh * QH) * 2 * HDIM))[t]; if (l == 0) mz[g][w] = make_float4(-1e30f, 0.f, qs[(t0 + g) * NH + kh * QH + w], 0.f); }
#pragma unroll
    for (int i = 0; i < G * QH; i++) a[i / QH][i % QH] = 0.f;
    NOUNROLL for (int j0 = 0; j0 < n1; j0 += SP) { const int cell = t >> 2, j = j0 + (cell >> 2);
        if (j < n1) { const int2 e = U[j]; const size_t r = ((size_t)((ABA & 1) ? (cell >> 2) : e.x) * NKV + kh) * KPOOL + (cell & 3); const uint4* p = (const uint4*)(c.k + r * HDIM) + (t & 3) * 4;
#pragma unroll
            for (int u = 0; u < 4; u++) sk[(t & 3) * 4 + u][(cell + ROT * (t & 3)) & 63] = p[u];   // rotated by 8 cells per quarter: the stores of a warp hit 32 different banks
            if (!(t & 3)) { const size_t rs = ksi(r, c.nl); kss[cell] = c.ks[rs]; vss[cell] = c.vs[rs]; } if (!(t & 15)) cm[t >> 4] = e.y; } else { if (!(t & 3)) { kss[cell] = 0.f; vss[cell] = 0.f; } if (!(t & 15)) cm[t >> 4] = 0; }
        __syncthreads(); const float k0 = kss[l], k1 = kss[l + 32], v0 = vss[l], v1 = vss[l + 32]; const int c0 = cm[l >> 2], c1 = cm[(l >> 2) + 8]; int act = c0 | c1; act |= __shfl_xor_sync(0xffffffff, act, 4); act |= __shfl_xor_sync(0xffffffff, act, 8); act |= __shfl_xor_sync(0xffffffff, act, 16);
        auto keys = [&](auto n, int g0, int g1) { enum { N = decltype(n)::value }; int s[N][4]; const int gi[2] = {g0, g1};
#pragma unroll
            for (int i = 0; i < N; i++) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0;
            NOUNROLL for (int e0 = 0; e0 < HDIM / 16; e0 += 8) {
#pragma unroll
              for (int e = e0; e < e0 + 8; e++) { const uint4 X = sk[e][(l + ROT * (e >> 2)) & 63], B = sk[e][(l + 32 + ROT * (e >> 2)) & 63];
#pragma unroll
                for (int i = 0; i < N; i++) { const uint4 H = sq[gi[i]][w][0][e], L = sq[gi[i]][w][1][e]; int &h0 = s[i][0], &h1 = s[i][1], &l0 = s[i][2], &l1 = s[i][3];
                    h0 = __dp4a((int)X.x, (int)H.x, h0); h1 = __dp4a((int)B.x, (int)H.x, h1); l0 = __dp4a((int)X.x, (int)L.x, l0); l1 = __dp4a((int)B.x, (int)L.x, l1); h0 = __dp4a((int)X.y, (int)H.y, h0); h1 = __dp4a((int)B.y, (int)H.y, h1); l0 = __dp4a((int)X.y, (int)L.y, l0); l1 = __dp4a((int)B.y, (int)L.y, l1);
                    h0 = __dp4a((int)X.z, (int)H.z, h0); h1 = __dp4a((int)B.z, (int)H.z, h1); l0 = __dp4a((int)X.z, (int)L.z, l0); l1 = __dp4a((int)B.z, (int)L.z, l1); h0 = __dp4a((int)X.w, (int)H.w, h0); h1 = __dp4a((int)B.w, (int)H.w, h1); l0 = __dp4a((int)X.w, (int)L.w, l0); l1 = __dp4a((int)B.w, (int)L.w, l1); } } }
#pragma unroll
            for (int i = 0; i < N; i++) { const int g = gi[i]; const float4 z = mz[g][w]; const bool o0 = c0 >> (4 * g + (l & 3)) & 1, o1 = c1 >> (4 * g + (l & 3)) & 1; float s0 = o0 ? (float)((s[i][0] << 8) + s[i][2]) * k0 * z.z : -1e30f, s1 = o1 ? (float)((s[i][1] << 8) + s[i][3]) * k1 * z.z : -1e30f; const float m = wmax(fmaxf(s0, s1)); s0 = o0 ? __expf(s0 - m) : 0.f; s1 = o1 ? __expf(s1 - m) : 0.f;
                const float nm = fmaxf(z.x, m), ea = __expf(z.x - nm), eb = __expf(m - nm), Z = z.y * ea + wsum(s0 + s1) * eb; s0 *= v0; s1 *= v1; const float mw = wmax(fmaxf(s0, s1)), iw = mw > 0.f ? 32639.f / mw : 0.f;
                const int x = __float2int_rn(s0 * iw), y = __float2int_rn(s1 * iw), xl = (int)(int8_t)(x & 255), yl = (int)(int8_t)(y & 255); uint8_t* o = (uint8_t*)wt[g][w]; o[l] = (uint8_t)((x - xl) >> 8); o[l + 32] = (uint8_t)((y - yl) >> 8); o[64 + l] = (uint8_t)xl; o[96 + l] = (uint8_t)yl; if (l == 0) { fa[g][w] = ea; fb[g][w] = eb * mw * (1.f / 32639.f); mz[g][w] = make_float4(nm, Z, z.z, 0.f); } } };
#if VE
        int v[SP];   // thread = value dim; word of pool j = its 4 cells
#pragma unroll
        for (int u = 0; u < SP; u++) v[u] = j0 + u < n1 ? ((const int*)c.v)[((size_t)((ABA & 2) ? u : U[j0 + u].x) * NKV + kh) * HDIM + t] : 0;
#endif
        int live = 0;
#pragma unroll
        for (int g = 0; g < G; g++) if (act >> (4 * g) & 15) live |= 1 << g;
        NOUNROLL for (int m = (ABA & 4) ? 0 : live; m;) { const int g0 = __ffs(m) - 1; m &= m - 1; if (m) { const int g1 = __ffs(m) - 1; m &= m - 1; keys(std::integral_constant<int, 2>(), g0, g1); } else keys(std::integral_constant<int, 1>(), g0, g0); }
#if !VE
        int v[SP];   // thread = value dim; word of pool j = its 4 cells
#pragma unroll
        for (int u = 0; u < SP; u++) v[u] = j0 + u < n1 ? ((const int*)c.v)[((size_t)((ABA & 2) ? u : U[j0 + u].x) * NKV + kh) * HDIM + t] : 0;
#endif
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; g++) if (!(ABA & 8) && live >> g & 1) {
#pragma unroll
          for (int h = 0; h < QH; h++) { int hi = 0, lo = 0;
#pragma unroll
            for (int i = 0; i < SP / 4; i++) { const uint4 H = wt[g][h][0][i], L = wt[g][h][1][i]; hi = __dp4a(v[4 * i], (int)H.x, hi); lo = __dp4a(v[4 * i], (int)L.x, lo); hi = __dp4a(v[4 * i + 1], (int)H.y, hi); lo = __dp4a(v[4 * i + 1], (int)L.y, lo); hi = __dp4a(v[4 * i + 2], (int)H.z, hi); lo = __dp4a(v[4 * i + 2], (int)L.z, lo); hi = __dp4a(v[4 * i + 3], (int)H.w, hi); lo = __dp4a(v[4 * i + 3], (int)L.w, lo); }
            a[g][h] = a[g][h] * fa[g][h] + (float)((hi << 8) + lo) * fb[g][h]; } }
        __syncthreads(); }
#pragma unroll
    for (int g = 0; g < G; g++) if (t0 + g < T) { const size_t o = (size_t)(t0 + g) * NH + kh * QH; if (l == 0) { pm[(o + w) * 2] = mz[g][w].x; pm[(o + w) * 2 + 1] = mz[g][w].y; }
#pragma unroll
        for (int h = 0; h < QH; h++) part[(o + h) * HDIM + t] = a[g][h]; } }
