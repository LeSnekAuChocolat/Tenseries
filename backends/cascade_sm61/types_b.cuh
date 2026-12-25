/* SPDX-License-Identifier: MPL-2.0 */ // types_b.cuh - mode B (sm_61) quant-type traits: lossless records -> int8x4 weight words for DP4A.
// One record = 32 weights of one row. pair(l) returns weights 8l..8l+7 as signed bytes.
//   row value = sum_seg fs[seg] * sum(pair * x)  -  sum_seg fm[seg] * sum_seg(x)      (fm only if HAS_MIN)
// (per-segment mins, for Q2_K; plus Q3_K, Q2_K, IQ1_S, Q2_0)
// NW u32 words, NE bytes per record; HAS_SC: one extra byte per 2 records (IQ3_S scale nibbles); ND halves per GGUF block.
// Needs ggml-common.h with GGML_COMMON_IMPL_CPP for the grids (host side only).
#pragma once
#include <cstdint>
#include <cstring>
namespace pgb {
#define PGB_HD __host__ __device__ __forceinline__
#define PGB_D  __device__ __forceinline__

// bytewise conditional negate without carries between bytes: m = 0xff per negative byte, weights 0..127
// shared table layout helpers: byte offsets into the table
template <class U> PGB_D U tab(const char* t, uint32_t byte_off) { return *(const U*)(t + byte_off); }

struct Base { static constexpr int BW = 256, ND = 1, NSUB = 1; static constexpr bool HAS_SC = false, HAS_MIN = false;
    PGB_D static void prep(uint32_t*, uint32_t) {} };
// ---- signs without tables: the 32 sign bits of a record are stored transposed, bit k of byte b = sign of weight 4k+b,
// so the negative-byte flags of word k are (S >> k) & 0x01010101 and the byte masks are flags * 255 = (flags << 8) - flags
// (asm: written in C++ the compiler turns (f << 8) - f into a multiplication by 255 = several XMAD)
PGB_D uint32_t sgn4(uint32_t g, uint32_t S, int k) { const uint32_t f = (S >> k) & 0x01010101u; uint32_t m; asm("shl.b32 %0, %1, 8;\n\tsub.s32 %0, %0, %1;" : "=&r"(m) : "r"(f)); return (g ^ m) + f; }
// byte l of w as a table offset: ((w >> 8l) & 255) << SH in one shift and one mask
template <int SH> PGB_D uint32_t bidx(uint32_t w, int l) { return (8 * l >= SH ? w >> (8 * l - SH) : w << (SH - 8 * l)) & (255u << SH); }
inline uint32_t tsign(const uint8_t* s4) { uint32_t x, o = 0; memcpy(&x, s4, 4); for (int b = 0; b < 4; b++) { uint32_t t = (x >> b) & 0x11111111u; t = (t | t >> 3) & 0x03030303u; t = (t | t >> 6) & 0x000f000fu; o |= ((t | t >> 12) & 0xffu) << (8 * b); } return o; }
// 7-bit sign groups: the 8th sign is the parity of the other seven. Its slots (weights 7,15,23,31 = bits 25,27,29,31)
// carry 4 payload bits; par8 rebuilds the signs in registers.
inline uint32_t tsign7(const int* s7, int payload) { uint8_t s[4]; for (int l = 0; l < 4; l++) s[l] = s7[l] & 127; uint32_t o = tsign(s); for (int l = 0; l < 4; l++) o |= (uint32_t)(payload >> l & 1) << (25 + 2 * l); return o; }
PGB_D uint32_t par8(uint32_t w) { const uint32_t x = w & 0x55ffffffu; uint32_t y = x ^ (x >> 1); y ^= y >> 16; y ^= y >> 8; return x | ((y & 0x55u) << 25); }
PGB_D uint32_t pay4(uint32_t w) { uint32_t t = (w >> 25) & 0x55u; t = (t | t >> 1) & 0x33u; return (t | t >> 2) & 15u; }

struct IQ3S : Base {
    static constexpr int BB = 110, NW = 3, NE = 1, TAB = 2048; static constexpr bool HAS_SC = true;
    static void table(uint8_t* t) { memcpy(t, iq3s_grid, 2048); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t& sc) {
        const uint8_t* q = b + 2, *qh = q + 64, *sg = qh + 8, *s = sg + 32;
        memcpy(w, q + 8 * ib, 8); w[2] = tsign(sg + 4 * ib); e = qh[ib]; sc = s[ib / 2]; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t, uint32_t sc, int ib, const float* d, float* fs, float*) { fs[0] = d[0] * (float)(1 + 2 * ((sc >> (4 * (ib & 1))) & 15)); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) {
        const uint32_t v = w[l >> 1]; const int j = 2 * (l & 1), k = 2 * l;
        const uint32_t a = tab<uint32_t>(t, bidx<2>(v, j) | ((e << (10 - k)) & 0x400)), b = tab<uint32_t>(t, bidx<2>(v, j + 1) | ((e << (9 - k)) & 0x400));
        return make_uint2(sgn4(a, w[2], 2 * l), sgn4(b, w[2], 2 * l + 1)); }
};
struct IQ3XXS : Base {
    static constexpr int BB = 98, NW = 3, NE = 0, TAB = 1024;
    static void table(uint8_t* t) { memcpy(t, iq3xxs_grid, 1024); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t&, uint8_t&) { uint32_t x; memcpy(&x, b + 66 + 4 * ib, 4); const int s[4] = {(int)(x & 127), (int)(x >> 7 & 127), (int)(x >> 14 & 127), (int)(x >> 21 & 127)};
        memcpy(w, b + 2 + 8 * ib, 8); w[2] = tsign7(s, x >> 28); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t* w, uint32_t, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0] * (0.5f + (float)pay4(w[2])) * 0.5f; }
    PGB_D static void prep(uint32_t* w, uint32_t) { w[2] = par8(w[2]); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char* t) {
        const uint32_t v = w[l >> 1]; const int j = 2 * (l & 1);
        return make_uint2(sgn4(tab<uint32_t>(t, bidx<2>(v, j)), w[2], 2 * l), sgn4(tab<uint32_t>(t, bidx<2>(v, j + 1)), w[2], 2 * l + 1)); }
};
struct IQ2XXS : Base {
    static constexpr int BB = 66, NW = 2, NE = 0, TAB = 2048;
    static void table(uint8_t* t) { memcpy(t, iq2xxs_grid, 2048); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t&, uint8_t&) { uint32_t x; memcpy(w, b + 2 + 8 * ib, 4); memcpy(&x, b + 6 + 8 * ib, 4); const int s[4] = {(int)(x & 127), (int)(x >> 7 & 127), (int)(x >> 14 & 127), (int)(x >> 21 & 127)}; w[1] = tsign7(s, x >> 28); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t* w, uint32_t, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0] * (0.5f + (float)pay4(w[1])) * 0.25f; }
    PGB_D static void prep(uint32_t* w, uint32_t) { w[1] = par8(w[1]); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char* t) { const uint2 g = tab<uint2>(t, bidx<3>(w[0], l)); return make_uint2(sgn4(g.x, w[1], 2 * l), sgn4(g.y, w[1], 2 * l + 1)); }
};
struct IQ2XS : Base {      // the sign parity slots carry index bit 8
    static constexpr int BB = 74, NW = 2, NE = 1, TAB = 4096, NSUB = 2;
    static void table(uint8_t* t) { memcpy(t, iq2xs_grid, 4096); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) { uint16_t q[4]; memcpy(q, b + 2 + 8 * ib, 8); int s[4], p = 0; w[0] = 0; for (int l = 0; l < 4; l++) { s[l] = q[l] >> 9; p |= (q[l] >> 8 & 1) << l; w[0] |= (uint32_t)(q[l] & 255) << (8 * l); } w[1] = tsign7(s, p); e = b[66 + ib]; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) {
        fs[0] = d[0] * (0.5f + (float)(e & 15)) * 0.25f; fs[1] = d[0] * (0.5f + (float)((e >> 4) & 15)) * 0.25f; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char* t) { const uint32_t S = par8(w[1]);   // common subexpression over l
        const uint2 g = tab<uint2>(t, (bidx<3>(w[0], l)) | ((w[1] >> (25 + 2 * l) & 1) << 11)); return make_uint2(sgn4(g.x, S, 2 * l), sgn4(g.y, S, 2 * l + 1)); }
};
struct IQ2S : Base {
    static constexpr int BB = 82, NW = 2, NE = 2, TAB = 8192, NSUB = 2;
    static void table(uint8_t* t) { memcpy(t, iq2s_grid, 8192); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) { memcpy(w, b + 2 + 4 * ib, 4); w[1] = tsign(b + 34 + 4 * ib); e = b[66 + ib] | b[74 + ib] << 8; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) {
        fs[0] = d[0] * (0.5f + (float)((e >> 8) & 15)) * 0.25f; fs[1] = d[0] * (0.5f + (float)((e >> 12) & 15)) * 0.25f; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { const uint2 g = tab<uint2>(t, (bidx<3>(w[0], l)) | (((e >> (2 * l)) & 3) << 11)); return make_uint2(sgn4(g.x, w[1], 2 * l), sgn4(g.y, w[1], 2 * l + 1)); }
};
struct IQ1M : Base {   // weights (grid +- 1/8) stored as 8*grid +- 1; record padded 7 -> 8.25 bytes (0.8% of the model)
    static constexpr int BB = 56, NW = 1, NE = 4, TAB = 16384, NSUB = 2;
    static void table(uint8_t* t) { const int8_t* g = (const int8_t*)iq1s_grid; for (int i = 0; i < 16384; i++) t[i] = (uint8_t)(8 * g[i] + 127); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const uint8_t* q = b, *qh = b + 32; uint16_t sc[4]; memcpy(sc, b + 48, 8);
        memcpy(w, q + 4 * ib, 4); e = qh[2 * ib] | qh[2 * ib + 1] << 8 | (uint32_t)((sc[ib / 2] >> (6 * (ib % 2))) & 63) << 16; }
    static void dh(const uint8_t* b, uint16_t* d) { uint16_t s[4]; memcpy(s, b + 48, 8); d[0] = (s[0] >> 12) | ((s[1] >> 8) & 0xf0) | ((s[2] >> 4) & 0xf00) | (s[3] & 0xf000); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) {
        fs[0] = d[0] * 0.125f * (float)(2 * ((e >> 16) & 7) + 1); fs[1] = d[0] * 0.125f * (float)(2 * ((e >> 19) & 7) + 1); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) {
        const uint32_t h = e >> (4 * l), c = (h & 8) ? 0u : 0x02020202u; const uint2 g = tab<uint2>(t, (bidx<3>(w[0], l)) | ((h & 7) << 11));
        return make_uint2((g.x + c) ^ 0x80808080u, (g.y + c) ^ 0x80808080u); }
};
struct IQ4XS : Base {
    static constexpr int BB = 136, NW = 4, NE = 1, TAB = 512;   // compact table: larger ones lose more to shared-memory bank conflicts (measured)
   
    static void table(uint8_t* t) { static const int8_t v[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        for (int i = 0; i < 256; i++) { t[2 * i] = (uint8_t)v[i & 15]; t[2 * i + 1] = (uint8_t)v[i >> 4]; } }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        uint16_t sh; memcpy(&sh, b + 2, 2); const uint8_t* q = b + 8 + 16 * ib; uint8_t o[16];
        for (int i = 0; i < 16; i++) { auto v = [&](int x) { return x < 16 ? q[x] & 15 : q[x - 16] >> 4; }; o[i] = v(2 * i) | v(2 * i + 1) << 4; }
        memcpy(w, o, 16); e = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 15) | ((sh >> (2 * ib)) & 3) << 4; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0] * (float)((int)(e & 63) - 32); }
    PGB_D static uint32_t word(int k, const uint32_t* w, uint32_t, const char* t) {
        const int j = 2 * (k & 1); return (uint32_t)tab<uint16_t>(t, bidx<1>(w[k >> 1], j)) | (uint32_t)tab<uint16_t>(t, bidx<1>(w[k >> 1], j + 1)) << 16; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return make_uint2(word(2 * l, w, e, t), word(2 * l + 1, w, e, t)); }
};
inline void k4_scale(int j, const uint8_t* q, uint32_t& e) {   // 6-bit scale and min of sub-block j (ggml get_scale_min_k4)
    const int s = j < 4 ? q[j] & 63 : (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4), m = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    e = s | m << 8; }
// low nibbles: word j holds weights 8j..8j+3 in the low and 8j+4..8j+7 in the high nibbles
inline void pack_nib(const uint8_t* v, uint32_t* w) { for (int j = 0; j < 4; j++) { w[j] = 0; for (int i = 0; i < 4; i++) w[j] |= (uint32_t)((v[8 * j + i] & 15) | (v[8 * j + 4 + i] & 15) << 4) << (8 * i); } }
struct Q4K : Base {
    static constexpr int BB = 144, NW = 4, NE = 2, TAB = 16, ND = 2; static constexpr bool HAS_MIN = true;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const uint8_t* q = b + 16 + 32 * (ib / 2); uint8_t v[32]; for (int i = 0; i < 32; i++) v[i] = ib & 1 ? q[i] >> 4 : q[i] & 15;
        pack_nib(v, w); k4_scale(ib, b + 4, e); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 4); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float* fm) { fs[0] = d[0] * (float)(e & 63); fm[0] = d[1] * (float)((e >> 8) & 63); }
    PGB_D static uint32_t word(int k, const uint32_t* w, uint32_t, const char*) { return (w[k >> 1] >> (4 * (k & 1))) & 0x0f0f0f0fu; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return make_uint2(word(2 * l, w, e, t), word(2 * l + 1, w, e, t)); }
};
struct Q5K : Base {
    static constexpr int BB = 176, NW = 5, NE = 2, TAB = 16, ND = 2; static constexpr bool HAS_MIN = true;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const uint8_t* qh = b + 16, *q = b + 48 + 32 * (ib / 2); uint8_t v[32]; w[4] = 0;
        for (int i = 0; i < 32; i++) { v[i] = ib & 1 ? q[i] >> 4 : q[i] & 15; if (qh[i] >> ib & 1) w[4] |= 1u << (8 * (i & 3) + (i >> 2)); }
        pack_nib(v, w); k4_scale(ib, b + 4, e); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 4); }
    PGB_D static void scale(const uint32_t* w, uint32_t e, uint32_t s, int ib, const float* d, float* fs, float* fm) { Q4K::scale(w, e, s, ib, d, fs, fm); }
    PGB_D static uint32_t word(int k, const uint32_t* w, uint32_t, const char*) { return ((w[k >> 1] >> (4 * (k & 1))) & 0x0f0f0f0fu) | (((w[4] >> k) & 0x01010101u) << 4); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return make_uint2(word(2 * l, w, e, t), word(2 * l + 1, w, e, t)); }
};
struct Q6K : Base {
    static constexpr int BB = 210, NW = 6, NE = 2, TAB = 16, NSUB = 2;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const int half = ib >> 2, p = ib & 3; const uint8_t* ql = b + 64 * half + 32 * (p & 1), *qh = b + 128 + 32 * half; uint8_t v[32]; w[4] = w[5] = 0;
        for (int i = 0; i < 32; i++) { v[i] = p >> 1 ? ql[i] >> 4 : ql[i] & 15; const uint32_t h = (qh[i] >> (2 * p)) & 3; const int k = i >> 2; w[4 + (k >> 2)] |= h << (8 * (i & 3) + 2 * (k & 3)); }
        pack_nib(v, w); e = b[192 + 2 * ib] | b[193 + 2 * ib] << 8; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b + 208, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0] * (float)(int8_t)(e & 0xff); fs[1] = d[0] * (float)(int8_t)((e >> 8) & 0xff); }
    PGB_D static uint32_t word(int k, const uint32_t* w, uint32_t, const char*) {
        const uint32_t u = ((w[k >> 1] >> (4 * (k & 1))) & 0x0f0f0f0fu) | (((w[4 + (k >> 2)] >> (2 * (k & 3))) & 0x03030303u) << 4);
        return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return make_uint2(word(2 * l, w, e, t), word(2 * l + 1, w, e, t)); }
};
struct Q80 : Base {
    static constexpr int BB = 34, BW = 32, NW = 8, NE = 0, TAB = 16;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int, uint32_t* w, uint32_t&, uint8_t&) { memcpy(w, b + 2, 32); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0]; }
    PGB_D static uint32_t word(int k, const uint32_t* w, uint32_t, const char*) { return w[k]; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return make_uint2(word(2 * l, w, e, t), word(2 * l + 1, w, e, t)); }
};

// ---- added for Muse Glimmer ----
// 2-bit fields of 32 weights: word k (weights 4k..4k+3) = (w[k >> 2] >> 2 (k & 3)) & 0x03030303
inline void pack2(const uint8_t* q, uint32_t* w) { w[0] = w[1] = 0; for (int i = 0; i < 32; i++) { const int k = i >> 2, b = i & 3; w[k >> 2] |= (uint32_t)(q[i] & 3) << (8 * b + 2 * (k & 3)); } }
PGB_D uint32_t field2(const uint32_t* w, int k) { return (w[k >> 2] >> (2 * (k & 3))) & 0x03030303u; }
PGB_D uint32_t sub_bytes(uint32_t u, uint32_t c) { return ((u | 0x80808080u) - c) ^ 0x80808080u; }   // bytewise u - c, u < 128
// Q2_K: 256 weights = 84 B (scales[16] = sc | m << 4, qs[64], d, dmin); value d * sc * q - dmin * m per 16 weights
struct Q2K : Base {
    static constexpr int BB = 84, NW = 2, NE = 2, TAB = 16, ND = 2, NSUB = 2; static constexpr bool HAS_MIN = true;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const int half = ib / 4, j = ib % 4; uint8_t q[32]; for (int t = 0; t < 32; t++) q[t] = (b[16 + 32 * half + t] >> (2 * j)) & 3;
        pack2(q, w); e = b[2 * ib] | b[2 * ib + 1] << 8; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b + 80, 4); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float* fm) {
        fs[0] = d[0] * (float)(e & 15); fm[0] = d[1] * (float)((e >> 4) & 15); fs[1] = d[0] * (float)((e >> 8) & 15); fm[1] = d[1] * (float)((e >> 12) & 15); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char*) { return make_uint2(field2(w, 2 * l), field2(w, 2 * l + 1)); }
};
// Q3_K: 256 weights = 110 B (hmask[32], qs[64], scales[12] = 16 x 6 bit, d); value d * (s - 32) * (low2 + 4 hbit - 4)
struct Q3K : Base {
    static constexpr int BB = 110, NW = 3, NE = 2, TAB = 16, NSUB = 2;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void scales16(const uint8_t* sb, int* sc) {
        uint32_t aux[4]; memcpy(aux, sb, 12); const uint32_t k1 = 0x03030303, k2 = 0x0f0f0f0f, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & k2) | (((tmp >> 4) & k1) << 4); aux[3] = ((aux[1] >> 4) & k2) | (((tmp >> 6) & k1) << 4);
        aux[0] = (aux[0] & k2) | (((tmp >> 0) & k1) << 4); aux[1] = (aux[1] & k2) | (((tmp >> 2) & k1) << 4);
        for (int i = 0; i < 16; i++) sc[i] = ((const uint8_t*)aux)[i]; }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) {
        const int half = ib / 4, j = ib % 4; uint8_t q[32]; w[2] = 0;
        for (int t = 0; t < 32; t++) { q[t] = (b[32 + 32 * half + t] >> (2 * j)) & 3; const uint32_t h = (b[t] >> (4 * half + j)) & 1; w[2] |= h << (8 * (t & 3) + (t >> 2)); }
        pack2(q, w); int sc[16]; scales16(b + 96, sc); e = sc[2 * ib] | sc[2 * ib + 1] << 8; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b + 108, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) {
        fs[0] = d[0] * (float)((int)(e & 63) - 32); fs[1] = d[0] * (float)((int)((e >> 8) & 63) - 32); }
    PGB_D static uint32_t word(int k, const uint32_t* w) { return sub_bytes(field2(w, k) | (((w[2] >> k) & 0x01010101u) << 2), 0x04040404u); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char*) { return make_uint2(word(2 * l, w), word(2 * l + 1, w)); }
};
// Q2_0 (ggml type 42): 64 weights = 18 B (d, qs[16]); value (q - 1) * d
struct Q20 : Base {
    static constexpr int BB = 18, BW = 64, NW = 2, NE = 0, TAB = 16;
    static void table(uint8_t* t) { memset(t, 0, TAB); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t&, uint8_t&) {
        uint8_t q[32]; for (int t = 0; t < 32; t++) { const int j = 32 * ib + t; q[t] = (b[2 + j / 4] >> (2 * (j % 4))) & 3; } pack2(q, w); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0]; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t, const char*) { return make_uint2(sub_bytes(field2(w, 2 * l), 0x01010101u), sub_bytes(field2(w, 2 * l + 1), 0x01010101u)); }
};
// IQ1_S: 256 weights = 50 B (d, qs[32], qh u16[8] = 4 x 3 index high bits | scale << 12 | delta sign << 15);
// value d * (2s + 1) * (grid +- 1/8): stored as 8 * grid +- 1 (same table as IQ1M), fs carries the 1/8
struct IQ1S : Base {
    static constexpr int BB = 50, NW = 1, NE = 2, TAB = 16384;
    static void table(uint8_t* t) { IQ1M::table(t); }
    static void rec(const uint8_t* b, int ib, uint32_t* w, uint32_t& e, uint8_t&) { memcpy(w, b + 2 + 4 * ib, 4); uint16_t qh; memcpy(&qh, b + 34 + 2 * ib, 2); e = qh; }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t e, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0] * 0.125f * (float)(2 * ((e >> 12) & 7) + 1); }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) {
        const uint32_t c = (e & 0x8000) ? 0u : 0x02020202u; const uint2 g = tab<uint2>(t, (bidx<3>(w[0], l)) | (((e >> (3 * l)) & 7) << 11));
        return make_uint2((g.x + c) ^ 0x80808080u, (g.y + c) ^ 0x80808080u); }
};
// IQ4_NL (type 20, Cascade 3 experts): 32 weights = 18 B (d, qs[16]: low nibbles 0..15, high nibbles 16..31); same table as IQ4_XS, scale is d alone
struct IQ4NL : Base {
    static constexpr int BB = 18, BW = 32, NW = 4, NE = 0, TAB = 512;
    static void table(uint8_t* t) { IQ4XS::table(t); }
    static void rec(const uint8_t* b, int, uint32_t* w, uint32_t&, uint8_t&) { const uint8_t* q = b + 2; uint8_t o[16];
        for (int i = 0; i < 16; i++) { auto v = [&](int x) { return x < 16 ? q[x] & 15 : q[x - 16] >> 4; }; o[i] = v(2 * i) | v(2 * i + 1) << 4; } memcpy(w, o, 16); }
    static void dh(const uint8_t* b, uint16_t* d) { memcpy(d, b, 2); }
    PGB_D static void scale(const uint32_t*, uint32_t, uint32_t, int, const float* d, float* fs, float*) { fs[0] = d[0]; }
    PGB_D static uint2 pair(int l, const uint32_t* w, uint32_t e, const char* t) { return IQ4XS::pair(l, w, e, t); }
};
// only the types of the supported Cascade 3 files: every type costs three kernels
template <class F> bool visit(uint32_t t, F&& f) { switch (t) { case 20: f(IQ4NL()); return true; case 8: f(Q80()); return true; default: return false; } }
} // namespace pgb
