/* SPDX-License-Identifier: MPL-2.0 */ // types_a.cuh — mode-A (sm_60) record layouts and decoders, one trait per ggml quant type. See pg.cuh for the interface.
// Host code needs ggml-common.h included with GGML_COMMON_DECL_CPP + GGML_COMMON_IMPL_CPP (block structs + grid tables).
// Every layout holds exactly the GGUF bits (lossless); only their order changes.
#pragma once
#include "pg.cuh"
#include <vector>

namespace pg {

static inline void bytes_to_fp16(const uint8_t* src, int n, uint8_t* dst) {   // n unsigned bytes -> n halves
    for (int i = 0; i < n; i++) { __half h = __float2half((float)src[i]); memcpy(dst + 2 * i, &h, 2); }
}

// ---------------- IQ3_S: 256 weights = 110 B (d, qs[64], qh[8], signs[32], scales[4]) ----------------
// record (13 B + shared): idx_k = 9-bit grid index of weights 4k..4k+3
//   w0 = idx0 | idx1<<16, w1 = idx2 | idx3<<16, w2 = idx4 | idx5<<16
//   sign word m (weights 2m, 2m+1) at bits p, p+16: m 0..6 -> w0 p=9+m, 7..13 -> w1 p=m+2, 14,15 -> w2 p=m-5
//   idx6 = w2[11..15] | e[0..3]<<5, idx7 = w2[27..31] | e[4..7]<<5;  SC: scales byte (nibble per sub-block)
struct IQ3S {
    static constexpr int BW = 256, BLOCK_BYTES = 110, NW = 3, NE = 1, RB4 = 55, NGRP = 8, GW = 2, NSUB = 1, GRID_BYTES = 512 * 8, NSCF = 16;
    static constexpr int D_OFF = 0, NDF = 1;      // float halves (d, dmin) in the GGUF block
    static constexpr bool HAS_SC = true, NEED_ASUM = false;
    static constexpr int ND = 1, ACT_EXP = 0;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { bytes_to_fp16((const uint8_t*)iq3s_grid, 512 * 4, g); }
    static void scf(float* s) { for (int i = 0; i < 16; i++) s[i] = (float)(1 + 2 * i); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_iq3_s& x = *(const block_iq3_s*)blk;
        uint32_t idx[8]; for (int k = 0; k < 8; k++) idx[k] = x.qs[8 * ib + k] | (((x.qh[ib] >> k) & 1u) << 8);
        uint32_t sw; memcpy(&sw, x.signs + 4 * ib, 4);
        w[0] = idx[0] | idx[1] << 16; w[1] = idx[2] | idx[3] << 16; w[2] = idx[4] | idx[5] << 16;
        for (int m = 0; m < 16; m++) {
            const int wi = m < 7 ? 0 : m < 14 ? 1 : 2, p = m < 7 ? 9 + m : m < 14 ? 2 + m : m - 5;
            w[wi] |= ((sw >> (2 * m)) & 1u) << p | ((sw >> (2 * m + 1)) & 1u) << (p + 16);
        }
        w[2] |= (idx[6] & 31u) << 11 | (idx[7] & 31u) << 27;
        e = (idx[6] >> 5) | (idx[7] >> 5) << 4;
        scb = x.scales[ib / 2];
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        fs[0] = __half2float(dh[0]) * s_scf[(scb >> (4 * (sb & 1))) & 0xf];
    }
    __device__ __forceinline__ static uint32_t addr(int k, const uint32_t (&w)[NW], uint32_t e) {
        switch (k) {
            case 0: return (w[0] << 3) & 0xff8;
            case 1: return (w[0] >> 13) & 0xff8;
            case 2: return (w[1] << 3) & 0xff8;
            case 3: return (w[1] >> 13) & 0xff8;
            case 4: return (w[2] << 3) & 0xff8;
            case 5: return (w[2] >> 13) & 0xff8;
            case 6: return ((w[2] >> 8) & 0xf8) | ((e & 0xf) << 8);
            default: return ((w[2] >> 24) & 0xf8) | ((e & 0xf0) << 4);
        }
    }
    __device__ __forceinline__ static uint32_t smask(int m, const uint32_t (&w)[NW]) {
        const uint32_t X = m < 7 ? w[0] : m < 14 ? w[1] : w[2];
        const int p = m < 7 ? 9 + m : m < 14 ? 2 + m : m - 5;
        return (X << (15 - p)) & 0x80008000u;
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        const uint2 gv = *(const uint2*)(s_grid + addr(k, w, e));
        o[0] = gv.x ^ smask(2 * k, w); o[1] = gv.y ^ smask(2 * k + 1, w);
    }
};

// ---------------- IQ3_XXS: 256 weights = 98 B (d, qs[64] grid indices, 32 B scales_and_signs) ----------------
// record (12 B + shared): w0, w1 = the 8 index bytes (index k -> weights 4k..4k+3)
//   w2: bit m = sign of weight 2m, bit m+16 = sign of weight 2m+1. The 8th sign of each group of 8 is the parity of the
//   other 7 (ksigns_iq2xs) and is not stored: its slot (bits 19,23,27,31) holds the 4 scale bits; prep() reads the
//   scale, then writes the parities into the slots.
struct IQ3XXS {
    static constexpr int BW = 256, BLOCK_BYTES = 98, NW = 3, NE = 0, RB4 = 49, NGRP = 8, GW = 2, NSUB = 1, GRID_BYTES = 256 * 8, NSCF = 64;
    static constexpr int D_OFF = 0, NDF = 1;      // float halves (d, dmin) in the GGUF block
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static constexpr int ND = 1, ACT_EXP = 0;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { bytes_to_fp16((const uint8_t*)iq3xxs_grid, 256 * 4, g); }
    static void scf(float* s) {
        for (int i = 0; i < 64; i++) {
            const int n = (i & 1) | ((i >> 4) & 1) << 1 | ((i >> 1) & 1) << 2 | ((i >> 5) & 1) << 3;
            s[i] = (0.5f + n) * 0.5f;
        }
    }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_iq3_xxs& x = *(const block_iq3_xxs*)blk;
        memcpy(w, x.qs + 8 * ib, 8);
        uint32_t aux; memcpy(&aux, x.qs + 64 + 4 * ib, 4);
        uint32_t s = 0;
        for (int l = 0; l < 4; l++)
            for (int j = 0; j < 7; j++) {
                const int m = 4 * l + j / 2;
                s |= ((aux >> (7 * l + j)) & 1u) << ((j & 1) ? m + 16 : m);
            }
        for (int q = 0; q < 4; q++) s |= ((aux >> (28 + q)) & 1u) << (4 * q + 19);
        w[2] = s; e = 0; scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&w)[NW], uint32_t, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        const uint32_t w2 = w[2];
        fs[0] = __half2float(dh[0]) * s_scf[((w2 >> 19) & 0x11) | ((w2 >> 26) & 0x22)];
        constexpr uint32_t slot = 0x88880000u;
        const uint32_t wm = w2 & ~slot;
        uint32_t t = wm ^ (wm >> 16);
        t ^= t >> 2; t ^= t >> 1;
        w[2] = wm | ((t << 19) & slot);
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char* s_grid, uint32_t (&o)[GW]) {
        const uint32_t q = k < 4 ? w[0] : w[1];
        const int b = k & 3;
        const uint32_t ad = b == 0 ? (q << 3) & 0x7f8 : (q >> (8 * b - 3)) & 0x7f8;
        const uint2 gv = *(const uint2*)(s_grid + ad);
        o[0] = gv.x ^ ((w[2] << (15 - 2 * k)) & 0x80008000u);
        o[1] = gv.y ^ ((w[2] << (14 - 2 * k)) & 0x80008000u);
    }
};

// ---------------- IQ2_S: 256 weights = 82 B (d, qs[32] index low bytes, signs[32], qh[8], scales[8]) ----------------
// 4 groups of 8 weights per sub-block, 10-bit index into iq2s_grid (8 values in {8,25,43}), scale nibble per 16 weights.
// record (10 B + shared):
//   w0: bit m = sign of weight 2m, bit m+16 = sign of weight 2m+1
//   w1 = idx0 (0-9) | idx3[0..5] (10-15) | idx1 (16-25) | idx3[6..9] (26-29) | sc1[2..3] (30-31)
//   e  = idx2 (0-9) | sc0 (10-13) | sc1[0..1] (14-15)
// grid in shared memory: 1024 entries x 8 halves (16 KB)
struct IQ2S {
    static constexpr int BW = 256, BLOCK_BYTES = 82, NW = 2, NE = 2, RB4 = 41, NGRP = 4, GW = 4, NSUB = 2, GRID_BYTES = 1024 * 16, NSCF = 16;
    static constexpr int D_OFF = 0, NDF = 1;      // float halves (d, dmin) in the GGUF block
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static constexpr int ND = 1, ACT_EXP = 0;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { bytes_to_fp16((const uint8_t*)iq2s_grid, 1024 * 8, g); }
    static void scf(float* s) { for (int i = 0; i < 16; i++) s[i] = (0.5f + i) * 0.25f; }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_iq2_s& x = *(const block_iq2_s*)blk;
        uint32_t idx[4];
        for (int l = 0; l < 4; l++) idx[l] = x.qs[4 * ib + l] | ((x.qh[ib] >> (2 * l)) & 3u) << 8;
        uint32_t s = 0;
        for (int l = 0; l < 4; l++)
            for (int j = 0; j < 8; j++) {
                const int m = 4 * l + j / 2;
                s |= ((x.qs[32 + 4 * ib + l] >> j) & 1u) << ((j & 1) ? m + 16 : m);
            }
        const uint32_t sc0 = x.scales[ib] & 0xf, sc1 = x.scales[ib] >> 4;
        w[0] = s;
        w[1] = idx[0] | (idx[3] & 63u) << 10 | idx[1] << 16 | (idx[3] >> 6) << 26 | (sc1 >> 2) << 30;
        e = idx[2] | sc0 << 10 | (sc1 & 3u) << 14;
        scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&w)[NW], uint32_t e, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        const float d = __half2float(dh[0]);
        fs[0] = d * s_scf[(e >> 10) & 0xf];
        fs[1] = d * s_scf[((e >> 14) & 3) | ((w[1] >> 28) & 0xc)];
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        uint32_t ad;
        switch (k) {
            case 0: ad = (w[1] << 4) & 0x3ff0; break;
            case 1: ad = (w[1] >> 12) & 0x3ff0; break;
            case 2: ad = (e << 4) & 0x3ff0; break;
            default: ad = ((w[1] >> 6) & 0x3f0) | ((w[1] >> 16) & 0x3c00); break;
        }
        const uint4 gv = *(const uint4*)(s_grid + ad);
        o[0] = gv.x ^ ((w[0] << (15 - 4 * k)) & 0x80008000u);
        o[1] = gv.y ^ ((w[0] << (14 - 4 * k)) & 0x80008000u);
        o[2] = gv.z ^ ((w[0] << (13 - 4 * k)) & 0x80008000u);
        o[3] = gv.w ^ ((w[0] << (12 - 4 * k)) & 0x80008000u);
    }
};

// ---------------- k-quants with small integer values: "subnormal" fp16 decode ----------------
// An unsigned integer q < 1024 placed in the low bits of an fp16 word is the subnormal q * 2^-24, exactly; HFMA2 on
// Pascal handles subnormals at full rate. These types use activations scaled to |x| < 2^14 (ACT_EXP = 14) so products
// stay normal for all but tiny activations (their error is bounded by 2^-25 absolute), and fold 2^24 into the scale.
// Offsets/mins are applied through per-16 activation sums: dot = sum(q*a)*fs - sum(a)*fm.
static constexpr float P24 = 16777216.f;

// ---------------- Q3_K: 256 weights = 110 B (hmask[32], qs[64], scales[12] = 16 x 6-bit, d at 108) ----------------
// weight value d * (sc - 32) * (f - 4), f = low2 | hbit << 2 in 0..7, scale per 16 weights.
// record (13.5 B + shared): pair p (weights 2p, 2p+1), p < 15: word p/5, f(2p) at bits 3i, f(2p+1) at 3i+16 (i = p%5);
//   pair 15: bit b of f(30) at bit 15 of word b, bit b of f(31) at bit 31 of word b.
//   e = s0 | (s1 & 3) << 6, SC nibble = s1 >> 2     (s0, s1 = 6-bit scales of the two 16-weight halves)
struct Q3K {
    static constexpr int BW = 256, BLOCK_BYTES = 110, NW = 3, NE = 1, ND = 1, RB4 = 55, NGRP = 8, GW = 2, NSUB = 2, GRID_BYTES = 16, NSCF = 64;
    static constexpr int D_OFF = 108, NDF = 1;      // float halves (d, dmin) in the GGUF block
    static constexpr int ACT_EXP = 14;
    static constexpr bool HAS_SC = true, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk + 108, 2); }
    static void grid(uint8_t* g) { memset(g, 0, GRID_BYTES); }
    static void scf(float* s) { for (int i = 0; i < 64; i++) s[i] = (float)(i - 32); }
    static void scales16(const block_q3_K& x, int* sc) {
        uint32_t aux[4]; memcpy(aux, x.scales, 12);
        const uint32_t kmask1 = 0x03030303, kmask2 = 0x0f0f0f0f, tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        for (int i = 0; i < 16; i++) sc[i] = ((const uint8_t*)aux)[i];          // 0..63 (value - 32 is the signed scale)
    }
    static void fields(const block_q3_K& x, int ib, uint32_t* f) {
        const int half = ib / 4, j = ib % 4;
        for (int t = 0; t < 32; t++)
            f[t] = ((x.qs[32 * half + t] >> (2 * j)) & 3u) | (((x.hmask[t] >> (4 * half + j)) & 1u) << 2);
    }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_q3_K& x = *(const block_q3_K*)blk;
        uint32_t f[32]; fields(x, ib, f);
        w[0] = w[1] = w[2] = 0;
        for (int p = 0; p < 15; p++) w[p / 5] |= f[2 * p] << (3 * (p % 5)) | f[2 * p + 1] << (3 * (p % 5) + 16);
        for (int b = 0; b < 3; b++) w[b] |= ((f[30] >> b) & 1u) << 15 | ((f[31] >> b) & 1u) << 31;
        int sc[16]; scales16(x, sc);
        const int half = ib / 4, j = ib % 4;
        const uint32_t s0 = sc[8 * half + 2 * j], s1 = sc[8 * half + 2 * j + 1];
        e = s0 | (s1 & 3u) << 6;
        scb = 0;
        if (ib % 2 == 0) {                                   // nibbles of this sub-block and the next one
            const uint32_t t1 = sc[8 * half + 2 * (j + 1) + 1];
            scb = (uint8_t)((s1 >> 2) | (t1 >> 2) << 4);
        }
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const float d = __half2float(dh[0]);
        const float c0 = d * s_scf[e & 63], c1 = d * s_scf[(e >> 6) | (((scb >> (4 * (sb & 1))) & 0xf) << 2)];
        fs[0] = c0 * P24; fs[1] = c1 * P24; fm[0] = 4.f * c0; fm[1] = 4.f * c1;
    }
    __device__ __forceinline__ static uint32_t pair(int p, const uint32_t (&w)[NW]) {
        if (p < 15) return (w[p / 5] >> (3 * (p % 5))) & 0x00070007u;
        return ((w[0] >> 15) & 0x10001u) | ((w[1] >> 14) & 0x20002u) | ((w[2] >> 13) & 0x40004u);
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char*, uint32_t (&o)[GW]) {
        o[0] = pair(2 * k, w); o[1] = pair(2 * k + 1, w);
    }
};

// ---------------- Q2_K: 256 weights = 84 B (scales[16] = sc | m<<4, qs[64], d at 80, dmin at 82) ----------------
// weight value d * sc * q - dmin * m, q in 0..3, scale/min per 16 weights.
// record (10 B + shared d, dmin): pair p: word p/8, q(2p) at bits 2i, q(2p+1) at 2i+16 (i = p%8); e = scales byte of
//   the two 16-weight halves (low byte first half).
struct Q2K {
    static constexpr int BW = 256, BLOCK_BYTES = 84, NW = 2, NE = 2, ND = 2, RB4 = 42, NGRP = 8, GW = 2, NSUB = 2, GRID_BYTES = 16, NSCF = 16;
    static constexpr int D_OFF = 80, NDF = 2;      // float halves (d, dmin) in the GGUF block
    static constexpr int ACT_EXP = 14;
    static constexpr bool HAS_SC = false, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk + 80, 4); }
    static void grid(uint8_t* g) { memset(g, 0, GRID_BYTES); }
    static void scf(float* s) { for (int i = 0; i < 16; i++) s[i] = (float)i; }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_q2_K& x = *(const block_q2_K*)blk;
        const int half = ib / 4, j = ib % 4;
        w[0] = w[1] = 0;
        for (int t = 0; t < 32; t++) {
            const uint32_t q = (x.qs[32 * half + t] >> (2 * j)) & 3u;
            const int p = t / 2;
            w[p / 8] |= q << (2 * (p % 8) + 16 * (t & 1));
        }
        e = x.scales[8 * half + 2 * j] | (uint32_t)x.scales[8 * half + 2 * j + 1] << 8;
        scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const float d = __half2float(dh[0]) * P24, dm = __half2float(dh[1]);
        fs[0] = d * s_scf[e & 0xf];         fm[0] = dm * s_scf[(e >> 4) & 0xf];
        fs[1] = d * s_scf[(e >> 8) & 0xf];  fm[1] = dm * s_scf[(e >> 12) & 0xf];
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char*, uint32_t (&o)[GW]) {
        const int p0 = 2 * k, p1 = 2 * k + 1;
        o[0] = (w[p0 / 8] >> (2 * (p0 % 8))) & 0x00030003u;
        o[1] = (w[p1 / 8] >> (2 * (p1 % 8))) & 0x00030003u;
    }
};

// ---------------- IQ4_XS: 256 weights = 136 B (d, scales_h u16, scales_l[4], qs[128] nibbles into kvalues_iq4nl) -----
// weight value d * (ls - 32) * kvalues_iq4nl[q], ls 6-bit per sub-block (low nibble in scales_l, 2 high bits in scales_h).
// record (16.5 B + shared d, scales_h): byte p of the 16 = pair (2p, 2p+1): low nibble weight 2p, high nibble 2p+1;
//   SC = scales_l byte (nibble per sub-block); the block's scales_h rides along as the second shared half.
// table: 256 entries of half2 (kvalues[lo], kvalues[hi]).
struct IQ4XS {
    static constexpr int BW = 256, BLOCK_BYTES = 136, NW = 4, NE = 0, ND = 2, RB4 = 68, NGRP = 8, GW = 2, NSUB = 1, GRID_BYTES = 1024, NSCF = 64;
    static constexpr int D_OFF = 0, NDF = 1;      // float halves (d, dmin) in the GGUF block
    static constexpr int ACT_EXP = 0;
    static constexpr bool HAS_SC = true, NEED_ASUM = false;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 4); }
    static void grid(uint8_t* g) {
        for (int i = 0; i < 256; i++) {
            __half v[2] = { __float2half((float)kvalues_iq4nl[i & 15]), __float2half((float)kvalues_iq4nl[i >> 4]) };
            memcpy(g + 4 * i, v, 4);
        }
    }
    static void scf(float* s) { for (int i = 0; i < 64; i++) s[i] = (float)(i - 32); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const block_iq4_xs& x = *(const block_iq4_xs*)blk;
        uint8_t nib[32];
        for (int j = 0; j < 16; j++) { nib[j] = x.qs[16 * ib + j] & 0xf; nib[j + 16] = x.qs[16 * ib + j] >> 4; }
        uint8_t by[16]; for (int p = 0; p < 16; p++) by[p] = nib[2 * p] | nib[2 * p + 1] << 4;
        memcpy(w, by, 16);
        e = 0; scb = x.scales_l[ib / 2];
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        const uint32_t hs = __half_as_ushort(dh[1]);
        const uint32_t ls = ((scb >> (4 * (sb & 1))) & 0xf) | ((hs >> (2 * (sb & 7))) & 3u) << 4;
        fs[0] = __half2float(dh[0]) * s_scf[ls];
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char* s_grid, uint32_t (&o)[GW]) {
        const uint32_t W = w[k / 2];
        const uint32_t a0 = (k & 1) ? (W >> 14) & 0x3fc : (W << 2) & 0x3fc;
        const uint32_t a1 = (k & 1) ? (W >> 22) & 0x3fc : (W >> 6) & 0x3fc;
        o[0] = *(const uint32_t*)(s_grid + a0); o[1] = *(const uint32_t*)(s_grid + a1);
    }
};

// ---------------- shared helpers for the "7 signs + parity" groups (IQ2_XXS, IQ2_XS, IQ3_XXS) ----------------
// sign word: bit m = sign of weight 2m, bit m+16 = sign of weight 2m+1 (m = 0..15, group l = m/4). The 8th sign of a
// group is the parity of its 7 stored signs; its slot (bits 19,23,27,31) carries 4 other bits until parity_fill().
static inline uint32_t signs_from_7bit(const uint32_t g7[4]) {
    uint32_t s = 0;
    for (int l = 0; l < 4; l++)
        for (int j = 0; j < 7; j++) { const int m = 4 * l + j / 2; s |= ((g7[l] >> j) & 1u) << ((j & 1) ? m + 16 : m); }
    return s;
}
static inline uint32_t slot_bits(uint32_t nib) { uint32_t s = 0; for (int q = 0; q < 4; q++) s |= ((nib >> q) & 1u) << (4 * q + 19); return s; }
static inline void scattered_scale_table(float* s, float (*f)(int)) {   // index = ((w>>19)&0x11) | ((w>>26)&0x22)
    for (int i = 0; i < 64; i++) { const int n = (i & 1) | ((i >> 4) & 1) << 1 | ((i >> 1) & 1) << 2 | ((i >> 5) & 1) << 3; s[i] = f(n); }
}
__device__ __forceinline__ uint32_t slot_index(uint32_t w) { return ((w >> 19) & 0x11) | ((w >> 26) & 0x22); }
__device__ __forceinline__ uint32_t parity_fill(uint32_t w) {
    constexpr uint32_t slot = 0x88880000u;
    const uint32_t wm = w & ~slot;
    uint32_t t = wm ^ (wm >> 16);
    t ^= t >> 2; t ^= t >> 1;
    return wm | ((t << 19) & slot);
}
__device__ __forceinline__ uint32_t smask16(uint32_t w, int m) { return (w << (15 - m)) & 0x80008000u; }

// ---------------- IQ2_XXS: 256 weights = 66 B (d, 8 B per sub-block: 4 index bytes + 4x7 signs + 4-bit scale) -------
// record (8 B + shared): w0 = 4 index bytes (index k -> weights 8k..8k+7, iq2xxs_grid 256 x 8 values),
//   w1 = sign word, scale nibble in the parity slots. value = d * (0.5 + sc) * 0.25 * grid * sign
struct IQ2XXS {
    static constexpr int BW = 256, BLOCK_BYTES = 66, NW = 2, NE = 0, ND = 1, RB4 = 33, NGRP = 4, GW = 4, NSUB = 1, GRID_BYTES = 256 * 16, NSCF = 64;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 0;
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { bytes_to_fp16((const uint8_t*)iq2xxs_grid, 256 * 8, g); }
    static void scf(float* s) { scattered_scale_table(s, [](int n) { return (0.5f + n) * 0.25f; }); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        uint32_t aux[2]; memcpy(aux, blk + 2 + 8 * ib, 8);
        const uint32_t g7[4] = { aux[1] & 127, (aux[1] >> 7) & 127, (aux[1] >> 14) & 127, (aux[1] >> 21) & 127 };
        w[0] = aux[0]; w[1] = signs_from_7bit(g7) | slot_bits(aux[1] >> 28); e = 0; scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&w)[NW], uint32_t, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        fs[0] = __half2float(dh[0]) * s_scf[slot_index(w[1])];
        w[1] = parity_fill(w[1]);
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char* s_grid, uint32_t (&o)[GW]) {
        const uint32_t ad = k == 0 ? (w[0] << 4) & 0xff0 : (w[0] >> (8 * k - 4)) & 0xff0;
        const uint4 gv = *(const uint4*)(s_grid + ad);
        o[0] = gv.x ^ smask16(w[1], 4 * k); o[1] = gv.y ^ smask16(w[1], 4 * k + 1);
        o[2] = gv.z ^ smask16(w[1], 4 * k + 2); o[3] = gv.w ^ smask16(w[1], 4 * k + 3);
    }
};

// ---------------- IQ2_XS: 256 weights = 74 B (d, qs u16[32] = 9-bit index | 7 signs << 9, scales[8]) ----------------
// record (9 B + shared): w0 = sign word with the second scale nibble in the parity slots,
//   w1 = idx0 | idx2[0..6] << 9 | idx1 << 16 | idx3[0..6] << 25,  e = idx2[7..8] | idx3[7..8] << 2 | sc0 << 4
struct IQ2XS {
    static constexpr int BW = 256, BLOCK_BYTES = 74, NW = 2, NE = 1, ND = 1, RB4 = 37, NGRP = 4, GW = 4, NSUB = 2, GRID_BYTES = 512 * 16, NSCF = 80;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 0;
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { bytes_to_fp16((const uint8_t*)iq2xs_grid, 512 * 8, g); }
    static void scf(float* s) {
        scattered_scale_table(s, [](int n) { return (0.5f + n) * 0.25f; });
        for (int i = 0; i < 16; i++) s[64 + i] = (0.5f + i) * 0.25f;
    }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        uint16_t q[4]; memcpy(q, blk + 2 + 8 * ib, 8);
        const uint8_t sc = blk[2 + 64 + ib];
        uint32_t idx[4], g7[4];
        for (int l = 0; l < 4; l++) { idx[l] = q[l] & 511; g7[l] = q[l] >> 9; }
        w[0] = signs_from_7bit(g7) | slot_bits(sc >> 4);
        w[1] = idx[0] | (idx[2] & 127) << 9 | idx[1] << 16 | (idx[3] & 127) << 25;
        e = (idx[2] >> 7) | (idx[3] >> 7) << 2 | (sc & 15u) << 4;
        scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&w)[NW], uint32_t e, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        const float d = __half2float(dh[0]);
        fs[0] = d * s_scf[64 + (e >> 4)];
        fs[1] = d * s_scf[slot_index(w[0])];
        w[0] = parity_fill(w[0]);
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        uint32_t ad;
        switch (k) {
            case 0: ad = (w[1] << 4) & 0x1ff0; break;
            case 1: ad = (w[1] >> 12) & 0x1ff0; break;
            case 2: ad = ((w[1] >> 5) & 0x7f0) | ((e & 3) << 11); break;
            default: ad = ((w[1] >> 21) & 0x7f0) | ((e & 0xc) << 9); break;
        }
        const uint4 gv = *(const uint4*)(s_grid + ad);
        o[0] = gv.x ^ smask16(w[0], 4 * k); o[1] = gv.y ^ smask16(w[0], 4 * k + 1);
        o[2] = gv.z ^ smask16(w[0], 4 * k + 2); o[3] = gv.w ^ smask16(w[0], 4 * k + 3);
    }
};

// ---------------- IQ1_S / IQ1_M: grid values in {-1, 0, 1} (iq1s_grid, 2048 x 8), plus a +-1/8 shift per group ----
// fp16 table 2048 x 8 halves (32 KB). The shift is added to the fetched words with one HADD2 each (exact in fp16).
static inline void iq1_grid(uint8_t* g) {
    const int8_t* v = (const int8_t*)iq1s_grid;
    for (int i = 0; i < 2048 * 8; i++) { __half h = __float2half((float)v[i]); memcpy(g + 2 * i, &h, 2); }
}
__device__ __forceinline__ uint32_t delta2(uint32_t neg) {   // neg = 0 or 0x8000 -> half2(+-0.125, +-0.125)
    return 0x30003000u | neg | (neg << 16);
}
__device__ __forceinline__ void iq1_fetch(uint32_t ad, uint32_t dl, const char* s_grid, uint32_t (&o)[4]) {
    const uint4 gv = *(const uint4*)(s_grid + ad);
    const __half2 D = *(const __half2*)&dl;
    __half2 t;
    t = __hadd2(*(const __half2*)&gv.x, D); o[0] = *(uint32_t*)&t;
    t = __hadd2(*(const __half2*)&gv.y, D); o[1] = *(uint32_t*)&t;
    t = __hadd2(*(const __half2*)&gv.z, D); o[2] = *(uint32_t*)&t;
    t = __hadd2(*(const __half2*)&gv.w, D); o[3] = *(uint32_t*)&t;
}

// IQ1_S: 256 weights = 50 B (d, qs[32] index low bytes, qh u16[8] = 4x3 index high bits | scale<<12 | delta sign<<15)
// record (6 B + shared): w0 = 4 index bytes, e = qh (unchanged).  value = d * (2*s+1) * (grid + delta)
struct IQ1S {
    static constexpr int BW = 256, BLOCK_BYTES = 50, NW = 1, NE = 2, ND = 1, RB4 = 25, NGRP = 4, GW = 4, NSUB = 1, GRID_BYTES = 2048 * 16, NSCF = 8;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 0;
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { iq1_grid(g); }
    static void scf(float* s) { for (int i = 0; i < 8; i++) s[i] = (float)(2 * i + 1); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        memcpy(w, blk + 2 + 4 * ib, 4);
        uint16_t qh; memcpy(&qh, blk + 2 + 32 + 2 * ib, 2);
        e = qh; scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        fs[0] = __half2float(dh[0]) * s_scf[(e >> 12) & 7];
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        const uint32_t lo = k == 0 ? (w[0] << 4) & 0xff0 : (w[0] >> (8 * k - 4)) & 0xff0;
        iq1_fetch(lo | ((e >> (3 * k)) & 7) << 12, delta2(e & 0x8000), s_grid, o);
    }
};

// IQ1_M: 256 weights = 56 B (qs[32], qh[16] = per group 3 index high bits + delta sign, scales u16[4] = 2 x (3+3) bits per
// sub-block pair + 4 bits of the fp16 block scale in the top nibble of each). No d field: it is assembled.
// record (6.5 B + shared): w0 = 4 index bytes, e = qh[2ib] | qh[2ib+1] << 8, SC nibble = low 4 of the 6 scale bits;
//   shared halves: d (assembled fp16), and the top 2 scale bits of all 8 sub-blocks.
struct IQ1M {
    static constexpr int BW = 256, BLOCK_BYTES = 56, NW = 1, NE = 2, ND = 2, RB4 = 28, NGRP = 4, GW = 4, NSUB = 2, GRID_BYTES = 2048 * 16, NSCF = 8;
    static constexpr int D_OFF = -1, NDF = 0, ACT_EXP = 0;
    static constexpr bool HAS_SC = true, NEED_ASUM = false;
    static uint32_t six(const uint8_t* blk, int ib) { uint16_t sc; memcpy(&sc, blk + 48 + 2 * (ib / 2), 2); return (sc >> (6 * (ib % 2))) & 63; }
    static void get_d(const uint8_t* blk, uint16_t* d) {
        uint16_t sc[4]; memcpy(sc, blk + 48, 8);
        d[0] = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        d[1] = 0; for (int ib = 0; ib < 8; ib++) d[1] |= (uint16_t)((six(blk, ib) >> 4) << (2 * ib));
    }
    static void set_d(uint8_t* blk, uint16_t h) {                // test data: put an fp16 scale into the top nibbles
        uint16_t sc[4]; memcpy(sc, blk + 48, 8);
        for (int i = 0; i < 4; i++) sc[i] = (sc[i] & 0x0fff) | (uint16_t)(((h >> (4 * i)) & 0xf) << 12);
        memcpy(blk + 48, sc, 8);
    }
    static void grid(uint8_t* g) { iq1_grid(g); }
    static void scf(float* s) { for (int i = 0; i < 8; i++) s[i] = (float)(2 * i + 1); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        memcpy(w, blk + 4 * ib, 4);
        e = blk[32 + 2 * ib] | (uint32_t)blk[32 + 2 * ib + 1] << 8;
        scb = (uint8_t)((six(blk, ib) & 15) | (ib % 2 == 0 ? (six(blk, ib + 1) & 15) << 4 : 0));
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) {
        const uint32_t s6 = ((scb >> (4 * (sb & 1))) & 0xf) | ((__half_as_ushort(dh[1]) >> (2 * (sb & 7))) & 3u) << 4;
        const float d = __half2float(dh[0]);
        fs[0] = d * s_scf[s6 & 7]; fs[1] = d * s_scf[s6 >> 3];
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        const uint32_t lo = k == 0 ? (w[0] << 4) & 0xff0 : (w[0] >> (8 * k - 4)) & 0xff0;
        iq1_fetch(lo | ((e >> (4 * k)) & 7) << 12, delta2((e << (12 - 4 * k)) & 0x8000), s_grid, o);
    }
};

// ---------------- Q4_K: 256 weights = 144 B (d, dmin, scales[12] = 8 x (6-bit sc, 6-bit m), qs[128] nibbles) --------
// value d * sc * q - dmin * m, q in 0..15, per 32 weights. Subnormal decode like Q2_K.
// record (17.5 B + shared d, dmin): pair p: word p/4, q(2p) at bits 4i, q(2p+1) at 4i+16 (i = p%4);
//   e = sc | (m & 3) << 6, SC nibble = m >> 2
struct Q4K {
    static constexpr int BW = 256, BLOCK_BYTES = 144, NW = 4, NE = 1, ND = 2, RB4 = 72, NGRP = 8, GW = 2, NSUB = 2, GRID_BYTES = 16, NSCF = 64;
    static constexpr int D_OFF = 0, NDF = 2, ACT_EXP = 14;
    static constexpr bool HAS_SC = true, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 4); }
    static void grid(uint8_t* g) { memset(g, 0, GRID_BYTES); }
    static void scf(float* s) { for (int i = 0; i < 64; i++) s[i] = (float)i; }
    static void scmin(const uint8_t* q, int j, uint32_t& d, uint32_t& m) {
        if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
        else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const uint8_t* qs = blk + 16 + 32 * (ib / 2);
        uint32_t q[32]; for (int l = 0; l < 32; l++) q[l] = (ib & 1) ? qs[l] >> 4 : qs[l] & 15;
        for (int i = 0; i < 4; i++) w[i] = 0;
        for (int p = 0; p < 16; p++) w[p / 4] |= q[2 * p] << (4 * (p % 4)) | q[2 * p + 1] << (4 * (p % 4) + 16);
        uint32_t sc, m; scmin(blk + 4, ib, sc, m);
        e = sc | (m & 3) << 6;
        scb = 0;
        if (ib % 2 == 0) { uint32_t sc1, m1; scmin(blk + 4, ib + 1, sc1, m1); scb = (uint8_t)((m >> 2) | (m1 >> 2) << 4); }
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const float a = __half2float(dh[0]) * P24 * s_scf[e & 63];
        const float b = __half2float(dh[1]) * s_scf[(e >> 6) | (((scb >> (4 * (sb & 1))) & 0xf) << 2)];
        fs[0] = fs[1] = a; fm[0] = fm[1] = b;
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char*, uint32_t (&o)[GW]) {
        const int p0 = 2 * k, p1 = 2 * k + 1;
        o[0] = (w[p0 / 4] >> (4 * (p0 % 4))) & 0x000f000fu;
        o[1] = (w[p1 / 4] >> (4 * (p1 % 4))) & 0x000f000fu;
    }
};

// ---------------- Q8_0: 32 weights = 34 B (d, qs[32] int8) ----------------
// record (32 B + d): the bytes XOR 0x80 (bijective), so fp16 = (0x6400 | u) - 1152 = q exactly (PRMT + HSUB2).
struct Q80 {
    static constexpr int BW = 32, BLOCK_BYTES = 34, NW = 8, NE = 0, ND = 1, RB4 = 136, NGRP = 8, GW = 2, NSUB = 1, GRID_BYTES = 16, NSCF = 1;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 0;
    static constexpr bool HAS_SC = false, NEED_ASUM = false;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { memset(g, 0, GRID_BYTES); }
    static void scf(float* s) { s[0] = 1.f; }
    static void repack_sb(const uint8_t* blk, int, uint32_t* w, uint32_t& e, uint8_t& scb) {
        uint8_t b[32]; for (int i = 0; i < 32; i++) b[i] = blk[2 + i] ^ 0x80;
        memcpy(w, b, 32); e = 0; scb = 0;
    }
    __device__ __forceinline__ static void prep(const float*, uint32_t (&)[NW], uint32_t, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&)[NSUB]) { fs[0] = __half2float(dh[0]); }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char*, uint32_t (&o)[GW]) {
        const __half2 off = __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));   // 1152
        uint32_t a = __byte_perm(w[k], 0x64646464u, 0x4140), b = __byte_perm(w[k], 0x64646464u, 0x4342);
        __half2 x = __hsub2(*(const __half2*)&a, off), y = __hsub2(*(const __half2*)&b, off);
        o[0] = *(uint32_t*)&x; o[1] = *(uint32_t*)&y;
    }
};

// ---------------- Q2_0 (type 42): 64 weights = 18 B (d, qs[16] 2-bit), value (q - 1) * d ----------------
// record (8 B + shared d per 2 sub-blocks): pairs as Q2_K. Subnormal decode; the -1 goes through activation sums.
struct Q20 {
    static constexpr int BW = 64, BLOCK_BYTES = 18, NW = 2, NE = 0, ND = 1, RB4 = 36, NGRP = 8, GW = 2, NSUB = 2, GRID_BYTES = 16, NSCF = 1;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 14;
    static constexpr bool HAS_SC = false, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { memset(g, 0, GRID_BYTES); }
    static void scf(float* s) { s[0] = 1.f; }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        w[0] = w[1] = 0;
        for (int t = 0; t < 32; t++) {
            const int j = 32 * ib + t;
            const uint32_t q = (blk[2 + j / 4] >> (2 * (j % 4))) & 3u;
            const int p = t / 2;
            w[p / 8] |= q << (2 * (p % 8) + 16 * (t & 1));
        }
        e = 0; scb = 0;
    }
    __device__ __forceinline__ static void prep(const float*, uint32_t (&)[NW], uint32_t, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const float d = __half2float(dh[0]);
        fs[0] = fs[1] = d * P24; fm[0] = fm[1] = d;
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t, const char*, uint32_t (&o)[GW]) {
        const int p0 = 2 * k, p1 = 2 * k + 1;
        o[0] = (w[p0 / 8] >> (2 * (p0 % 8))) & 0x00030003u;
        o[1] = (w[p1 / 8] >> (2 * (p1 % 8))) & 0x00030003u;
    }
};

// ---------------- IQ1 v2: indices packed for cheap addresses, the +-1/8 shift through activation sums ----------------
// record (6 B + shared): w0 = idx0 | idx3[0..4] << 11 | idx1 << 16 | idx3[5..9] << 27   (11-bit grid indices)
//                       e  = idx2 | idx3[10] << 11 | X << 12
//   IQ1_S: X = 3-bit scale | delta sign << 3;   IQ1_M: X = the 4 delta signs (one per 8 weights)
// dot = sum_seg fs * sum(grid*a) - fm * sum(a),  fm = -dl * delta
__device__ __forceinline__ void iq1v2_fetch(int k, uint32_t w0, uint32_t e, const char* s_grid, uint32_t (&o)[4]) {
    uint32_t ad;
    switch (k) {
        case 0: ad = (w0 << 4) & 0x7ff0; break;
        case 1: ad = (w0 >> 12) & 0x7ff0; break;
        case 2: ad = (e << 4) & 0x7ff0; break;
        default: ad = ((w0 >> 7) & 0x1f0) | ((w0 >> 18) & 0x3e00) | ((e << 3) & 0x4000); break;
    }
    const uint4 gv = *(const uint4*)(s_grid + ad);
    o[0] = gv.x; o[1] = gv.y; o[2] = gv.z; o[3] = gv.w;
}
static inline void iq1v2_pack(const uint32_t idx[4], uint32_t X, uint32_t* w, uint32_t& e) {
    w[0] = idx[0] | (idx[3] & 31u) << 11 | idx[1] << 16 | ((idx[3] >> 5) & 31u) << 27;
    e = idx[2] | ((idx[3] >> 10) & 1u) << 11 | X << 12;
}
struct IQ1S2 {
    static constexpr int BW = 256, BLOCK_BYTES = 50, NW = 1, NE = 2, ND = 1, RB4 = 25, NGRP = 4, GW = 4, NSUB = 1, GRID_BYTES = 2048 * 16, NSCF = 8;
    static constexpr int D_OFF = 0, NDF = 1, ACT_EXP = 0;
    static constexpr bool HAS_SC = false, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { memcpy(d, blk, 2); }
    static void grid(uint8_t* g) { iq1_grid(g); }
    static void scf(float* s) { for (int i = 0; i < 8; i++) s[i] = (float)(2 * i + 1); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        uint16_t qh; memcpy(&qh, blk + 2 + 32 + 2 * ib, 2);
        uint32_t idx[4]; for (int l = 0; l < 4; l++) idx[l] = blk[2 + 4 * ib + l] | ((qh >> (3 * l)) & 7u) << 8;
        iq1v2_pack(idx, qh >> 12, w, e); scb = 0;
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t, int, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const float dl = __half2float(dh[0]) * s_scf[(e >> 12) & 7];
        fs[0] = dl; fm[0] = (e & 0x8000) ? 0.125f * dl : -0.125f * dl;
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        iq1v2_fetch(k, w[0], e, s_grid, o);
    }
};
struct IQ1M2 {
    static constexpr int BW = 256, BLOCK_BYTES = 56, NW = 1, NE = 2, ND = 2, RB4 = 28, NGRP = 4, GW = 4, NSUB = 4, GRID_BYTES = 2048 * 16, NSCF = 8;
    static constexpr int D_OFF = -1, NDF = 0, ACT_EXP = 0;
    static constexpr bool HAS_SC = true, NEED_ASUM = true;
    static void get_d(const uint8_t* blk, uint16_t* d) { IQ1M::get_d(blk, d); }
    static void set_d(uint8_t* blk, uint16_t h) { IQ1M::set_d(blk, h); }
    static void grid(uint8_t* g) { iq1_grid(g); }
    static void scf(float* s) { for (int i = 0; i < 8; i++) s[i] = (float)(2 * i + 1); }
    static void repack_sb(const uint8_t* blk, int ib, uint32_t* w, uint32_t& e, uint8_t& scb) {
        const uint8_t q0 = blk[32 + 2 * ib], q1 = blk[32 + 2 * ib + 1];
        const uint32_t idx[4] = { blk[4 * ib] | (q0 & 7u) << 8, blk[4 * ib + 1] | ((q0 >> 4) & 7u) << 8,
                                  blk[4 * ib + 2] | (q1 & 7u) << 8, blk[4 * ib + 3] | ((q1 >> 4) & 7u) << 8 };
        const uint32_t X = ((q0 >> 3) & 1u) | ((q0 >> 7) & 1u) << 1 | ((q1 >> 3) & 1u) << 2 | ((q1 >> 7) & 1u) << 3;
        iq1v2_pack(idx, X, w, e);
        scb = (uint8_t)((IQ1M::six(blk, ib) & 15) | (ib % 2 == 0 ? (IQ1M::six(blk, ib + 1) & 15) << 4 : 0));
    }
    __device__ __forceinline__ static void prep(const float* s_scf, uint32_t (&)[NW], uint32_t e, uint32_t scb, int sb, const __half (&dh)[ND],
                                                float (&fs)[NSUB], float (&fm)[NSUB]) {
        const uint32_t s6 = ((scb >> (4 * (sb & 1))) & 0xf) | ((__half_as_ushort(dh[1]) >> (2 * (sb & 7))) & 3u) << 4;
        const float d = __half2float(dh[0]);
        const float dl1 = d * s_scf[s6 & 7], dl2 = d * s_scf[s6 >> 3];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float dl = k < 2 ? dl1 : dl2;
            fs[k] = dl; fm[k] = ((e >> (12 + k)) & 1) ? 0.125f * dl : -0.125f * dl;
        }
    }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        iq1v2_fetch(k, w[0], e, s_grid, o);
    }
};

// ---------------- IQ1 v3: compact table (occupancy) ----------------
// Each 4-value half of an iq1s_grid entry is one of at most 81 patterns in {-1,0,1}^4. Shared memory holds
// [2048 x u16: pattern id of the low | high half << 8][patterns x 4 halves] = 4 KB + <= 2 KB instead of 32 KB.
static inline void iq1_compact(uint8_t* g) {
    memset(g, 0, 6144);
    const int8_t* v = (const int8_t*)iq1s_grid;
    std::vector<uint32_t> pats;                                // packed 4 x int8
    auto pid = [&](const int8_t* q) {
        uint32_t key; memcpy(&key, q, 4);
        for (size_t i = 0; i < pats.size(); i++) if (pats[i] == key) return (int)i;
        pats.push_back(key); return (int)pats.size() - 1;
    };
    for (int i = 0; i < 2048; i++) {
        const int lo = pid(v + 8 * i), hi = pid(v + 8 * i + 4);
        const uint16_t c = (uint16_t)(lo | hi << 8); memcpy(g + 2 * i, &c, 2);
    }
    if (pats.size() > 256) { fprintf(stderr, "iq1: %zu patterns\n", pats.size()); exit(1); }
    for (size_t p = 0; p < pats.size(); p++)
        for (int j = 0; j < 4; j++) { __half h = __float2half((float)(int8_t)(pats[p] >> (8 * j))); memcpy(g + 4096 + 8 * p + 2 * j, &h, 2); }
}
__device__ __forceinline__ void iq1v3_fetch(int k, uint32_t w0, uint32_t e, const char* s_grid, uint32_t (&o)[4]) {
    uint32_t ad;                                              // = idx * 2
    switch (k) {
        case 0: ad = (w0 << 1) & 0xffe; break;
        case 1: ad = (w0 >> 15) & 0xffe; break;
        case 2: ad = (e << 1) & 0xffe; break;
        default: ad = ((w0 >> 10) & 0x3e) | ((w0 >> 21) & 0x7c0) | (e & 0x800); break;
    }
    const uint32_t c = *(const uint16_t*)(s_grid + ad);
    const uint2 lo = *(const uint2*)(s_grid + 4096 + ((c << 3) & 0x7f8));
    const uint2 hi = *(const uint2*)(s_grid + 4096 + ((c >> 5) & 0x7f8));
    o[0] = lo.x; o[1] = lo.y; o[2] = hi.x; o[3] = hi.y;
}
struct IQ1S3 : IQ1S2 {
    static constexpr int GRID_BYTES = 6144;
    static void grid(uint8_t* g) { iq1_compact(g); }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        iq1v3_fetch(k, w[0], e, s_grid, o);
    }
};
struct IQ1M3 : IQ1M2 {
    static constexpr int GRID_BYTES = 6144;
    static void grid(uint8_t* g) { iq1_compact(g); }
    __device__ __forceinline__ static void fetch(int k, const uint32_t (&w)[NW], uint32_t e, const char* s_grid, uint32_t (&o)[GW]) {
        iq1v3_fetch(k, w[0], e, s_grid, o);
    }
};

} // namespace pg
