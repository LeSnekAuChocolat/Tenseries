/* SPDX-License-Identifier: MPL-2.0 */ // dsel.hpp - dense GEMM selection (generated from measurements on the P6000: >= 3 % in both sweeps, neighbouring T agree;
// after the engine run34: 8 bit only, tile 32 only for T <= 32 (one item either way), U16 rows unchanged).
// Keyed on ggml type, K, N, activation width and tokens T (inclusive range). Not listed -> the old path (tile 64). Kind 1 = tile 32, 2 = k_gemm2 U16. All kinds are bit-identical to tile 64.
// PE_DSEL (tests only): 0 = off, 1 = tile 32 entries only, 2 = all (default).
#pragma once
struct DSel { int type, K, N, a16, lo, hi, kind; };
static const DSel g_dsel_tab[] = {
    {23,  2048,  8192, 0,    8,   32, 1},   // IQ4_XS
    {23,  2048,  8192, 0,   40,   64, 2},   // IQ4_XS
    {23,  2048,  8192, 0,  512, 1600, 2},   // IQ4_XS
    {23,  2048, 12288, 0,    8,   32, 1},   // IQ4_XS
    {23,  2048, 12288, 0,  384, 1600, 2},   // IQ4_XS
    {23,  4096,  2048, 0,   32,   32, 1},   // IQ4_XS
    {12,   512,  2048, 0,    8,   32, 1},   // Q4_K
    {12,  2048,  1024, 0,    8,   32, 1},   // Q4_K
    {12,  2048,  8192, 0,    8,   32, 1},   // Q4_K
    {12,  2048, 12288, 0,    8,   32, 1},   // Q4_K
    {12,  4096,  2048, 0,    8,   32, 1},   // Q4_K
    {12,  8192,   260, 0,    8,   32, 1},   // Q4_K
    {13,  2048,  8192, 0,    8,   32, 1},   // Q5_K
    {13,  2048, 12288, 0,    8,   32, 1},   // Q5_K
    {13,  4096,  2048, 0,    8,   32, 1},   // Q5_K
    {14,  4096,  2048, 0,    8,   32, 1},   // Q6_K
    { 8,   512,  2048, 0,    8,   32, 1},   // Q8_0
    { 8,  2048,  1024, 0,   16,   32, 1},   // Q8_0
};
static int g_dsel = [] { const char* v = getenv("PE_DSEL"); return v && *v ? atoi(v) : 2; }();
static int dsel(int type, int K, int N, bool a16, int T) { if (g_dsel <= 0) return 0; for (const DSel& e : g_dsel_tab) if (e.type == type && e.K == K && e.N == N && e.a16 == (int)a16 && T >= e.lo && T <= e.hi) return e.kind <= g_dsel ? e.kind : 0; return 0; }
