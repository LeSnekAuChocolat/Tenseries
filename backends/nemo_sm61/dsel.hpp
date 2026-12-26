/* SPDX-License-Identifier: MPL-2.0 */ // dsel.hpp - dense GEMM selection (generated from measurements on the P6000: >= 3 % in both sweeps, neighbouring T agree;
// after the engine run35: tile 32 only for T <= 32 (one item either way)).
// Keyed on ggml type, K, N, activation width and tokens T (inclusive range). Not listed -> the old path (tile 64). Kind 1 = tile 32, 2 = k_gemm2 U16. All kinds are bit-identical to tile 64.
// PE_DSEL (tests only): 0 = off, 1 = tile 32 entries only, 2 = all (default).
#pragma once
struct DSel { int type, K, N, a16, lo, hi, kind; };
static const DSel g_dsel_tab[] = {
    {13,  3072,  4096, 1,    8,   32, 1},   // Q5_K
    {13,  3072,  9216, 1,    8,   32, 1},   // Q5_K
    {13,  3072, 12288, 1,    8,   32, 1},   // Q5_K
    {13,  3072, 13824, 1,    8,   16, 1},   // Q5_K
    {13,  3072, 16896, 1,    8,   32, 1},   // Q5_K
    {13,  4096,  3072, 1,    8,   32, 1},   // Q5_K
    {13, 12288,  3072, 1,    8,   32, 1},   // Q5_K
    {14,   768,  3072, 1,    8,   32, 1},   // Q6_K
    {14,  1536,  3072, 1,    8,   32, 1},   // Q6_K
    {14,  3072,   768, 1,    8,   32, 1},   // Q6_K
    {14,  3072,  1536, 1,    8,   32, 1},   // Q6_K
    {14,  3072,  3072, 1,    8,   32, 1},   // Q6_K
    {14,  3072,  4096, 1,    8,   24, 1},   // Q6_K
    {14,  3072,  6144, 1,    8,   32, 1},   // Q6_K
    {14,  3072, 16896, 1,    8,   32, 1},   // Q6_K
    {14,  4096,  3072, 1,    8,   32, 1},   // Q6_K
    { 8,  1536,  3072, 1,    8,   16, 1},   // Q8_0
    { 8,  1536,  3072, 1,   32,   32, 1},   // Q8_0
    { 8,  3072,  1536, 1,    8,   32, 1},   // Q8_0
};
static int g_dsel = [] { const char* v = getenv("PE_DSEL"); return v && *v ? atoi(v) : 2; }();
static int dsel(int type, int K, int N, bool a16, int T) { if (g_dsel <= 0) return 0; for (const DSel& e : g_dsel_tab) if (e.type == type && e.K == K && e.N == N && e.a16 == (int)a16 && T >= e.lo && T <= e.hi) return e.kind <= g_dsel ? e.kind : 0; return 0; }
