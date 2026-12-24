/* SPDX-License-Identifier: MPL-2.0 */ // muse_kvtest.hpp - offline checks for the Muse engines with a two-tier KV pool: references, bit-equality and speed with parts of the KV in RAM, swap against re-reading.
// usage: TEST MODEL REFROOT(p1 p2 p3)    env: POOL (tokens), LONG (prompt tokens), SAVE / GOLD (file with logits of the long prompt), QUICK=1 (references only)
#pragma once
#include <algorithm>
#include "engine_api.h"
#include "kvpager.hpp"
#include <cmath>
#include <string>
static std::vector<char> rdall(const std::string& p) { std::vector<char> v; if (FILE* f = fopen(p.c_str(), "rb")) { fseek(f, 0, SEEK_END); v.resize(ftell(f)); rewind(f); if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); fclose(f); } return v; }
static int kvtest(int argc, char** argv, kvp::Pager& pg) {
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL REFROOT\n", argv[0]); return 1; }
    typedef std::chrono::steady_clock clk; auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }; auto env = [](const char* k, int d) { const char* v = getenv(k); return v ? atoi(v) : d; };
    const int pool = env("POOL", 65536); auto t0 = clk::now(); if (!pe::init(argv[1], pool, pool)) return 1; setvbuf(stdout, nullptr, _IOLBF, 0); printf("ready after %.1f s\n", ms(t0) / 1e3);
    const int V = pe::n_vocab(), PB = pe::prefill_batch(); std::vector<int> tk; std::vector<float> lg((size_t)4 * V), rl;
    auto ref = [&](const char* p) { auto a = rdall(std::string(argv[2]) + "/" + p + "/tokens.bin"), b = rdall(std::string(argv[2]) + "/" + p + "/logits.bin"); tk.assign((int*)a.data() + 1, (int*)a.data() + a.size() / 4); rl.assign((float*)b.data(), (float*)b.data() + b.size() / 4); };
    auto cmp = [&](const float* x) { double d = 0, a = 0, b = 0; int i1 = 0, i2 = 0; for (int i = 0; i < V; i++) { d += (double)x[i] * rl[i]; a += (double)x[i] * x[i]; b += (double)rl[i] * rl[i]; if (x[i] > x[i1]) i1 = i; if (rl[i] > rl[i2]) i2 = i; } printf(" [cos %.6f argmax %s]", d / sqrt(a * b), i1 == i2 ? "same" : "DIFFERENT"); };
    auto fill = [&](int s, const std::vector<int>& t, int from, int to, float* out) { for (int b = from; b < to; b += PB) { const int n = std::min(PB, to - b); if (!pe::kv_ensure(s, b + n)) { printf("pool full\n"); exit(1); } if (b + n < to || !out) pe::prefill_nolog(s, t.data() + b, n, b); else pe::prefill(s, t.data() + b, n, b, out); } };
    if (pe::kv_use) pe::kv_use(0, 2);
    for (const char* p : {"p1", "p2", "p3"}) { ref(p); const int n = tk.size(); auto a = clk::now(); fill(0, tk, 0, n, lg.data()); const double t = ms(a); printf("%s: %d tokens, prefill %.1f tok/s", p, n, n / t * 1e3); cmp(lg.data()); fill(0, tk, 0, n - 1, nullptr); pe::kv_ensure(0, n); int q = tk[n - 1], ps = n - 1; pe::decode(1, &q, &ps, lg.data()); printf("  prefill + decode"); cmp(lg.data()); printf("\n"); }
    ref("p1"); for (int nc : {1, pe::max_slots()}) { for (int c = 0; c < nc; c++) pe::kv_ensure(c, 512); for (size_t i = 0; i < tk.size(); i++) { std::vector<int> a(nc, tk[i]), b(nc, (int)i); pe::decode(nc, a.data(), b.data(), lg.data()); } printf("p1 token by token, %d slots:", nc); for (int c = 0; c < nc; c++) cmp(lg.data() + (size_t)c * V);
        for (int pos : {100, 500}) { std::vector<int> a(nc, tk[0]), b(nc, pos); pe::decode(nc, a.data(), b.data(), lg.data()); std::vector<double> d; double sum = 0; for (int r = 0; r < 40; r++) { auto t = clk::now(); pe::decode(nc, a.data(), b.data(), lg.data()); d.push_back(ms(t)); sum += d.back(); } const double first = d[0]; std::sort(d.begin() + 20, d.end()); const double med = d[30]; printf("  pos %d: first %.2f, mean %.2f, median after 20 steps %.2f ms/step = %.1f tok/s", pos, first, sum / 40, med, nc * 1e3 / med); } printf("\n"); }
    for (int c = 0; c < 4; c++) pe::kv_trim(c, 0);
    if (env("QUICK", 0)) return 0;
    // ---- one long prompt, then the same work with 0 / 25 / 50 / 100 % of its pages in RAM
    ref("p3"); const int N = env("LONG", 32768) / PB * PB, X = std::min(1024, PB); std::vector<int> L(N + 2 * X); for (size_t i = 0; i < L.size(); i++) L[i] = tk[i % tk.size()]; std::vector<float> g(V), a0, b0, d0;
    pe::kv_use(0, 2); auto t1 = clk::now(); fill(0, L, 0, N, g.data()); const double tf = ms(t1); printf("prompt of %d tokens: %.1f s = %.1f tok/s; pages: %d card, %d RAM\n", N, tf / 1e3, N / tf * 1e3, (int)pg.n_v[0], (int)pg.n_r[0]);
    if (const char* f = getenv("SAVE")) { FILE* o = fopen(f, "wb"); fwrite(g.data(), 4, V, o); fclose(o); }
    if (const char* f = getenv("GOLD")) { auto b = rdall(f); printf("long prompt against %s: %s\n", f, b.size() == g.size() * 4 && !memcmp(b.data(), g.data(), b.size()) ? "bit-identical" : "DIFFERENT"); }
    pe::kv_ensure(0, N + 2 * X); pe::checkpoint(0, true); const int np = pg.sp[0].size();
    { std::vector<float> a(V), b(V); int q = L[N], p = N; pe::decode(1, &q, &p, a.data()); pe::prefill_nolog(0, L.data() + N, X, N); pe::checkpoint(0, false); pe::decode(1, &q, &p, b.data()); printf("restore point after %d overwritten tokens: %s\n", X, !memcmp(a.data(), b.data(), a.size() * 4) ? "same bits" : "DIFFERENT"); }
    for (int pct : {0, 25, 50, 100}) { const int nr = (np * pct + 50) / 100; int moved = 0; const auto m0 = clk::now(); for (int i = 0; i < np; i++) if (!pg.sp[0][i].ram && i < nr) { const int r = pg.get_ram(false); if (r < 0) { printf("no RAM page\n"); break; } pg.move(0, i, kvp::Page{true, r}); moved++; }
        const double tm = ms(m0); pe::checkpoint(0, false); std::vector<float> a(V), b(V), d(V);
        int q = L[N], p = N; pe::decode(1, &q, &p, a.data()); auto t = clk::now(); for (int r = 0; r < 10; r++) pe::decode(1, &q, &p, a.data()); const double td = ms(t) / 10;
        pe::checkpoint(0, false); t = clk::now(); pe::prefill(0, L.data() + N, X, N, b.data()); const double tb = ms(t); q = L[N + X]; p = N + X; pe::decode(1, &q, &p, d.data());
        if (!pct) { a0 = a; b0 = b; d0 = d; } auto eq = [](const std::vector<float>& x, const std::vector<float>& y) { return !memcmp(x.data(), y.data(), x.size() * 4) ? "same" : "DIFFERENT"; };
        printf("%3d%% in RAM (%d of %d pages, moved %d in %.1f ms): decode %.2f ms, batch of %d %.1f ms = %.1f tok/s; bits: decode %s, batch %s, decode after it %s\n", pct, (int)pg.n_r[0], np, moved, tm, td, X, tb, X / tb * 1e3, eq(a, a0), eq(b, b0), eq(d, d0)); }
    t1 = clk::now(); pe::kv_balance(); const double ts = ms(t1); printf("swap all back: %d card, %d RAM pages, %.1f ms (reading the prompt again: %.0f ms)\n", (int)pg.n_v[0], (int)pg.n_r[0], ts, tf);
    { pe::checkpoint(0, false); std::vector<float> a(V); int q = L[N], p = N; pe::decode(1, &q, &p, a.data()); printf("decode after the round trip: %s\n", !memcmp(a.data(), a0.data(), a.size() * 4) ? "same bits" : "DIFFERENT"); }
    // ---- random traffic over all slots: every page carries a pattern that must survive all moves
    { for (int c = 0; c < 4; c++) { pe::kv_trim(c, 0); pe::kv_use(c, 0); } srand(7); long bad = 0, chk = 0; const int cap = pg.pool_tokens() / pg.ptok, k = pg.arr.size() / 2; std::vector<std::vector<unsigned>> pat(4); int fails = 0; const auto i0 = pg.in_pages.load(), o0 = pg.out_pages.load(); auto t = clk::now();
        for (int it = 0; it < 400; it++) { const int c = rand() % 4, op = rand() % 4; if (op == 0) pe::kv_use(c, rand() % 3); else if (op == 1) { const int keep = rand() % (pat[c].size() + 1); pe::kv_trim(c, keep * pg.ptok); pat[c].resize(keep); }
            else if (op == 2) { const int n = std::min<int>(std::min(cap, (pg.nctx) / pg.ptok), pat[c].size() + 1 + rand() % 3); if (!pe::kv_ensure(c, n * pg.ptok)) fails++; while (pat[c].size() < pg.sp[c].size()) { const unsigned v = rand(); KVP_CK(cudaSetDevice(pg.arr[k].dev)); KVP_CK(cudaMemcpy((void*)(pg.arr[k].va[c] + pat[c].size() * pg.gran + 4096), &v, 4, cudaMemcpyDefault)); pat[c].push_back(v); } }
            else pe::kv_balance();
            for (int s = 0; s < 4; s++) for (size_t i = 0; i < pat[s].size(); i++) { unsigned v = 0; KVP_CK(cudaMemcpy(&v, (void*)(pg.arr[k].va[s] + i * pg.gran + 4096), 4, cudaMemcpyDefault)); chk++; bad += v != pat[s][i]; } }
        KVP_CK(cudaSetDevice(0)); printf("random traffic: %ld page checks, %ld wrong; %d times full, %lld pages in, %lld out, %.1f s\n", chk, bad, fails, (long long)(pg.in_pages - i0), (long long)(pg.out_pages - o0), ms(t) / 1e3); }
    return 0; }
