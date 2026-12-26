/* SPDX-License-Identifier: MPL-2.0 */ // cpuexp.hpp - experts that are not on the card, computed on the CPU while the card works on the mixer, the shared expert and its own experts.
// 16-bit accuracy with ggml's 8-bit dot products: x = q1 + q2, q2 = the rounding rest of q1 quantized again. PE_ACT8=1: q1 only (as llama.cpp).
#pragma once
#include "ggml.h"
#include "ggml-cpu.h"
#include <immintrin.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
enum { XF = 4096, LAT = 768, NX = 512, NU = 10, MAXSEQ = 4 };
// mailbox of one layer and sequence (pinned memory): the card writes ids, weights and the expert input, then `req`; the CPU answers with its weighted share, then `ack`
struct Mail { int ids[NU]; float w[NU]; float lat[LAT]; float sum[LAT]; alignas(64) volatile uint32_t req; alignas(64) volatile uint32_t ack; volatile uint32_t late; };
struct CpuExperts {
    struct Layer { const uint8_t* const* raw; size_t ru; int tu, td; const uint8_t* on; Mail* m; };   // raw[e] = GGUF bytes of expert e in RAM: up matrix, then (at ru) down matrix; on[e] = expert e is on the card (both change only between tokens); m: MAXSEQ mailboxes
    struct Pair { const uint8_t* raw; size_t ru; int tu, td; const float* x; float w; float* out; };   // out[LAT] += w * expert(x)
    std::vector<Layer> L; std::function<void()> pin = [] {}; bool act8 = false, count = false; std::atomic<uint64_t> zero[4]{}; uint64_t n_exp = 0, n_batch = 0; double busy = 0, waited = 0, batch_s = 0;   // zero: values, zeros, groups of 8, all-zero groups
    ~CpuExperts() { { std::lock_guard<std::mutex> g(mu); stop = true; } cv.notify_all(); for (auto& t : th) t.join(); }
    void start(int nt) { ggml_cpu_init(); up.resize(PB * XF); dn.resize(PB * LAT); ql.resize(PB); qh.resize(PB); for (int i = 0; i < nt; i++) th.emplace_back([this, i] { pin(); i ? helper() : leader(); }); }
    void begin(uint32_t s, int nseq = 1) { go(s, nseq, false); }   // decode: call before the token is launched; answers the mailboxes of all layers in order
    void submit(std::vector<Pair>&& p) { pairs = std::move(p); go(0, 0, true); }   // batch: these pairs now
    void end() { while (active.load(std::memory_order_acquire)) _mm_pause(); }
    void cancel() { quit = true; end(); quit = false; }   // give up waiting for mailboxes that will not be filled
private:
    enum { QK = 256, PB = 40, P = 16 }; struct Q { float d; int8_t q[QK]; int16_t b[QK / 16]; };   // ggml's block_q8_K
    struct QL { Q q[2][LAT / QK]; }; struct QH { Q q[2][XF / QK]; }; std::vector<QL> ql; std::vector<QH> qh;
    std::vector<std::thread> th; std::mutex mu; std::condition_variable cv; std::atomic<bool> active{false}, stop{false}, quit{false}; uint32_t seq = 0; int ns = 0; bool batch = false; std::vector<Pair> pairs; std::vector<float> up, dn;
    std::atomic<uint64_t> next{0}; std::atomic<int> total{0}, done{0}; std::function<void(int)> job; uint32_t epoch = 0;
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void go(uint32_t s, int n, bool b) { { std::lock_guard<std::mutex> g(mu); seq = s; ns = n; batch = b; active = true; } cv.notify_all(); }
    bool step() { uint64_t s = next.load(std::memory_order_acquire); const int i = (int)(uint32_t)s; if (i >= total.load(std::memory_order_acquire)) return false;
        if (!next.compare_exchange_strong(s, s + 1, std::memory_order_acq_rel)) return true; job(i); done.fetch_add(1, std::memory_order_acq_rel); return true; }   // the leader changes the job only after all its parts are done, so a claimed part always belongs to it
    void run(int n, std::function<void(int)> f) { total.store(0); next.store((uint64_t)++epoch << 32); job = std::move(f); done.store(0); total.store(n, std::memory_order_release); while (done.load(std::memory_order_acquire) < n) if (!step()) _mm_pause(); }
    void helper() { for (;;) { { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return stop || active; }); if (stop) return; } while (active.load(std::memory_order_acquire)) if (!step()) _mm_pause(); } }
    void quant(const float* x, int n, Q* a, Q* b) { const auto f = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float; f(x, a, n); if (act8) return; float r[XF]; for (int i = 0; i < n; i++) r[i] = x[i] - a[i / QK].d * a[i / QK].q[i % QK]; f(r, b, n); }
    void rows(int type, const uint8_t* w, int K, int r0, int r1, const Q* a, const Q* b, float* y) { const auto* t = ggml_get_type_traits_cpu((ggml_type)type); const size_t rb = ggml_row_size((ggml_type)type, K); for (int r = r0; r < r1; r++) { float v, u = 0.f; t->vec_dot(K, &v, 0, w + rb * r, 0, a, 0, 1); if (!act8) t->vec_dot(K, &u, 0, w + rb * r, 0, b, 0, 1); y[r] = v + u; } }
    void compute(const Pair* q, int n) { n_exp += n;   // n <= PB; added to `out` in the given order
        int of[PB]; for (int k = 0; k < n; k++) of[k] = k && q[k].x == q[k - 1].x ? of[k - 1] : k;   // pairs of one token share the input
        run(n, [&](int k) { if (of[k] == k) quant(q[k].x, LAT, ql[k].q[0], ql[k].q[1]); });
        run(n * P, [&](int i) { const int k = i / P, r0 = i % P * (XF / P); float* y = &up[(size_t)k * XF]; rows(q[k].tu, q[k].raw, LAT, r0, r0 + XF / P, ql[of[k]].q[0], ql[of[k]].q[1], y); uint64_t z = 0, g = 0;
            for (int r = r0; r < r0 + XF / P; r += 8) { int c = 0; for (int j = r; j < r + 8; j++) { const float v = y[j] > 0.f ? 16.f * tanhf(y[j] * 0.0625f) : 0.f; y[j] = v * v; c += y[j] == 0.f; } z += c; g += c == 8; }
            if (count) { zero[0] += XF / P; zero[1] += z; zero[2] += XF / P / 8; zero[3] += g; } });
        run(n, [&](int k) { quant(&up[(size_t)k * XF], XF, qh[k].q[0], qh[k].q[1]); });
        run(n * P, [&](int i) { const int k = i / P, r0 = i % P * (LAT / P); rows(q[k].td, q[k].raw + q[k].ru, XF, r0, r0 + LAT / P, qh[k].q[0], qh[k].q[1], &dn[(size_t)k * LAT]); });
        for (int k = 0; k < n; k++) for (int d = 0; d < LAT; d++) q[k].out[d] += q[k].w * dn[(size_t)k * LAT + d]; }
    void leader() { for (;;) { { std::unique_lock<std::mutex> g(mu); cv.wait(g, [&] { return stop || active; }); if (stop) return; }
        if (batch) { const double a = now(); for (size_t i = 0; i < pairs.size(); i += PB) compute(&pairs[i], (int)std::min<size_t>(PB, pairs.size() - i)); batch_s += now() - a; n_batch += pairs.size(); active.store(false, std::memory_order_release); continue; }
        for (auto& l : L) { const double a = now(); bool ok = true; for (int s = 0; s < ns && ok; s++) while (l.m[s].req != seq) { if (stop || quit) { ok = false; break; } _mm_pause(); } if (!ok) break; std::atomic_thread_fence(std::memory_order_acquire); const double b = now(); Pair p[MAXSEQ * NU]; int n = 0; float sum[MAXSEQ][LAT] = {};
            for (int s = 0; s < ns; s++) for (int k = 0; k < NU; k++) if (const int e = l.m[s].ids[k]; !l.on[e]) p[n++] = {l.raw[e], l.ru, l.tu, l.td, l.m[s].lat, l.m[s].w[k], sum[s]}; if (n) compute(p, n);
            for (int s = 0; s < ns; s++) memcpy(l.m[s].sum, sum[s], sizeof sum[s]); std::atomic_thread_fence(std::memory_order_seq_cst); for (int s = 0; s < ns; s++) l.m[s].ack = seq; waited += b - a; busy += now() - b; }
        if (stop) return; active.store(false, std::memory_order_release); } }
};
