/* SPDX-License-Identifier: MPL-2.0 */ // ops.cuh — non-GEMV kernels (phase 1).
#pragma once
#include <cuda_fp16.h>
#include <stdexcept>

namespace eng {
// option PE_ATTN_FP16=1: fp16 attention math (decode split kernel, prefill scores), llama.cpp-like precision
bool attn_fp16();
void norm_rows(float* x, int n, float eps, int rows, cudaStream_t st);
void embed_norm(const void* emb_bf16, const int* tp, int n, float eps, float* x, cudaStream_t st, int nc = 1);   // tp = {token, pos} per slot, on device
void rmsnorm(const float* x, const float* w, const float* resid, int n, float eps, float* out, cudaStream_t st);
void qk_norm_rope(float* q, float* k, const float* v, int qs, int ks, int vs, const float* wq, const float* wk, int nhq, int nhk, float eps,
                  const int* tp, float base, bool rope, __half* kc, __half* vc, int nslots, cudaStream_t st);
void attention(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, const int* tp, int window, int nslots,
               float scale, float* out, cudaStream_t st);
void gate_sigmoid(float* a, const float* g, int n, cudaStream_t st);
void swiglu(const float* g, const float* u, float* o, int n, cudaStream_t st);
void logits_final(float* y, int n, float scale, float cap, cudaStream_t st);

// fused activation producer (one block): y = f(a, b) then fp16 GEMV inputs (both exponents, per-16 sums)
//   ACT_NORM:     y = rmsnorm(a, eps1) * w1
//   ACT_POSTNORM: x = rmsnorm(a, eps2) * w2 + b  -> xout;  y = rmsnorm(x, eps1) * w1
//   ACT_GATE:     y = a * sigmoid(b)
//   ACT_SWIGLU:   y = silu(a) * b
enum { ACT_NORM = 0, ACT_POSTNORM = 1, ACT_GATE = 2, ACT_SWIGLU = 3 };
struct ActIn; struct QMat;
// pfm: optional next matrix; extra blocks prefetch its first pf_bytes into L2 while the activation is computed
void act_fused(int mode, int n, const float* a, int asplit, const float* b, int bsplit, const float* w1, float eps1,
               const float* w2, float eps2, float* xout, float* yout, ActIn& in, cudaStream_t st,
               const QMat* pfm = nullptr, int pf_bytes = 0, int nc = 1);
// ACT_SWIGLU on fp16 split-K partials (prefill): a = axs[col] * sum_s ah[s][col][i] (gate), b likewise (up)
void act_swiglu_partials(int n, const __half* ah, int ahn, const float* axs, const __half* bh, int bhn, const float* bxs, ActIn& in,
                         cudaStream_t st, int nc);
// one kernel: Q/K RMS norm + RoPE, KV-cache write, single-query attention, and (last block) the gate activation that
// produces the o_proj input. Returns false if the shape is not supported (caller falls back to separate kernels).
bool attention_fused(const float* q, const float* k, const float* v, const float* wq, const float* wk, int nhq, int nhk,
                     float eps, const int* tp, float base, bool rope, __half* kc, __half* vc, int nslots, int window, float scale,
                     float* out, const float* g, ActIn& in, unsigned* counter, cudaStream_t st,
                     int nc = 1, int kvstride = 0, __half** kcs = nullptr, __half** vcs = nullptr);   // nc slots in one launch
// long-context decode attention: q/k norm + RoPE + KV write (all slots), split attention over position ranges, combine
// per slot + gate activation. kcs/vcs: device arrays of per-slot cache pointers; pm/pl: [slot][head][nsplit],
// pacc: [slot][head][nsplit][128] scratch.
void attention_split(float* q, const float* kv, const float* wq, const float* wk, int nhq, int nhk, float eps, const int* tp, float base,
                     bool rope, __half** kcs, __half** vcs, int nslots, int window, float scale, float* out, const float* g, ActIn& in,
                     int nc, int nsplit, float* pm, float* pl, float* pacc, unsigned* counters, cudaStream_t st, __half** kcr = nullptr, __half** vcr = nullptr);   // counters: zeroed, one per slot; kcr / vcr: where the caches are read (kvstage.hpp), written to both
// exact top-K (unsorted) of each of `rows` logits rows of length n; indices offset by idx_offset
void topk(const float* logits, int n, int rows, int K, int idx_offset, float* vals, int* idx, cudaStream_t st);
} // namespace eng
