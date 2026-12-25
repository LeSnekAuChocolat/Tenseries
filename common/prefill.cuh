/* SPDX-License-Identifier: MPL-2.0 */ // prefill.cuh — prompt processing: dequant + split-K HGEMM, multi-token attention.
#pragma once
#include <cuda_fp16.h>
#include <cstddef>

namespace eng {
struct QMat; struct ActIn;
struct PrefillScratch { __half* W16 = nullptr; size_t w16_elems = 0; __half* P = nullptr; size_t p_elems = 0; };
PrefillScratch prefill_scratch_alloc(size_t w16_elems, size_t partial_elems);
// y[t][n] (fp32, T x N) = W x_t for the T activation columns of `in` (uses in.xh0 / in.xs0)
// have_w16: sc.W16 already holds this matrix dequantized (a previous call on another token range of the same matrix)
void gemm_prefill(const QMat& m, const ActIn& in, int T, float* y, PrefillScratch& sc, cudaStream_t st, bool have_w16 = false);
// q: [T][nhq*128], kv: [T][2*nhk*128] (k then v): norm + RoPE in place, k/v of positions p0..p0+T-1 into the cache
void qk_prefill(float* q, float* kv, int nhq, int nhk, int T, const float* wq, const float* wk, float eps, int p0, float base,
                bool rope, __half* kc, __half* vc, int nslots, cudaStream_t st);
void attn_prefill(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                  float scale, float* out, cudaStream_t st);
// tiled version: block = (KV head, 4 tokens x 16 query heads), K/V streamed through shared memory, online softmax
void attn_prefill2(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                   float scale, float* out, cudaStream_t st);
// same result via cuBLAS fp16 GEMMs (S = QK^T, softmax, split-K P.V) using the GEMM scratch; nhk > 1 only with a window
void attn_prefill_gemm(const float* q, const __half* kc, const __half* vc, int nhq, int T, int p0, int window, int nslots,
                       float scale, float* out, PrefillScratch& sc, cudaStream_t st, int nhk = 1);
extern bool pf_fused_default;   // may the two functions around this line use the fused kernel (attn_fused.cuh)? env PF_ATTN_FUSED=0/1 overrides it
// default for the global layers (sm_60): key tiles, split score GEMMs, online softmax per 128-key chunk
void attn_prefill_tiled(const float* q, const __half* kc, const __half* vc, int nhq, int T, int p0, int window, int nslots,
                        float scale, float* out, PrefillScratch& sc, cudaStream_t st, int nhk = 1,
                        const unsigned char* ram = nullptr, int ptok = 0);   // ram[page of ptok tokens] != 0: these keys / values lie in RAM
// fp16 split-K partials left for the consumer: y[t][n] = xs[t] * sum_c P[c][t][n], c < nb
struct PrefillPartials { __half* P = nullptr; int nb = 0; const float* xs = nullptr; };
bool gemm_prefill_pair(const QMat& m1, const QMat& m2, const ActIn& in, int T, float* y1, float* y2, PrefillScratch& sc, cudaStream_t st,
                       PrefillPartials& p1, PrefillPartials& p2);
// fp32-accumulating GEMM attention for sm_61 (any nhk with 16 query heads each); scratch: a work buffer of scratch_bytes
void attn_prefill_gemm32(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                         float scale, float* out, void* scratch, size_t scratch_bytes, cudaStream_t st);
void prefill_timer_report();
void prefill_timer_report_clear();   // env PPROF
} // namespace eng
