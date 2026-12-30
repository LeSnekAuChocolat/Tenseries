/* SPDX-License-Identifier: MPL-2.0 */ // qmat.cuh — quantized weight matrices in the engine: load-time repack + GEMV dispatch (mode A, sm_60).
#pragma once
enum { QMAT_EXACT_COLS = 6 };   // up to this many columns qmat_gemv gives the same bits as column by column; more take another kernel that rounds differently (qmat.cu): never use more in a decode step

#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

namespace eng {

// one fp32 input vector (or NC of them) prepared for the GEMV kernels
struct ActIn {
    __half* xh0;   float* xs0;               // fp16, |x| < 1           (grid / table types)
    __half* xh14;  float* xs14; float* asum; // fp16, |x| < 2^14 + per-16 sums (subnormal types)
    int K, nc;
    // mode B (sm_61): optional int16 activations, one float scale per 32 values. bfmt 1: hi/lo byte split
    // (DP4A GEMV); bfmt 2: plain int16 (DP2A GEMM); bfmt 3: int8 (DP4A GEMM, q8_1-like). Layout per 32 values: 64 bytes (4 x uint4) + scale.
    uint4* bq = nullptr; float* bs = nullptr; int bfmt = 0;
};

struct QMat {
    uint32_t type = 0;      // ggml type id
    int K = 0, N = 0;
    uint8_t* w = nullptr;   // repacked, device
    size_t bytes = 0;
    int ksplit = 1;         // K splits: output is ksplit partial vectors y[s*N + n], summed by the consumer
    float share = 1.f;      // fraction of the GPU's resident blocks to launch (for kernels that run concurrently)
};

bool qmat_supported(uint32_t ggml_type);
// repack host GGUF rows (N rows x K) and upload; nthreads host threads
bool& qmat_to_host();       // true: qmat_upload of this thread puts the weights into pinned RAM mapped for the card
size_t qmat_bytes(uint32_t ggml_type, int K, int N);   // size after the repack
QMat qmat_upload(uint32_t ggml_type, const uint8_t* src, int K, int N, int nthreads);
// y[c*N + n] = sum_k W[n,k] * x[c*K + k] for c < in.nc
// y2: optional mirror of the output (e.g. the other GPU's inbox, written over P2P as rows are produced)
// pf: matrix to prefetch into L2 (its first pf_bytes) by warps that finish early
void qmat_gemv(const QMat& m, const ActIn& in, float* y, cudaStream_t st, float* y2 = nullptr, const QMat* pf = nullptr, int pf_bytes = 0);
// dequantize to fp16 W16[N][K] (row-major) for prefill GEMMs
void qmat_dequant(const QMat& m, __half* W16, cudaStream_t st);
// the same values as W16[K][N] (N a multiple of 64)
void qmat_dequant_t(const QMat& m, __half* W16, cudaStream_t st);
void qmat_init_tables();    // grid / scale tables for every type, on the current device (once per device)
bool qmat_needs_exp14(uint32_t ggml_type);

ActIn actin_alloc(int K, int ncmax);
void actin_prep(ActIn& a, const float* x, int nc, bool need0, bool need14, cudaStream_t st);

} // namespace eng
