/* SPDX-License-Identifier: MPL-2.0 */ // prefill.cu — prompt processing (many tokens at once): fp16 dequant + split-K HGEMM, and multi-token attention.
//
// GEMM precision: cuBLAS HGEMM accumulates in fp16 inside each chunk of KC = 256 products (inputs: weights dequantized
// to fp16 = ggml values rounded to fp16; activations fp16 scaled to |x| < 1 per token); the chunk partials are summed
// in fp32 and multiplied by the token's activation scale in fp32.
#include "prefill.cuh"
#include "qmat.cuh"
#include "ops.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <map>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <tuple>

namespace eng {

#define PCK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s @%s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)
#define BCK(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %s @%d: %d\n", #x, __LINE__, (int)s_); exit(1); } } while (0)

static std::map<int, cublasHandle_t> g_blas;
static cublasHandle_t blas() {
    int d = 0; cudaGetDevice(&d);
    auto it = g_blas.find(d);
    if (it != g_blas.end()) return it->second;
    cublasHandle_t h; BCK(cublasCreate(&h)); g_blas[d] = h; return h;
}

PrefillScratch prefill_scratch_alloc(size_t w16_elems, size_t partial_elems) {
    PrefillScratch s;
    PCK(cudaMalloc(&s.W16, w16_elems * 2)); s.w16_elems = w16_elems;
    PCK(cudaMalloc(&s.P, partial_elems * 2)); s.p_elems = partial_elems;
    return s;
}

// y[t][n] = xs[t] * sum_c P[c][t][n]
__global__ void k_split_reduce(const __half* __restrict__ P, int nb, int T, int N, const float* __restrict__ xs, float* __restrict__ y) {
    const size_t TN = (size_t)T * N;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < TN / 2; i += (size_t)gridDim.x * blockDim.x) {
        float2 a = make_float2(0.f, 0.f);
        for (int c = 0; c < nb; c++) { const float2 v = __half22float2(((const __half2*)(P + c * TN))[i]); a.x += v.x; a.y += v.y; }
        const int t = (int)((2 * i) / N);
        const float s = xs[t];
        ((float2*)y)[i] = make_float2(a.x * s, a.y * s);
    }
}

// optional timing (env PPROF): events around dequant / gemm / reduce, summed per device
static std::map<std::string, double> g_pt[8];
static bool g_pprof = getenv("PPROF") != nullptr;
struct PTimer { cudaEvent_t a; cudaStream_t st; std::string k; int d;
    PTimer(const char* key, cudaStream_t s) : st(s), k(key) { if (!g_pprof) return; cudaGetDevice(&d); cudaEventCreate(&a); cudaEventRecord(a, st); }
    ~PTimer() { if (!g_pprof) return; cudaEvent_t b; cudaEventCreate(&b); cudaEventRecord(b, st); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); g_pt[d][k] += ms; } };
void prefill_timer_report() {
    if (!g_pprof) return;
    for (int d = 0; d < 8; d++) if (!g_pt[d].empty()) { printf("  prefill GPU%d:", d); for (auto& kv : g_pt[d]) printf("  %s %.1f ms", kv.first.c_str(), kv.second); printf("\n"); g_pt[d].clear(); }
}
void prefill_timer_report_clear() { for (auto& m : g_pt) m.clear(); }
void prefill_time(const char* key, cudaStream_t st, void (*fn)(void*), void* arg) { PTimer t(key, st); fn(arg); }

// split-K chunk (fp16 accumulation inside a chunk of KC products, fp32 across chunks); env PF_KC
// weights as W16[K][N] (default) or [N][K] (env PF_ROWMAJOR=1)
static bool pf_rowmajor() { static const bool v = getenv("PF_ROWMAJOR") && atoi(getenv("PF_ROWMAJOR")); return v; }
// largest batch on the many-column GEMV path (18 tokens 160 vs 200 ms, 24 tokens 206 vs 203 ms, 32 tokens 253 vs 210 ms)
static int pf_small_t() { static const int v = getenv("PREFILL_SMALL_T") ? atoi(getenv("PREFILL_SMALL_T")) : 20; return v; }
static int pf_kc() { static int kc = getenv("PF_KC") ? atoi(getenv("PF_KC")) : 512; return kc; }
// cuBLAS picks poor kernels for these batched shapes below T = 1024 (up to 2.3x slower): time every algorithm once per
// (device, N, K, power-of-two bucket of T) on the first call and keep the fastest (env PF_NOTUNE: cuBLAS default)
static std::map<std::tuple<int, int, int, int>, int> g_algo;
static int tbucket(int T) { int b = 16; while (b < T) b *= 2; return b; }

// fp16 split-K partials of y = W x over T tokens into P[c][T][N] (c < returned count): KC-wide chunks, plus one
// remainder chunk when KC does not divide K (9984 = 19 x 512 + 256). y[t][n] = xs[t] * sum_c P[c][t][n].
static int gemm_partials(const QMat& m, const ActIn& in, int T, __half* P, size_t p_cap, PrefillScratch& sc, cudaStream_t st, bool have_w16) {
    const int KC = pf_kc(); const bool rm = pf_rowmajor();
    if (m.K % 128) throw std::runtime_error("gemm_prefill: K % 128");
    const int nfull = m.K / KC, rem = m.K % KC, nb = nfull + (rem ? 1 : 0);
    if ((size_t)m.N * m.K > sc.w16_elems || (size_t)nb * T * m.N > p_cap || (T * m.N) % 2) throw std::runtime_error("gemm_prefill: scratch too small");
    if (!have_w16) { PTimer t("dequant", st); if (rm) qmat_dequant(m, sc.W16, st); else qmat_dequant_t(m, sc.W16, st); }
    cublasHandle_t h = blas();
    BCK(cublasSetStream(h, st));
    const __half one = __float2half(1.f), zero = __float2half(0.f);
    // column-major view: C(N x T) = W^T(N x K) * X(K x T); W row-major [N][K] = col-major K x N (op T); X [T][K] = col-major K x T
    auto run = [&](int al) {
        return cublasGemmStridedBatchedEx(h, rm ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m.N, T, KC, &one, sc.W16, CUDA_R_16F, rm ? m.K : m.N, rm ? (long long)KC : (long long)KC * m.N, in.xh0, CUDA_R_16F, in.K, KC,
                                          &zero, P, CUDA_R_16F, m.N, (long long)T * m.N, nfull, CUBLAS_COMPUTE_16F, (cublasGemmAlgo_t)al);
    };
    static const bool notune = getenv("PF_NOTUNE") != nullptr;
    int dev = 0; cudaGetDevice(&dev);
    const auto key = std::make_tuple(dev, m.N, m.K * 1024 + KC / 128, tbucket(T));
    auto it = g_algo.find(key);
    int algo = -1;
    if (!notune && it == g_algo.end()) {
        cudaEvent_t a, b; PCK(cudaEventCreate(&a)); PCK(cudaEventCreate(&b));
        float best = 1e30f;
        // a candidate that fails to launch leaves a (non-sticky) error behind: check and clear it after every candidate
        for (int al = -1; al <= 23; al++) {
            bool ok = run(al) == CUBLAS_STATUS_SUCCESS;
            ok = cudaStreamSynchronize(st) == cudaSuccess && ok;
            if (cudaGetLastError() != cudaSuccess || !ok) continue;
            PCK(cudaEventRecord(a, st));
            bool ok2 = true;
            for (int i = 0; i < 3; i++) ok2 = run(al) == CUBLAS_STATUS_SUCCESS && ok2;
            PCK(cudaEventRecord(b, st));
            ok2 = cudaEventSynchronize(b) == cudaSuccess && ok2;
            if (cudaGetLastError() != cudaSuccess || !ok2) continue;
            float ms; PCK(cudaEventElapsedTime(&ms, a, b));
            if (ms < best) { best = ms; algo = al; }
        }
        cudaEventDestroy(a); cudaEventDestroy(b);
        g_algo[key] = algo;
    } else if (it != g_algo.end()) algo = it->second;
    { PTimer t("hgemm", st);
      if (run(algo) != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); g_algo[key] = -1; BCK(run(-1)); }
      if (rem) BCK(cublasGemmEx(h, rm ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m.N, T, rem, &one, sc.W16 + (size_t)nfull * KC * (rm ? 1 : m.N), CUDA_R_16F, rm ? m.K : m.N,
                                in.xh0 + (size_t)nfull * KC, CUDA_R_16F, in.K, &zero, P + (size_t)nfull * T * m.N, CUDA_R_16F, m.N,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT)); }
    // debug (env PF_GEMMCHK): this product and other chunk lengths against fp32 accumulation, on the real activations
    static int chk = getenv("PF_GEMMCHK") ? atoi(getenv("PF_GEMMCHK")) : 0;
    if (chk > 0 && T >= 128 && dev == 1 && !rm) { chk--;
        const size_t n = (size_t)T * m.N; const float f1 = 1.f, f0 = 0.f; float* ref; PCK(cudaMalloc(&ref, n * 4)); std::vector<float> r(n), y(n); std::vector<__half> q(n * ((m.K + 127) / 128)); __half* pp; PCK(cudaMalloc(&pp, q.size() * 2));
        BCK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, m.N, T, m.K, &f1, sc.W16, CUDA_R_16F, m.N, in.xh0, CUDA_R_16F, in.K, &f0, ref, CUDA_R_32F, m.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        PCK(cudaStreamSynchronize(st)); PCK(cudaMemcpy(r.data(), ref, n * 4, cudaMemcpyDeviceToHost)); printf("GEMMCHK N %5d K %5d T %4d:", m.N, m.K, T);
        for (int kc : {128, 256, 512, 1024, 2048}) { const int c = (m.K + kc - 1) / kc; for (int i = 0; i < c; i++) BCK(cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, m.N, T, std::min(kc, m.K - i * kc), &one, sc.W16 + (size_t)i * kc * m.N, m.N, in.xh0 + i * kc, in.K, &zero, pp + i * n, m.N));
            PCK(cudaStreamSynchronize(st)); PCK(cudaMemcpy(q.data(), pp, n * c * 2, cudaMemcpyDeviceToHost)); double e = 0, t = 0; for (size_t i = 0; i < n; i++) { float a = 0; for (int j = 0; j < c; j++) a += __half2float(q[j * n + i]); e += (double)(a - r[i]) * (a - r[i]); t += (double)r[i] * r[i]; } printf("  KC%d %.2e", kc, sqrt(e / t)); }
        printf("\n"); fflush(stdout); PCK(cudaFree(ref)); PCK(cudaFree(pp)); }
    return nb;
}

// small batches: many-column GEMVs straight from the quantized weights; returns false if T is above that range
static bool gemm_small(const QMat& m, const ActIn& in, int T, float* y, cudaStream_t st) {
    if (T > pf_small_t()) return false;
    PTimer t("gemv path", st);
    const int G = T <= 4 ? 4 : 16;
    for (int c0 = 0; c0 < T; c0 += G) {
        ActIn v = in; const size_t o = (size_t)c0 * in.K;
        v.xh0 = in.xh0 + o; v.xh14 = in.xh14 + o; v.xs0 = in.xs0 + c0; v.xs14 = in.xs14 + c0; v.asum = in.asum + o / 8;
        v.nc = std::min(G, T - c0);
        qmat_gemv(m, v, y + (size_t)c0 * m.N, st);
    }
    return true;
}

void gemm_prefill(const QMat& m, const ActIn& in, int T, float* y, PrefillScratch& sc, cudaStream_t st, bool have_w16) {
    if (gemm_small(m, in, T, y, st)) return;
    const int nb = gemm_partials(m, in, T, sc.P, sc.p_elems, sc, st, have_w16);
    { PTimer t("reduce", st); k_split_reduce<<<56 * 8, 256, 0, st>>>(sc.P, nb, T, m.N, in.xs0, y); }
}

// two matrices on the same input, partials kept for the consumer (SwiGLU reads and sums them itself): returns false
// for small batches (then y1 / y2 hold the fp32 results as usual)
bool gemm_prefill_pair(const QMat& m1, const QMat& m2, const ActIn& in, int T, float* y1, float* y2, PrefillScratch& sc, cudaStream_t st,
                       PrefillPartials& p1, PrefillPartials& p2) {
    if (T <= pf_small_t() || getenv("PF_NOFUSE")) {
        gemm_prefill(m1, in, T, y1, sc, st); gemm_prefill(m2, in, T, y2, sc, st); return false;
    }
    p1.P = sc.P; p1.nb = gemm_partials(m1, in, T, p1.P, sc.p_elems, sc, st, false);
    const size_t used = (size_t)p1.nb * T * m1.N;
    p2.P = sc.P + used; p2.nb = gemm_partials(m2, in, T, p2.P, sc.p_elems - used, sc, st, false);
    p1.xs = p2.xs = in.xs0;
    return true;
}

// ---- multi-token attention pieces ----
__device__ __forceinline__ float bsum(float v, float* red) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
    if (w == 0) for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float bmax(float v, float* red) {
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : -INFINITY;
    if (w == 0) for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    if (threadIdx.x == 0) red[0] = v;
    __syncthreads();
    return red[0];
}

// per (head, token): RMS norm (+weight), optional RoPE, in place; K heads (and V) written to the cache at pos p0 + t
__global__ void k_qk_prefill(float* __restrict__ q, float* __restrict__ kv, int nhq, int nhk, int qstride, int kvstride,
                             const float* __restrict__ wq, const float* __restrict__ wk, float eps, int p0, float base, int rope,
                             __half* __restrict__ kc, __half* __restrict__ vc, int nslots) {
    __shared__ float red[32], buf[128];
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, pos = p0 + t;
    const bool isq = h < nhq;
    float* p = isq ? q + (size_t)t * qstride + h * 128 : kv + (size_t)t * kvstride + (h - nhq) * 128;
    const float val = p[d];
    const float r = rsqrtf(bsum(val * val, red) / 128.f + eps);
    buf[d] = val * r * (isq ? wq[d] : wk[d]);
    __syncthreads();
    float o = buf[d];
    if (rope) {
        const int i = d >> 1;
        float sn, cs; sincosf(pos * powf(base, -2.f * i / 128.f), &sn, &cs);
        const float x0 = buf[2 * i], x1 = buf[2 * i + 1];
        o = (d & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
    }
    p[d] = o;
    if (!isq) {
        const int kh = h - nhq;
        const size_t cb = ((size_t)(pos % nslots) * nhk + kh) * 128;
        kc[cb + d] = __float2half(o);
        vc[cb + d] = __float2half(kv[(size_t)t * kvstride + nhk * 128 + kh * 128 + d]);   // v follows k in the merged output
    }
}

// per (query head, token): attention over cache positions [max(0, pos - window + 1), pos]
__global__ void k_attn_prefill(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                               int nhq, int nhk, int p0, int window, int nslots, float scale, float* __restrict__ out) {
    extern __shared__ float sc[];
    __shared__ float red[32], qs[128], part[2][128];
    const int h = blockIdx.x, t = blockIdx.y, kh = h / (nhq / nhk), pos = p0 + t;
    const int pb = window > 0 ? max(0, pos - window + 1) : 0, n = pos - pb + 1;
    if (threadIdx.x < 128) qs[threadIdx.x] = q[(size_t)t * nhq * 128 + h * 128 + threadIdx.x] * scale;
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const __half* kr = kc + ((size_t)((pb + j) % nslots) * nhk + kh) * 128;
        float s = 0.f;
        for (int e = 0; e < 128; e += 2) { const float2 kv = __half22float2(*(const __half2*)(kr + e)); s += qs[e] * kv.x + qs[e + 1] * kv.y; }
        sc[j] = s; mx = fmaxf(mx, s);
    }
    mx = bmax(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) { const float e = __expf(sc[j] - mx); sc[j] = e; sum += e; }
    sum = bsum(sum, red);
    const int d = threadIdx.x & 127, half = threadIdx.x >> 7;
    float acc = 0.f;
    for (int j = half; j < n; j += 2) acc += sc[j] * __half2float(vc[((size_t)((pb + j) % nslots) * nhk + kh) * 128 + d]);
    part[half][d] = acc;
    __syncthreads();
    if (threadIdx.x < 128) out[(size_t)t * nhq * 128 + h * 128 + d] = (part[0][d] + part[1][d]) / sum;
}

void qk_prefill(float* q, float* kv, int nhq, int nhk, int T, const float* wq, const float* wk, float eps, int p0, float base,
                bool rope, __half* kc, __half* vc, int nslots, cudaStream_t st) {
    k_qk_prefill<<<dim3(nhq + nhk, T), 128, 0, st>>>(q, kv, nhq, nhk, nhq * 128, 2 * nhk * 128, wq, wk, eps, p0, base, rope ? 1 : 0, kc, vc, nslots);
}
void attn_prefill(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                  float scale, float* out, cudaStream_t st) {
    PTimer t("attention", st);
    const int maxn = window > 0 ? std::min(window, nslots) : nslots;
    k_attn_prefill<<<dim3(nhq, T), 256, maxn * 4, st>>>(q, kc, vc, nhq, nhk, p0, window, nslots, scale, out);
}

} // namespace eng

namespace eng {
// ---- tiled prompt attention (flash-style, fp32 math) ----
// block = (KV head, tile of QT tokens); its queries are QT tokens x G query heads (G = heads per KV head), M = QT*G.
// K/V of the visible positions stream through shared memory in chunks of KCH positions (fp16), online softmax per query.
// Thread layout: 256 threads; query q = threadIdx.x % M handled by 256/M threads that split the 128 dims (scores) and the
// 128 output dims (P.V).
template <int QT, int G>
__global__ void __launch_bounds__(256) k_attn_prefill2(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
        int nhq, int nhk, int T, int p0, int window, int nslots, float scale, float* __restrict__ out) {
    constexpr int M = QT * G, TPQ = 256 / M, DPT = 128 / TPQ, KCH = 32;   // threads per query, dims per thread
    static_assert(256 % M == 0 && 128 % TPQ == 0, "tile");
    __shared__ __half2 sk[KCH][64], sv[KCH][64];
    const int kh = blockIdx.x, t0 = blockIdx.y * QT;
    const int qi = threadIdx.x / TPQ, part = threadIdx.x % TPQ;          // query index in tile, dim part
    const int tq = t0 + qi / G, hq = kh * G + qi % G;                    // token, query head
    const bool qok = tq < T;
    const int pos = p0 + (qok ? tq : T - 1);
    // this thread's slice of q (dims part*DPT .. +DPT), pre-scaled
    float qv[DPT];
#pragma unroll
    for (int i = 0; i < DPT; i++) qv[i] = qok ? q[(size_t)tq * nhq * 128 + hq * 128 + part * DPT + i] * scale : 0.f;
    float acc[DPT]; for (int i = 0; i < DPT; i++) acc[i] = 0.f;
    float mrun = -INFINITY, lrun = 0.f;
    // visible range for the whole tile: from the earliest start to the last token's position
    const int last = p0 + min(t0 + QT, T) - 1;
    const int first = window > 0 ? max(0, p0 + t0 - window + 1) : 0;
    const int pb = window > 0 ? max(0, pos - window + 1) : 0;            // this query's window start
    for (int c0 = first; c0 <= last; c0 += KCH) {
        __syncthreads();
        for (int i = threadIdx.x; i < KCH * 64; i += 256) {              // load chunk: KCH positions x 64 half2
            const int j = i / 64, e = i % 64, p = c0 + j;
            const size_t base = ((size_t)(p % nslots) * nhk + kh) * 128;
            sk[j][e] = p <= last ? ((const __half2*)(kc + base))[e] : __float2half2_rn(0.f);
            sv[j][e] = p <= last ? ((const __half2*)(vc + base))[e] : __float2half2_rn(0.f);
        }
        __syncthreads();
        // scores for the chunk (each thread: partial dot over its dims, reduced across the TPQ threads of the query)
        float sc[KCH];
#pragma unroll 4
        for (int j = 0; j < KCH; j++) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < DPT; i += 2) { const float2 k2 = __half22float2(sk[j][(part * DPT + i) / 2]); s += qv[i] * k2.x + qv[i + 1] * k2.y; }
#pragma unroll
            for (int o = TPQ / 2; o; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o, TPQ);
            const int p = c0 + j;
            sc[j] = (qok && p >= pb && p <= pos) ? s : -INFINITY;
        }
        float cm = mrun;
        for (int j = 0; j < KCH; j++) cm = fmaxf(cm, sc[j]);
        if (cm == -INFINITY) continue;                                   // nothing visible yet for this query
        const float corr = __expf(mrun - cm);
        lrun *= corr;
        for (int i = 0; i < DPT; i++) acc[i] *= corr;
        for (int j = 0; j < KCH; j++) {
            const float w = sc[j] == -INFINITY ? 0.f : __expf(sc[j] - cm);
            lrun += w;
#pragma unroll
            for (int i = 0; i < DPT; i += 2) { const float2 v2 = __half22float2(sv[j][(part * DPT + i) / 2]); acc[i] += w * v2.x; acc[i + 1] += w * v2.y; }
        }
        mrun = cm;
    }
    if (qok)
#pragma unroll
        for (int i = 0; i < DPT; i++) out[(size_t)tq * nhq * 128 + hq * 128 + part * DPT + i] = acc[i] / lrun;
}

void attn_prefill2(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                   float scale, float* out, cudaStream_t st) {
    PTimer t("attention", st);
    constexpr int QT = 4, G = 16;
    if (nhq / nhk != G) throw std::runtime_error("attn_prefill2: expects 16 query heads per KV head");
    k_attn_prefill2<QT, G><<<dim3(nhk, (T + QT - 1) / QT), 256, 0, st>>>(q, kc, vc, nhq, nhk, T, p0, window, nslots, scale, out);
}
} // namespace eng

namespace eng {
// ---- prompt attention as fp16 GEMMs (cuBLAS), for long contexts ----
// Per tile of Tq tokens (Mq = Tq*16 query rows sharing the one local KV head):
//   S[Mq][Pk] = Q16 K^T            fp16 GEMM, fp16 accumulation over the 128 dims (as llama.cpp's Pascal flash attention)
//   P = exp(S - rowmax) masked      fp32 math, stored fp16 (values in [0, 1]); row sums in fp32
//   O = P V / rowsum               split over key chunks of 512 (fp16 accumulation inside a chunk), chunks summed in fp32
// Global layers read K/V in place (positions are contiguous); SWA layers gather their ring range first.
__global__ void k_q16(const float* __restrict__ q, int n, float scale, __half* __restrict__ q16) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) q16[i] = __float2half(q[i] * scale);
}
// the 16 query heads of KV head kh, tokens contiguous: q16[t][16][128]
__global__ void k_q16h(const float* __restrict__ q, int T, int nhk, int kh, float scale, __half* __restrict__ q16) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < T * 16 * 128; i += gridDim.x * blockDim.x) { const int t = i >> 11; q16[i] = __float2half(q[((size_t)(t * nhk + kh) << 11) + (i & 2047)] * scale); }
}
static void q16_of(const float* q, int T, int nhk, int kh, float scale, __half* q16, cudaStream_t st) {
    if (nhk == 1) k_q16<<<256, 256, 0, st>>>(q, T * 16 * 128, scale, q16); else k_q16h<<<256, 256, 0, st>>>(q, T, nhk, kh, scale, q16);
}
__global__ void k_gather_kv(const __half* __restrict__ kc, const __half* __restrict__ vc, int first, int n, int nslots, int nhk, int kh,
                            __half* __restrict__ kg, __half* __restrict__ vg) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 16; i += gridDim.x * blockDim.x) {   // 16 x uint4 per row
        const int r = i / 16, e = i % 16;
        const size_t src = ((size_t)((first + r) % nslots) * nhk + kh) * 16 + e;
        ((uint4*)kg)[i] = ((const uint4*)kc)[src]; ((uint4*)vg)[i] = ((const uint4*)vc)[src];
    }
}
// one block per query row: mask (causal + window), softmax numerator in place (fp16), row sum
__device__ __forceinline__ float tof(__half x) { return __half2float(x); }
__device__ __forceinline__ float tof(float x) { return x; }
template <typename TS>
__global__ void k_softmax_rows(const TS* S, int ld, int Pk, int t0, int p0, int first, int window, float* __restrict__ rsum, __half* P, int ldp) {
    __shared__ float red[32];
    const int m = blockIdx.x, pos = p0 + t0 + m / 16;
    const int lo = (window > 0 ? max(first, pos - window + 1) : first) - first, hi = min(pos - first, Pk - 1);
    const TS* row = S + (size_t)m * ld;
    __half* prow = P + (size_t)m * ldp;
    float mx = -INFINITY;
    for (int j = lo + threadIdx.x; j <= hi; j += blockDim.x) mx = fmaxf(mx, tof(row[j]));
    mx = bmax(mx, red);
    float sum = 0.f;
    for (int j = threadIdx.x; j < Pk; j += blockDim.x) {
        float e = 0.f;
        if (j >= lo && j <= hi) { e = __expf(tof(row[j]) - mx); sum += e; }
        prow[j] = __float2half(e);
    }
    sum = bsum(sum, red);
    if (threadIdx.x == 0) rsum[m] = sum;
}
// out[m][d] = sum_c part[c][m][d] / rsum[m]   (part: nc x Mq x 128 fp16); out rows are [t][head] = m
__global__ void k_attn_reduce(const __half* __restrict__ part, int nc, int Mq, const float* __restrict__ rsum, float* __restrict__ out, int nhk, int kh) {
    const size_t MD = (size_t)Mq * 128;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < MD / 2; i += (size_t)gridDim.x * blockDim.x) {
        float2 a = make_float2(0.f, 0.f);
        for (int c = 0; c < nc; c++) { const float2 v = __half22float2(((const __half2*)(part + c * MD))[i]); a.x += v.x; a.y += v.y; }
        const float r = 1.f / rsum[(2 * i) / 128];
        ((float2*)out)[(((i >> 10) * nhk + kh) << 10) + (i & 1023)] = make_float2(a.x * r, a.y * r);   // token i >> 10
    }
}

// one kernel for the whole attention (attn_fused.cuh); small batches stay on the older paths, which are as fast there. PF_ATTN_FUSED=0: never. Too little scratch: the older path, said once
bool pf_fused_default = true;   // muse_sm60 sets it to false
static bool fused_for(int T, int p0, int window, const PrefillScratch& sc);
void attn_prefill_gemm(const float* q, const __half* kc, const __half* vc, int nhq, int T, int p0, int window, int nslots,
                       float scale, float* out, PrefillScratch& sc, cudaStream_t st, int nhk) {
    if (window > 0 && nhq == 16 * nhk && fused_for(T, p0, window, sc)) { attn_prefill_tiled(q, kc, vc, nhq, T, p0, window, nslots, scale, out, sc, st, nhk, nullptr, 0); return; }
    PTimer tm("attention", st);
    static const int KCH = getenv("PF_ATTN_KCH") ? atoi(getenv("PF_ATTN_KCH")) : (attn_fp16() ? 512 : 128);   // P.V keys per fp16-accumulated chunk
    if (nhq != 16 * nhk || (nhk > 1 && window <= 0)) throw std::runtime_error("attn_prefill_gemm: 16 query heads per KV head expected");
    cublasHandle_t h = blas();
    BCK(cublasSetStream(h, st));
    const __half one = __float2half(1.f), zero = __float2half(0.f);
    // scratch: W16 = [Q16 (T*16*128)] [gathered K, V for SWA (window + T rows each)]; P = [S][partials][row sums]
    __half* q16 = sc.W16;
    __half* kg = q16 + (size_t)T * 16 * 128;
    __half* vg = kg + (size_t)(window + T + KCH) * 128;
    if ((size_t)(vg - sc.W16) + (size_t)(window + T + KCH) * 128 > sc.w16_elems) throw std::runtime_error("attn_prefill_gemm: W16 scratch");
    const size_t budget = sc.p_elems;                 // fp16 elements for S + partials + row sums
    // tile size: S (Mq x Pk) + partials (Pk/512+1 chunks x Mq x 128) + Mq*2 halfs for the row sums  <= budget
    const int Pmax = p0 + T - (window > 0 ? std::max(0, p0 - window + 1) : 0) + 1;
    // scores: 0 = fp32 accumulation, fp32 stored; 1 = fp16 accumulation (llama.cpp-like); 2 = fp32 accumulation stored fp16
    static const int smode = getenv("PF_ATTN_SMODE") ? atoi(getenv("PF_ATTN_SMODE")) : (attn_fp16() ? 1 : 0);
    const bool s32 = smode == 0;
    // per query row: padded scores (ld <= Pmax + 7; fp32 scores take 2 halfs each) + partials (<= Pmax / KCH + 1 chunks)
    // + the row sum (2 halfs); plus a fixed 64 halfs for the alignment of the row sums
    const size_t per_row = (size_t)(Pmax + 8) * (s32 ? 3 : 1) + ((size_t)Pmax / KCH + 2) * 128 + 2;
    int Tq = (int)std::min<size_t>(T, (budget - 64) / (per_row * 16));
    if (Tq < 1) throw std::runtime_error("attn_prefill_gemm: context too long for the scratch");
    if (Tq < T) Tq = std::max(1, Tq / 16 * 16);
    for (int kh = 0; kh < nhk; kh++) { q16_of(q, T, nhk, kh, scale, q16, st);
    for (int t0 = 0; t0 < T; t0 += Tq) {
        const int tq = std::min(Tq, T - t0), Mq = tq * 16;
        const int first = window > 0 ? std::max(0, p0 + t0 - window + 1) : 0, last = p0 + t0 + tq - 1, Pk = last - first + 1;
        const __half *K, *V;
        if (window > 0) {
            k_gather_kv<<<std::min(1024, (Pk * 16 + 255) / 256), 256, 0, st>>>(kc, vc, first, Pk, nslots, nhk, kh, kg, vg);
            K = kg; V = vg;
        } else { K = kc + (size_t)first * 128; V = vc + (size_t)first * 128; }
        const int ld = (Pk + 7) / 8 * 8;
        __half* S = sc.P;                                    // P (fp16 probabilities); fp32 scores follow it when s32
        float* S32 = (float*)(S + (size_t)Mq * ld);
        const int nfull = Pk / KCH, rem = Pk % KCH, nch = nfull + (rem ? 1 : 0);
        __half* part = s32 ? (__half*)(S32 + (size_t)Mq * ld) : S + (size_t)Mq * ld;
        float* rs = (float*)(part + (size_t)nch * Mq * 128 + 8);
        rs = (float*)(((uintptr_t)rs + 15) & ~(uintptr_t)15);
        // S (col-major Pk x Mq) = K (Pk x 128) * Q^T (128 x Mq)
        if (s32) { { PTimer t1("att QK", st);
            const float f1 = 1.f, f0 = 0.f;
            BCK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Pk, Mq, 128, &f1, K, CUDA_R_16F, 128, q16 + (size_t)t0 * 16 * 128, CUDA_R_16F, 128,
                             &f0, S32, CUDA_R_32F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            } { PTimer t1("att softmax", st);
            k_softmax_rows<float><<<Mq, 256, 0, st>>>(S32, ld, Pk, t0, p0, first, window, rs, S, ld);
        } } else { { PTimer t1("att QK", st);
            if (smode == 2) {
                const float f1 = 1.f, f0 = 0.f;
                BCK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, Pk, Mq, 128, &f1, K, CUDA_R_16F, 128, q16 + (size_t)t0 * 16 * 128, CUDA_R_16F, 128,
                                 &f0, S, CUDA_R_16F, ld, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            } else
            BCK(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, Pk, Mq, 128, &one, K, 128, q16 + (size_t)t0 * 16 * 128, 128, &zero, S, ld)); }
            PTimer t1("att softmax", st);
            k_softmax_rows<__half><<<Mq, 256, 0, st>>>(S, ld, Pk, t0, p0, first, window, rs, S, ld);
        }
        // partial O^T (128 x Mq) per key chunk c = V_c^T (128 x KCH) * P_c^T (KCH x Mq)
        { PTimer t1("att PV", st);
        if (nfull) BCK(cublasHgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, Mq, KCH, &one, V, 128, (long long)KCH * 128,
                                                 S, ld, KCH, &zero, part, 128, (long long)Mq * 128, nfull));
        if (rem) BCK(cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, Mq, rem, &one, V + (size_t)nfull * KCH * 128, 128,
                                 S + (size_t)nfull * KCH, ld, &zero, part + (size_t)nfull * Mq * 128, 128));
        } { PTimer t1("att reduce", st);
        k_attn_reduce<<<std::min(1024, (Mq * 64 + 255) / 256), 256, 0, st>>>(part, nch, Mq, rs, out + (size_t)t0 * nhk * 16 * 128, nhk, kh); }
    } }
}

// ---- tiled version (default): key tiles of NKT x query tiles, cuBLAS fp16 GEMMs on shapes it likes, online softmax ----
//   S = K[:, 0:64] Q^T + K[:, 64:128] Q^T   two fp16 GEMMs, added in fp32 (chains of 64 products instead of 128)
//   per chunk of KCH = 128 keys: P = exp(S - chunk max), fp16; the chunk's largest weight is always 1, so nothing underflows because of another chunk
//   O_c = P_c V_c (fp16 inside the chunk); O, max and sum are merged over chunks and key tiles in fp32
// One pass over the scores (the old softmax read them twice), state per query row: O (in `out`), max, sum.
#ifndef TKC_
#define TKC_ 128
#endif
enum { TKC = TKC_, NV = TKC / 128 };
// warp = one query row x one chunk of TKC keys, lane = NV x 4 keys
__global__ void k_chunk_softmax(const __half* __restrict__ S0, const __half* __restrict__ S1, int ld, int Mq, int nk, int nch, int t0pos, int first, int window, __half* __restrict__ P, float* __restrict__ mc, float* __restrict__ sc) {
    const int l = threadIdx.x & 31;
    for (int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); u < Mq * nch; u += gridDim.x * (blockDim.x >> 5)) {
        const int m = u / nch, c = u % nch, j = c * TKC + l * 4, pos = t0pos + m / 16, lo = window > 0 ? pos - window + 1 - first : 0, hi = min(pos - first, nk - 1);
        const size_t at = (size_t)m * ld + j; float v[NV][4], mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < NV; g++) { const uint2 r0 = *(const uint2*)(S0 + at + g * 128); const float2 a = __half22float2(((const __half2*)&r0)[0]), b = __half22float2(((const __half2*)&r0)[1]); v[g][0] = a.x; v[g][1] = a.y; v[g][2] = b.x; v[g][3] = b.y;
            const uint2 r1 = *(const uint2*)(S1 + at + g * 128); const float2 d = __half22float2(((const __half2*)&r1)[0]), e = __half22float2(((const __half2*)&r1)[1]); v[g][0] += d.x; v[g][1] += d.y; v[g][2] += e.x; v[g][3] += e.y; 
#pragma unroll
            for (int i = 0; i < 4; i++) { const int q = j + g * 128 + i; if (q < lo || q > hi) v[g][i] = -INFINITY; mx = fmaxf(mx, v[g][i]); } }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int g = 0; g < NV; g++) {
#pragma unroll
            for (int i = 0; i < 4; i++) { v[g][i] = v[g][i] == -INFINITY ? 0.f : __expf(v[g][i] - mx); sum += v[g][i]; }
            uint2 w; ((__half2*)&w)[0] = __floats2half2_rn(v[g][0], v[g][1]); ((__half2*)&w)[1] = __floats2half2_rn(v[g][2], v[g][3]); *(uint2*)(P + at + g * 128) = w; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (l == 0) { mc[u] = mx; sc[u] = sum; } } }
__global__ void k_chunk_softmax1(const __half* __restrict__ S0, int ld, int Mq, int nk, int nch, int t0pos, int first, int window, __half* __restrict__ P, float* __restrict__ mc, float* __restrict__ sc) {
    const int l = threadIdx.x & 31;
    for (int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); u < Mq * nch; u += gridDim.x * (blockDim.x >> 5)) {
        const int m = u / nch, c = u % nch, j = c * TKC + l * 4, pos = t0pos + m / 16, lo = window > 0 ? pos - window + 1 - first : 0, hi = min(pos - first, nk - 1);
        const size_t at = (size_t)m * ld + j; float v[NV][4], mx = -INFINITY;
#pragma unroll
        for (int g = 0; g < NV; g++) { const uint2 r0 = *(const uint2*)(S0 + at + g * 128); const float2 a = __half22float2(((const __half2*)&r0)[0]), b = __half22float2(((const __half2*)&r0)[1]); v[g][0] = a.x; v[g][1] = a.y; v[g][2] = b.x; v[g][3] = b.y;
            
#pragma unroll
            for (int i = 0; i < 4; i++) { const int q = j + g * 128 + i; if (q < lo || q > hi) v[g][i] = -INFINITY; mx = fmaxf(mx, v[g][i]); } }
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        float sum = 0.f;
#pragma unroll
        for (int g = 0; g < NV; g++) {
#pragma unroll
            for (int i = 0; i < 4; i++) { v[g][i] = v[g][i] == -INFINITY ? 0.f : __expf(v[g][i] - mx); sum += v[g][i]; }
            uint2 w; ((__half2*)&w)[0] = __floats2half2_rn(v[g][0], v[g][1]); ((__half2*)&w)[1] = __floats2half2_rn(v[g][2], v[g][3]); *(uint2*)(P + at + g * 128) = w; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        if (l == 0) { mc[u] = mx; sc[u] = sum; } } }
// block of 64 threads per query row, thread = 2 dims
__global__ void k_chunk_merge(const __half* __restrict__ part, int Mq, int nch, const float* __restrict__ mc, const float* __restrict__ sc, bool begin, bool end, float* __restrict__ M, float* __restrict__ R, float* __restrict__ O, int nhk, int kh) {
    __shared__ float w[128]; __shared__ float red[2]; const int t = threadIdx.x;
    for (int m = blockIdx.x; m < Mq; m += gridDim.x) { float mx = begin ? -INFINITY : M[m]; const float m0 = mx;
        for (int c = t; c < nch; c += 64) mx = fmaxf(mx, mc[m * nch + c]);
#pragma unroll
        for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
        if ((t & 31) == 0) red[t >> 5] = mx; __syncthreads(); mx = fmaxf(red[0], red[1]); float sum = 0.f;
        for (int c = t; c < nch; c += 64) { const float x = mc[m * nch + c], f = x == -INFINITY ? 0.f : __expf(x - mx); w[c] = f; sum += f * sc[m * nch + c]; }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
        __syncthreads(); if ((t & 31) == 0) red[t >> 5] = sum; __syncthreads(); sum = red[0] + red[1]; const float f0 = begin ? 0.f : __expf(m0 - mx); if (!begin) sum += R[m] * f0;
        float2* o = (float2*)(O + (size_t)((((m >> 4) * nhk + kh) << 4) + (m & 15)) * 128) + t; float2 a = make_float2(0.f, 0.f); if (!begin) { a = *o; a.x *= f0; a.y *= f0; }
        for (int c = 0; c < nch; c++) { const float f = w[c]; if (f == 0.f) continue; const float2 v = __half22float2(((const __half2*)(part + ((size_t)c * Mq + m) * 128))[t]); a.x = fmaf(v.x, f, a.x); a.y = fmaf(v.y, f, a.y); }
        if (end) { const float r = 1.f / sum; a.x *= r; a.y *= r; } *o = a; if (t == 0) { M[m] = mx; R[m] = sum; } __syncthreads(); } }

} // namespace eng
#include "attn_fused.cuh"
namespace eng {
static int fused_room(int T, const PrefillScratch& sc) { const size_t Mq = (size_t)(T + 7) / 8 * 128, e = sc.p_elems / 2; return e < 2 * Mq ? 0 : (int)std::min<size_t>((e - 2 * Mq) / (Mq * 130), 1 << 20); }   // segments (output, max, sum as fp32) that fit
static bool fused_for(int T, int p0, int window, const PrefillScratch& sc) {
    static const bool on = getenv("PF_ATTN_FUSED") ? atoi(getenv("PF_ATTN_FUSED")) != 0 : pf_fused_default; static const int tg = getenv("PF_FUSED_T") ? atoi(getenv("PF_FUSED_T")) : 32, tw = getenv("PF_FUSED_TW") ? atoi(getenv("PF_FUSED_TW")) : 192;
    if (!on || attn_fp16() || T < (window > 0 ? tw : tg)) return false;
    const int need = window > 0 ? (std::min(p0 + T, window + T + af::SW) + af::SW - 1) / af::SW : af::seg_at(std::min(p0 + T, af::Z0)); if (need <= fused_room(T, sc) && (window <= 0 || ((size_t)(T + 7) / 8 * 8 * 16 + 2 * (size_t)(window + T + af::SW)) * 128 <= sc.w16_elems)) return true;
    static bool said = false; if (!said) { said = true; fprintf(stderr, "prompt attention: scratch for %d segments, %d needed (batch %d): older, slower path\n", fused_room(T, sc), need, T); } return false; }
void attn_prefill_tiled(const float* q, const __half* kc, const __half* vc, int nhq, int T, int p0, int window, int nslots, float scale, float* out, PrefillScratch& sc, cudaStream_t st, int nhk, const unsigned char* ram, int ptok) {
    PTimer tm("attention", st); if (nhq != 16 * nhk) throw std::runtime_error("attn_prefill_tiled: 16 query heads per KV head expected");
    static const int NKT = getenv("PF_ATTN_NKT") ? atoi(getenv("PF_ATTN_NKT")) : 8192, KD = attn_fp16() ? 128 : getenv("PF_ATTN_KD") ? atoi(getenv("PF_ATTN_KD")) : 64;
    cublasHandle_t h = blas(); BCK(cublasSetStream(h, st)); const __half one = __float2half(1.f), zero = __float2half(0.f);
    const bool fuse = fused_for(T, p0, window, sc); const int GAP = fuse ? std::max<int>(TKC, af::SW) : TKC;   // the fused path gathers from a fixed position on: up to SW - 1 keys before the window (in a full ring these may already hold newer keys: finite, and masked in the kernel)
    __half *q16 = sc.W16, *kg = q16 + (size_t)((T + 7) / 8 * 8) * 16 * 128, *vg = kg + (size_t)(window + T + GAP) * 128;
    if ((size_t)(vg - sc.W16) + (size_t)(window + T + GAP) * 128 > sc.w16_elems) throw std::runtime_error("attn_prefill_tiled: W16 scratch");
    const int span = (window > 0 ? std::min(p0 + T, window + T) : p0 + T), nkt = std::min(NKT, (span + TKC - 1) / TKC * TKC), nct = nkt / TKC;
    const size_t per_row = (size_t)nkt * 2 + (size_t)nct * (128 + 4) + 8; int Tq = (int)std::min<size_t>(T, (sc.p_elems - 256) / (per_row * 16)); if (Tq < 1) throw std::runtime_error("attn_prefill_tiled: scratch"); if (Tq < T) Tq = std::max(1, Tq / 32 * 32);
    // Keys and values are read where they are (rows of nhk x 128). The GEMMs read a tile many times, so tiles that lie (partly) in RAM are first copied
    // to scratch, once per call if all of them fit; same row stride there, so the same GEMM kernels run and the result does not depend on where the tile was.
    // T is rounded up to 8 rows (q and out must have room for them; their results are not used): one fused kernel per group of tiles (env PF_ATTN_FUSED=0: the GEMM path below)
    static const bool s32 = getenv("PF_ATTN_S32") && atoi(getenv("PF_ATTN_S32"));   // global layers: scores summed in fp32 too
    const int hs = window > 0 ? 128 : nhk * 128; const size_t tile_n = (size_t)nkt * hs, stage_n = window > 0 ? 0 : (sc.w16_elems - (size_t)(kg - sc.W16)) / (2 * tile_n);
    std::vector<int> at(window > 0 ? 0 : (span + nkt - 1) / nkt, -1); size_t staged = 0;
    auto tile = [&](int k0, const __half*& Kt, const __half*& Vt) { const int i = k0 / nkt, n = std::min(nkt, p0 + T - k0); Kt = kc + (size_t)k0 * hs; Vt = vc + (size_t)k0 * hs; if (!ram) return;
        bool far = false; for (int p = k0 / ptok; p <= (k0 + n - 1) / ptok; p++) far |= ram[p] != 0; if (!far) return;
        if (at[i] < 0) { if (stage_n < 1) throw std::runtime_error("attn_prefill_tiled: no scratch for keys in RAM"); if (staged == stage_n) { std::fill(at.begin(), at.end(), -1); staged = 0; } at[i] = (int)staged++;
            for (int a = k0; a < k0 + n;) { const int e = std::min(k0 + n, (a / ptok + 1) * ptok); const size_t o = (size_t)(a - k0) * hs, nb = (size_t)(e - a) * hs * 2;   // page by page: one copy must not span two kinds of memory
                PCK(cudaMemcpyAsync(kg + 2 * at[i] * tile_n + o, kc + (size_t)a * hs, nb, cudaMemcpyDefault, st)); PCK(cudaMemcpyAsync(kg + (2 * at[i] + 1) * tile_n + o, vc + (size_t)a * hs, nb, cudaMemcpyDefault, st)); a = e; } }
        Kt = kg + 2 * at[i] * tile_n; Vt = kg + (2 * at[i] + 1) * tile_n; };
    if (fuse && window > 0) { const int Mq = (T + 7) / 8 * 128, first = std::max(0, p0 - window + 1) / af::SW * af::SW, n = p0 + T - first, sg = af::SW, ns = (n + sg - 1) / sg;   // from a fixed position on; keys before the window are masked
        float *part = (float*)sc.P, *pm = part + (size_t)ns * Mq * 128, *pr = pm + (size_t)ns * Mq, *Mx = pr + (size_t)ns * Mq, *R = Mx + Mq;
        for (int kh = 0; kh < nhk; kh++) { af::k_qT<<<std::min(448, Mq / 32), 512, 0, st>>>(q, nhk, kh, Mq, scale, q16);
            const bool wrap = first % nslots + n > nslots || nhk > 1; const __half *K = kc + (size_t)(first % nslots) * 128, *V = vc + (size_t)(first % nslots) * 128;   // ring without a wrap: read in place
            if (wrap) { k_gather_kv<<<std::min(1024, (n * 16 + 255) / 256), 256, 0, st>>>(kc, vc, first, n, nslots, nhk, kh, kg, vg); K = kg; V = vg; }
            { PTimer t1("att fused", st); af::k_fused<true><<<dim3(Mq / 128, ns), 256, 0, st>>>(q16, K, V, 128, Mq, n, p0 - first, p0 - window + 1 - first, sg, part, pm, pr); }
            { PTimer t1("att reduce", st); af::k_fused_merge<<<std::min(448, Mq / 8), 256, 0, st>>>(part, pm, pr, Mq, ns, true, true, Mx, R, out, nhk, kh); } }
        return; }
    if (fuse) { const int Mq = (T + 7) / 8 * 128, P = p0 + T, gmax = std::min(fused_room(T, sc), af::seg_at(P)); float *part = (float*)sc.P, *pm = part + (size_t)gmax * Mq * 128, *pr = pm + (size_t)gmax * Mq, *Mx = pr + (size_t)gmax * Mq, *R = Mx + Mq;
        for (int kh = 0; kh < nhk; kh++) { af::k_qT<<<std::min(448, Mq / 32), 512, 0, st>>>(q, nhk, kh, Mq, scale, q16);
            // neighbouring tiles on the card share a launch, a tile from RAM gets its own; one launch has one segment length
            auto launch = [&](int g0, int a, int n, const __half* Kt, const __half* Vt) { while (n > 0) { PTimer t1("att fused", st); const int m = a < af::Z0 ? std::min(n, af::Z0 - a) : n, sg = a < af::Z0 ? af::S0 : af::SEG; const size_t o = (size_t)(af::seg_at(a) - af::seg_at(g0)) * Mq;
                (s32 ? af::k_fused<true> : af::k_fused<false>)<<<dim3(Mq / 128, (m + sg - 1) / sg), 256, 0, st>>>(q16, Kt + kh * 128, Vt + kh * 128, hs, Mq, m, p0 - a, -(1 << 28), sg, part + o * 128, pm + o, pr + o); a += m; n -= m; Kt += (size_t)m * hs; Vt += (size_t)m * hs; } };
            for (int g0 = 0, g1; g0 < P; g0 = g1) { g1 = std::min(P, g0 + nkt); while (g1 < P && af::seg_at(std::min(P, g1 + nkt)) - af::seg_at(g0) <= gmax) g1 = std::min(P, g1 + nkt); int ra = g0, rn = 0;
                for (int k0 = g0; k0 < g1; k0 += nkt) { const int nk = std::min(nkt, g1 - k0); const __half *Kt, *Vt; tile(k0, Kt, Vt);
                    if (Kt == kc + (size_t)k0 * hs) { if (!rn) ra = k0; rn += nk; } else { launch(g0, ra, rn, kc + (size_t)ra * hs, vc + (size_t)ra * hs); rn = 0; launch(g0, k0, nk, Kt, Vt); } }
                launch(g0, ra, rn, kc + (size_t)ra * hs, vc + (size_t)ra * hs);
                { PTimer t1("att reduce", st); af::k_fused_merge<<<std::min(448, Mq / 8), 256, 0, st>>>(part, pm, pr, Mq, af::seg_at(g1) - af::seg_at(g0), g0 == 0, g1 >= P, Mx, R, out, nhk, kh); } } }
        return; }
    for (int kh = 0; kh < nhk; kh++) { q16_of(q, T, nhk, kh, scale, q16, st);
    for (int t0 = 0; t0 < T; t0 += Tq) { const int tq = std::min(Tq, T - t0), Mq = tq * 16, first = window > 0 ? std::max(0, p0 + t0 - window + 1) : 0, Pk = p0 + t0 + tq - first; const __half *K = kc, *V = vc;
        if (window > 0) { k_gather_kv<<<std::min(1024, (Pk * 16 + 255) / 256), 256, 0, st>>>(kc, vc, first, Pk, nslots, nhk, kh, kg, vg); K = kg; V = vg; }
        __half *S0 = sc.P, *S1 = S0 + (size_t)Mq * nkt, *part = S1 + (size_t)Mq * nkt; float *mc = (float*)(((uintptr_t)(part + (size_t)nct * Mq * 128) + 15) & ~(uintptr_t)15), *ss = mc + (size_t)nct * Mq, *Mx = ss + (size_t)nct * Mq, *R = Mx + Mq; const __half* Q = q16 + (size_t)t0 * 16 * 128;
        for (int k0 = 0; k0 < Pk; k0 += nkt) { const int nk = std::min(nkt, Pk - k0), nch = (nk + TKC - 1) / TKC, full = nk / TKC, rem = nk % TKC, ld = nkt; const __half *Kt, *Vt;
            if (window > 0) { Kt = K + (size_t)k0 * 128; Vt = V + (size_t)k0 * 128; } else { tile(k0, Kt, Vt); Kt += kh * 128; Vt += kh * 128; }   // rows hold nhk heads of 128
            { PTimer t1("att QK", st); for (int d = 0; d < 128; d += KD) BCK(cublasHgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, nk, Mq, KD, &one, Kt + d, hs, Q + d, 128, &zero, d ? S1 : S0, ld)); }
            if (KD == 128) { PTimer t1("att softmax", st); k_chunk_softmax1<<<std::min(2048, (Mq * nch + 7) / 8), 256, 0, st>>>(S0, ld, Mq, nk, nch, p0 + t0, first + k0, window, S0, mc, ss); }
            else { PTimer t1("att softmax", st); k_chunk_softmax<<<std::min(2048, (Mq * nch + 7) / 8), 256, 0, st>>>(S0, S1, ld, Mq, nk, nch, p0 + t0, first + k0, window, S0, mc, ss); }
            { PTimer t1("att PV", st); if (full) BCK(cublasHgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, Mq, TKC, &one, Vt, hs, (long long)TKC * hs, S0, ld, TKC, &zero, part, 128, (long long)Mq * 128, full));
              if (rem) BCK(cublasHgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, Mq, rem, &one, Vt + (size_t)full * TKC * hs, hs, S0 + (size_t)full * TKC, ld, &zero, part + (size_t)full * Mq * 128, 128)); }
            { PTimer t1("att reduce", st); k_chunk_merge<<<std::min(1024, Mq), 64, 0, st>>>(part, Mq, nch, mc, ss, k0 == 0, k0 + nk >= Pk, Mx, R, out + (size_t)t0 * nhk * 16 * 128, nhk, kh); } } } } }
} // namespace eng

namespace eng {
// ---- prompt attention with fp32-accumulating GEMMs (mode B / sm_61, where fp16 arithmetic is 1/64 rate) ----
// Any nhk (16 query heads per KV head). Per KV head kh and query tile: S = Q16 K^T (fp32), softmax -> P (fp16, in [0, 1]),
// O = P V with fp32 accumulation over all keys (no chunking needed), out = O / rowsum scattered to [t][head][128].
__global__ void k_q16g(const float* __restrict__ q, int T, int nhq, int kh, float scale, __half* __restrict__ q16) {
    const int n = T * 16 * 128;   // q16[(t * 16 + j) * 128 + d] = q[t][kh * 16 + j][d] * scale
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = i / (16 * 128), r = i % (16 * 128);
        q16[i] = __float2half(q[(size_t)t * nhq * 128 + kh * 16 * 128 + r] * scale);
    }
}
__global__ void k_gather_kv_h(const __half* __restrict__ kc, const __half* __restrict__ vc, int first, int n, int nslots, int nhk, int kh,
                              __half* __restrict__ kg, __half* __restrict__ vg) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 16; i += gridDim.x * blockDim.x) {
        const int r = i / 16, e = i % 16;
        const size_t src = ((size_t)((first + r) % nslots) * nhk + kh) * 16 + e;
        ((uint4*)kg)[i] = ((const uint4*)kc)[src]; ((uint4*)vg)[i] = ((const uint4*)vc)[src];
    }
}
__global__ void k_attn_norm_out(const float* __restrict__ O, int Mq, const float* __restrict__ rsum, int nhq, int kh, float* __restrict__ out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < Mq * 128; i += gridDim.x * blockDim.x) {
        const int m = i / 128, d = i % 128, t = m / 16, j = m % 16;
        out[((size_t)t * nhq + kh * 16 + j) * 128 + d] = O[i] / rsum[m];
    }
}
__global__ void k_q32g(const float* __restrict__ q, int T, int nhq, int kh, float scale, float* __restrict__ q32) {
    const int n = T * 16 * 128;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int t = i / (16 * 128), r = i % (16 * 128);
        q32[i] = q[(size_t)t * nhq * 128 + kh * 16 * 128 + r] * scale;
    }
}
// K rows first..first+n-1 of head kh (ring for SWA) -> fp32 [n][128]; V likewise -> fp16 contiguous [n][128]
__global__ void k_kv32(const __half* __restrict__ kc, const __half* __restrict__ vc, int first, int n, int nslots, int nhk, int kh,
                       float* __restrict__ k32, __half* __restrict__ vg) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n * 64; i += gridDim.x * blockDim.x) {
        const int r = i / 64, e = i % 64;
        const size_t src = ((size_t)((first + r) % nslots) * nhk + kh) * 64 + e;
        const float2 f = __half22float2(((const __half2*)kc)[src]);
        ((float2*)k32)[i] = f; ((__half2*)vg)[i] = ((const __half2*)vc)[src];
    }
}
// one key chunk: per row (query m = t*16 + j, position p0 + t0 + t): mask, chunk max, P = exp(S - max) (fp16), chunk sum
__global__ void k_softmax_chunk(const float* __restrict__ S, int ld, int nk, int key0, int t0, int p0, int window,
                                __half* __restrict__ P, float* __restrict__ cm, float* __restrict__ cl) {
    __shared__ float red[32];
    const int m = blockIdx.x, pos = p0 + t0 + m / 16;
    const int lo = window > 0 ? pos - window + 1 : -0x40000000;
    const float* row = S + (size_t)m * ld; __half* prow = P + (size_t)m * ld;
    float v[16]; float mx = -INFINITY;   // nk <= 16 * 256
#pragma unroll
    for (int i = 0; i < 16; i++) { const int j = threadIdx.x + i * 256, kp = key0 + j;
        v[i] = (j < nk && kp <= pos && kp >= lo) ? row[j] : -INFINITY; mx = fmaxf(mx, v[i]); }
    mx = bmax(mx, red);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) { const int j = threadIdx.x + i * 256; const float e = v[i] == -INFINITY ? 0.f : __expf(v[i] - mx); sum += e; if (j < nk) prow[j] = __float2half(e); }
    sum = bsum(sum, red);
    if (threadIdx.x == 0) { cm[m] = mx; cl[m] = sum; }
}
// combine the chunk results: out = sum_c e^(m_c - M) O_c / sum_c e^(m_c - M) l_c, scattered to [t][head][128]
__global__ void k_chunk_combine(const float* __restrict__ Oc, const float* __restrict__ cm, const float* __restrict__ cl, int nch, int Mq,
                                int nhq, int kh, float* __restrict__ out) {
    const int m = blockIdx.x, d = threadIdx.x;   // 128 threads
    float M = -INFINITY; for (int c = 0; c < nch; c++) M = fmaxf(M, cm[(size_t)c * Mq + m]);
    float L = 0.f, o = 0.f;
    for (int c = 0; c < nch; c++) { const float mc = cm[(size_t)c * Mq + m]; if (mc == -INFINITY) continue; const float w = __expf(mc - M);
        L += w * cl[(size_t)c * Mq + m]; o += w * Oc[((size_t)c * Mq + m) * 128 + d]; }
    const int t = m / 16, j = m % 16;
    out[((size_t)t * nhq + kh * 16 + j) * 128 + d] = o / L;
}
void attn_prefill_gemm32(const float* q, const __half* kc, const __half* vc, int nhq, int nhk, int T, int p0, int window, int nslots,
                         float scale, float* out, void* scratch, size_t scratch_bytes, cudaStream_t st) {
    PTimer tm("attention", st);
    if (nhq != 16 * nhk) throw std::runtime_error("attn_prefill_gemm32: 16 query heads per KV head expected");
    constexpr int KCH = 4096;
    cublasHandle_t h = blas();
    BCK(cublasSetStream(h, st));
    const float f1 = 1.f, f0 = 0.f;
    const int first0 = window > 0 ? std::max(0, p0 - window + 1) : 0, Ptot = p0 + T - first0;   // keys of the whole batch
    // scratch: q32 [T*16][128] | K32 [Ptot][128] | V16 [Ptot][128] | per tile: S [Mq][KCH] f32, P [Mq][KCH] f16, Oc [nch][Mq][128], cm, cl [nch][Mq]
    auto align = [](char* p) { return (char*)(((uintptr_t)p + 255) & ~(uintptr_t)255); };
    char* sp = (char*)scratch;
    float* q32 = (float*)sp; sp = align(sp + (size_t)T * 16 * 128 * 4);
    const int nchmax = (Ptot + KCH - 1) / KCH + 1;
    const size_t per_row = (size_t)KCH * 6 + (size_t)nchmax * (128 * 4 + 8) + 64;
    // K32 / V16 hold all keys of the batch at once; for contexts too long for that (or that would leave only tiny tiles) one chunk of KCH keys at a time, converted again for every tile
    auto tile_of = [&](size_t keys) { const size_t u = (size_t)(sp - (char*)scratch) + keys * 128 * 6 + 1024; return u >= scratch_bytes ? 0 : (int)std::min<size_t>(T, (scratch_bytes - u) / (per_row * 16)); };
    const int tq_chunk = tile_of(KCH); const bool whole = tile_of(Ptot) >= 1 && tile_of(Ptot) * 4 >= tq_chunk; const int nkeep = whole ? Ptot : KCH;
    float* k32 = (float*)sp; sp = align(sp + (size_t)nkeep * 128 * 4);
    __half* v16 = (__half*)sp; sp = align(sp + (size_t)nkeep * 128 * 2);
    if ((size_t)(sp - (char*)scratch) > scratch_bytes) throw std::runtime_error("attn_prefill_gemm32: scratch too small for the context");
    const size_t left = scratch_bytes - (size_t)(sp - (char*)scratch);
    int Tq = (int)std::min<size_t>(T, left / (per_row * 16));
    if (Tq < 1) throw std::runtime_error("attn_prefill_gemm32: scratch too small for the context");
    for (int kh = 0; kh < nhk; kh++) {
        k_q32g<<<256, 256, 0, st>>>(q, T, nhq, kh, scale, q32);
        if (whole) k_kv32<<<std::min(2048, (Ptot * 64 + 255) / 256), 256, 0, st>>>(kc, vc, first0, Ptot, nslots, nhk, kh, k32, v16);
        for (int t0 = 0; t0 < T; t0 += Tq) {
            const int tq = std::min(Tq, T - t0), Mq = tq * 16;
            const int first = window > 0 ? std::max(0, p0 + t0 - window + 1) : 0, last = p0 + t0 + tq - 1;
            const int nch = (last - first + 1 + KCH - 1) / KCH;
            float* S = (float*)sp; __half* P = (__half*)align((char*)(S + (size_t)Mq * KCH));
            float* Oc = (float*)align((char*)(P + (size_t)Mq * KCH)); float* cm = Oc + (size_t)nch * Mq * 128; float* cl = cm + (size_t)nch * Mq;
            for (int c = 0; c < nch; c++) {
                const int key0 = first + c * KCH, nk = std::min(KCH, last - key0 + 1);
                const size_t ko = whole ? (size_t)(key0 - first0) * 128 : 0; const float* K = k32 + ko; const __half* V = v16 + ko;
                if (!whole) k_kv32<<<(nk * 64 + 255) / 256, 256, 0, st>>>(kc, vc, key0, nk, nslots, nhk, kh, k32, v16);
                { PTimer t1("att QK", st);
                BCK(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, nk, Mq, 128, &f1, K, 128, q32 + (size_t)t0 * 16 * 128, 128, &f0, S, KCH)); }
                { PTimer t1("att softmax", st); k_softmax_chunk<<<Mq, 256, 0, st>>>(S, KCH, nk, key0, t0, p0, window, P, cm + (size_t)c * Mq, cl + (size_t)c * Mq); }
                { PTimer t1("att PV", st);
                BCK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, 128, Mq, nk, &f1, V, CUDA_R_16F, 128, P, CUDA_R_16F, KCH, &f0, Oc + (size_t)c * Mq * 128, CUDA_R_32F, 128,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT)); }
            }
            k_chunk_combine<<<Mq, 128, 0, st>>>(Oc, cm, cl, nch, Mq, nhq, kh, out + (size_t)t0 * nhq * 128);
        }
    }
}
} // namespace eng
