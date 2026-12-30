/* SPDX-License-Identifier: MPL-2.0 */ // qmat.cu — per-type dispatch over the kernel library in pg/.
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "pg/types_a.cuh"
#include "qmat.cuh"
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#include <stdexcept>

namespace eng {
using namespace pg;

static constexpr int R = 4;

struct Tables { uint4* grid = nullptr; float* scf = nullptr; };
static std::map<uint32_t, Tables> g_tables;       // key: device * 1024 + ggml type
// the two GPUs' shards load in parallel threads: inserts into g_tables must not race (a corrupted map gave kernels
// wrong table pointers -> rare faults at startup, seen as cuBLAS EXECUTION_FAILED in the warmup)
static std::mutex g_tables_mu;
static uint32_t tkey(uint32_t type) { int d = 0; cudaGetDevice(&d); return (uint32_t)d * 1024 + type; }

// type id -> trait, via a visitor
template <class F> static bool visit(uint32_t t, F&& f) {
    switch (t) {
        case 21: f(IQ3S());   return true;   // IQ3_S
        case 18: f(IQ3XXS()); return true;   // IQ3_XXS
        case 22: f(IQ2S());   return true;   // IQ2_S
        case 11: f(Q3K());    return true;   // Q3_K
        case 10: f(Q2K());    return true;   // Q2_K
        case 23: f(IQ4XS());  return true;   // IQ4_XS
        case 16: f(IQ2XXS()); return true;   // IQ2_XXS
        case 17: f(IQ2XS());  return true;   // IQ2_XS
        case 19: f(IQ1S2());  return true;   // IQ1_S (v2 record; v3 = same record, compact table, for n > 1)
        case 29: f(IQ1M2());  return true;   // IQ1_M
        case 12: f(Q4K());    return true;   // Q4_K
        case 8:  f(Q80());    return true;   // Q8_0
        case 42: f(Q20());    return true;   // Q2_0
        default: return false;
    }
}

// multi-column kernels use the compact-table IQ1 variants (same packed weights, own table: key type | 512)
template <class T> struct NTrait { typedef T type; static constexpr uint32_t key = 0; };
template <> struct NTrait<IQ1S2> { typedef IQ1S3 type; static constexpr uint32_t key = 512; };
template <> struct NTrait<IQ1M2> { typedef IQ1M3 type; static constexpr uint32_t key = 512; };

bool qmat_supported(uint32_t t) { return visit(t, [](auto) {}); }
bool qmat_needs_exp14(uint32_t t) { bool r = false; visit(t, [&](auto tr) { r = decltype(tr)::ACT_EXP == 14; }); return r; }

void qmat_init_tables() {
    std::lock_guard<std::mutex> lk(g_tables_mu);
    for (uint32_t t : {21u, 18u, 22u, 11u, 10u, 23u, 16u, 17u, 19u, 29u, 12u, 8u, 42u}) {
        visit(t, [&](auto tr) {
            typedef decltype(tr) T;
            std::vector<uint8_t> g(T::GRID_BYTES); T::grid(g.data());
            std::vector<float> s(T::NSCF); T::scf(s.data());
            Tables tb;
            PG_CK(cudaMalloc(&tb.grid, T::GRID_BYTES)); PG_CK(cudaMemcpy(tb.grid, g.data(), T::GRID_BYTES, cudaMemcpyHostToDevice));
            PG_CK(cudaMalloc(&tb.scf, T::NSCF * 4)); PG_CK(cudaMemcpy(tb.scf, s.data(), T::NSCF * 4, cudaMemcpyHostToDevice));
            g_tables[tkey(t)] = tb;
            typedef typename NTrait<T>::type TN;
            if (NTrait<T>::key) {
                std::vector<uint8_t> g2(TN::GRID_BYTES); TN::grid(g2.data());
                Tables t2; t2.scf = tb.scf;
                PG_CK(cudaMalloc(&t2.grid, TN::GRID_BYTES)); PG_CK(cudaMemcpy(t2.grid, g2.data(), TN::GRID_BYTES, cudaMemcpyHostToDevice));
                g_tables[tkey(t | NTrait<T>::key)] = t2;
            }
        });
    }
}

bool& qmat_to_host() { static thread_local bool v = false; return v; }
size_t qmat_bytes(uint32_t type, int K, int N) { size_t b = 0; visit(type, [&](auto tr) { typedef decltype(tr) T; b = Layout<T, R>::total_bytes(K / 32, N / R); }); return b; }
QMat qmat_upload(uint32_t type, const uint8_t* src, int K, int N, int nthreads) {
    QMat m; m.type = type; m.K = K; m.N = N;
    if (N % R) throw std::runtime_error("N not a multiple of R");
    const bool ok = visit(type, [&](auto tr) {
        typedef decltype(tr) T;
        if (K % T::BW) throw std::runtime_error("K not a multiple of the block size");
        m.bytes = Layout<T, R>::total_bytes(K / 32, N / R);
        std::vector<uint8_t> dst(m.bytes);
        std::vector<std::thread> th;
        const int per = ((N / R + nthreads - 1) / nthreads) * R;
        for (int i = 0; i < nthreads; i++) {
            const int r0 = i * per, r1 = std::min(N, r0 + per);
            if (r0 >= r1) break;
            th.emplace_back([&, r0, r1] { repack<T, R>(src, K, N, dst.data(), r0, r1); });
        }
        for (auto& t : th) t.join();
        if (qmat_to_host()) {   // layer kept in RAM: the kernels read it over PCIe, each GEMV / dequantization exactly once
            void* h; PG_CK(cudaHostAlloc(&h, m.bytes, cudaHostAllocMapped | cudaHostAllocWriteCombined)); memcpy(h, dst.data(), m.bytes); void* d; PG_CK(cudaHostGetDevicePointer(&d, h, 0)); m.w = (uint8_t*)d;
        } else {
        PG_CK(cudaMalloc(&m.w, m.bytes));
        PG_CK(cudaMemcpy(m.w, dst.data(), m.bytes, cudaMemcpyHostToDevice)); }
    });
    if (!ok) throw std::runtime_error("unsupported type " + std::to_string(type));
    return m;
}

template <class T, int NC, int BT>
static void launch_n(const QMat& m, const __half* xh, const float* xs, const float* asum, float* y, cudaStream_t st, uint32_t tkey_add = 0, int nout = NC) {
    static int grid = 0;
    if (!grid) {
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemvn<T, R, NC, BT>, BT, 0);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = nsm * occ;
    }
    const int need = (m.N / R + BT / 32 - 1) / (BT / 32);
    const Tables& tb = g_tables[tkey(m.type | tkey_add)];
    gemvn<T, R, NC, BT><<<std::min(need, grid), BT, 0, st>>>(m.w, xh, xs, tb.grid, tb.scf, asum, y, m.K, m.N, nout);
}
// many columns (5..16): weights dequantized once into registers, looped over the columns (gemvc)
template <class T, int NC, int BT>
static void launch_c(const QMat& m, const __half* xh, const float* xs, const float* asum, float* y, int ncol, cudaStream_t st, uint32_t tkey_add) {
    static int grid = 0;
    if (!grid) {
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemvc<T, R, NC, BT>, BT, 0);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = nsm * std::max(1, occ);
    }
    const int need = (m.N / R + BT / 32 - 1) / (BT / 32);
    const Tables& tb = g_tables[tkey(m.type | tkey_add)];
    gemvc<T, R, NC, BT><<<std::min(need, grid), BT, 0, st>>>(m.w, xh, xs, tb.grid, tb.scf, asum, y, m.K, m.N, ncol);
}
template <class T, int BT>
static void launch_1(const QMat& m, const __half* xh, const float* xs, const float* asum, float* y, cudaStream_t st, float* y2 = nullptr,
                     const uint8_t* pf = nullptr, int pfb = 0) {
    static int grid = 0;
    if (!grid) {
        int occ = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, gemv1<T, R, BT>, BT, 0);
        cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0);
        grid = nsm * occ;
    }
    const int need = (m.N / R * m.ksplit + BT / 32 - 1) / (BT / 32);
    const Tables& tb = g_tables[tkey(m.type)];
    const int gshare = std::max(1, (int)(grid * m.share + 0.5f));
    gemv1<T, R, BT><<<std::min(need, gshare), BT, 0, st>>>(m.w, xh, xs, tb.grid, tb.scf, asum, y, m.K, m.N, m.ksplit, y2, pf, pfb);
}

void qmat_gemv(const QMat& m, const ActIn& in, float* y, cudaStream_t st, float* y2, const QMat* pfm, int pf_bytes) {
    const uint8_t* pf = pfm ? pfm->w : nullptr;
    const int pfb = pfm ? (int)std::min<size_t>(pfm->bytes, (size_t)pf_bytes) : 0;
    visit(m.type, [&](auto tr) {
        typedef decltype(tr) T;
        const bool e14 = T::ACT_EXP == 14;
        const __half* xh = e14 ? in.xh14 : in.xh0;
        const float* xs = e14 ? in.xs14 : in.xs0;
        const float* as = in.asum;
        constexpr bool big_grid = T::GRID_BYTES > 16384;
        if (in.nc == 1) {
            if constexpr (std::is_same<T, Q80>::value) { if (m.ksplit == 1 && !y2 && !pf) launch_n<T, 1, 128>(m, xh, xs, as, y, st); else launch_1<T, 128>(m, xh, xs, as, y, st, y2, pf, pfb); }
            else if constexpr (big_grid) launch_1<T, 512>(m, xh, xs, as, y, st, y2, pf, pfb);
            else launch_1<T, 128>(m, xh, xs, as, y, st, y2, pf, pfb);
        } else {
            typedef typename NTrait<T>::type TN;
            constexpr uint32_t ka = NTrait<T>::key;
            if (y2 || m.ksplit != 1) throw std::runtime_error("multi-column GEMV: no mirror / split-K");
            // block size per (type, columns, shape), from sweeps on the P100 (half-size TP shapes):
            // 256 threads share the activation staging and the table across 8 warps; 128 gives more independent blocks
            constexpr bool big = TN::GRID_BYTES >= 8192;                                   // IQ2_S, IQ2_XS
            // (re-measured 2026-12-25 on the 39/39-split shapes: IQ4_XS is faster at 128 everywhere, incl. the LM head;
            //  IQ2_XXS / IQ1_S / Q2_0 10-17% faster at 256 on the FFN shapes)
            constexpr bool w256 = std::is_same<T, IQ3XXS>::value || std::is_same<T, IQ2XXS>::value || std::is_same<T, IQ1S2>::value ||
                                  std::is_same<T, Q20>::value;
            constexpr bool k_quant = std::is_same<T, Q3K>::value || std::is_same<T, Q2K>::value;
            const bool small_n = m.N <= 2048;
            const int nc = in.nc;
            bool b256;
            if (nc == 2) b256 = big || (!small_n && !std::is_same<T, IQ3S>::value);
            else b256 = big || (w256 && !small_n) || (std::is_same<T, IQ3S>::value && m.K > 6656);
            (void)k_quant;
            if (nc == 2) { if (b256) launch_n<TN, 2, 256>(m, xh, xs, as, y, st, ka); else launch_n<TN, 2, 128>(m, xh, xs, as, y, st, ka); }
            else if (nc == 3) { if (b256) launch_n<TN, 3, 256>(m, xh, xs, as, y, st, ka); else launch_n<TN, 3, 128>(m, xh, xs, as, y, st, ka); }   // 9-34 % faster than 4 columns with one unused (g1/lab)
            else if (nc <= 4) { if (b256) launch_n<TN, 4, 256>(m, xh, xs, as, y, st, ka); else launch_n<TN, 4, 128>(m, xh, xs, as, y, st, ka); }
            else if (nc == 5) launch_n<TN, 5, 256>(m, xh, xs, as, y, st, ka);   // 256 threads: 128 stage the sums of 4 columns only. Same bits as 1-4 columns, unlike launch_c
            else if (nc == 6) launch_n<TN, 6, 256>(m, xh, xs, as, y, st, ka);
            else {
                // 16 columns per launch where the table leaves room in shared memory, else 8 (IQ2_S, IQ2_XS)
                constexpr bool fit16 = TN::GRID_BYTES + 16 * 2048 + 4 * TN::NSCF + 16 * 32 * 16 <= 48 * 1024;
                constexpr int CW = fit16 ? 16 : 8;
                for (int c0 = 0; c0 < nc; c0 += CW) {
                    const int n = std::min(CW, nc - c0);
                    const __half* xh_c = xh + (size_t)c0 * m.K; const float* xs_c = xs + c0; const float* as_c = as + (size_t)c0 * (m.K / 8);
                    float* y_c = y + (size_t)c0 * m.N;
                    if (n <= 8) launch_c<TN, 8, 128>(m, xh_c, xs_c, as_c, y_c, n, st, ka);
                    else if constexpr (fit16) launch_c<TN, 16, 256>(m, xh_c, xs_c, as_c, y_c, n, st, ka);
                }
            }
        }
    });
}

void qmat_dequant(const QMat& m, __half* W16, cudaStream_t st) {
    visit(m.type, [&](auto tr) {
        typedef decltype(tr) T;
        constexpr int BT = 128;     // + 8 KB row staging: fits next to IQ1's 32 KB table
        static int grid = 0;
        if (!grid) { int occ = 0, nsm = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dequant16<T, R, BT>, BT, 0);
                     cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0); grid = nsm * std::max(1, occ); }
        const Tables& tb = g_tables[tkey(m.type)];
        dequant16<T, R, BT><<<grid, BT, 0, st>>>(m.w, tb.grid, tb.scf, W16, m.K, m.N);
    });
}

void qmat_dequant_t(const QMat& m, __half* W16, cudaStream_t st) {
    if (m.N % 64) { fprintf(stderr, "qmat_dequant_t: N %d is not a multiple of 64\n", m.N); exit(1); }
    visit(m.type, [&](auto tr) {
        typedef decltype(tr) T;
        constexpr int BT = 512;
        static int grid = 0;
        if (!grid) { int occ = 0, nsm = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, dequant16t<T, R, BT>, BT, 0);
                     cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0); grid = nsm * std::max(1, occ); }
        const Tables& tb = g_tables[tkey(m.type)];
        dequant16t<T, R, BT><<<grid, BT, 0, st>>>(m.w, tb.grid, tb.scf, W16, m.K, m.N);
    });
}

ActIn actin_alloc(int K, int ncmax) {
    ActIn a; a.K = K; a.nc = 0;
    PG_CK(cudaMalloc(&a.xh0, (size_t)K * ncmax * 2));  PG_CK(cudaMalloc(&a.xs0, ncmax * 4));
    PG_CK(cudaMalloc(&a.xh14, (size_t)K * ncmax * 2)); PG_CK(cudaMalloc(&a.xs14, ncmax * 4));
    PG_CK(cudaMalloc(&a.asum, (size_t)(K / 8) * ncmax * 4));
    return a;
}

void actin_prep(ActIn& a, const float* x, int nc, bool need0, bool need14, cudaStream_t st) {
    a.nc = nc;
    if (need0) prep_act<<<nc, 1024, 0, st>>>(x, a.xh0, a.xs0, a.K, 0, nullptr);
    if (need14) prep_act<<<nc, 1024, 0, st>>>(x, a.xh14, a.xs14, a.K, 14, a.asum);
}

} // namespace eng
