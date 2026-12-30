/* SPDX-License-Identifier: MPL-2.0 */ // draft.cuh - guessed tokens checked in the same step as the token before them (included at the end of engine_qwen4.cu). Off unless draft_init was called.
// A guess is one more row of the batch; it writes its recurrent state to a second buffer, so a wrong one leaves nothing behind. Row values = decode_n bit for bit.
#pragma once
#include "dhead.hpp"
namespace pe {
// ---- draft head on the card. x = [stream / rms (4x) ; E(x1) / rms], y = V x, z = rn + rms(rn) U y, score = output rows of the candidates * z
__global__ void d_norm(const float* __restrict__ X, const float* __restrict__ e, const float* __restrict__ rn, float* __restrict__ x, float* __restrict__ g) { __shared__ float red[32]; const int b = blockIdx.x; const float* v = b < HC ? X + b * E : b == HC ? e : rn; float a = 0.f, u[E / 512];
#pragma unroll
    for (int j = 0; j < E / 512; j++) { u[j] = v[threadIdx.x + j * 512]; a += u[j] * u[j]; } const float s = bsum(a, red) / E; if (b > HC) { if (threadIdx.x == 0) *g = sqrtf(s); return; } const float r = rsqrtf(s);
#pragma unroll
    for (int j = 0; j < E / 512; j++) x[b * E + threadIdx.x + j * 512] = u[j] * r; }
__global__ void d_down(const __half* __restrict__ V, const float* __restrict__ x, float* __restrict__ y) { __shared__ float red[32]; const __half2* v = (const __half2*)(V + (size_t)blockIdx.x * 5 * E); float a = 0.f;   // 256 threads, one row
    for (int i = threadIdx.x; i < 5 * E / 2; i += 256) { const float2 w = __half22float2(v[i]), z = ((const float2*)x)[i]; a = fmaf(w.x, z.x, fmaf(w.y, z.y, a)); } a = bsum(a, red); if (threadIdx.x == 0) y[blockIdx.x] = a; }
__global__ void d_up(const __half* __restrict__ U, const float* __restrict__ y, const float* __restrict__ rn, const float* __restrict__ g, int r, float* __restrict__ z) { const int d = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x & 31; float a = 0.f;
    for (int i = l; i < r / 2; i += 32) { const __half2* u = (const __half2*)(U + (size_t)d * r); const float2 w = __half22float2(u[i]), q = ((const float2*)y)[i]; a = fmaf(w.x, q.x, fmaf(w.y, q.y, a)); } a = wsum(a); if (l == 0) z[d] = rn[d] + *g * a; }
template <class T> __global__ void d_cand(const uint8_t* __restrict__ M, const int* __restrict__ id, int n, const float* __restrict__ z, int K, int N, int F, float* __restrict__ out) { typedef Lay<T> L; const int c = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (c >= n) return;
    const int nsb = K >> 5, ng = N / R, G = id[c] / R, rr = id[c] % R, nch = (nsb + 31) >> 5; float a = 0.f;
    for (int ch = 0; ch < nch; ch++) { const int m = ch == nch - 1 ? nsb - ch * 32 : 32; if (lane >= m) continue; Frag<T> f; load<T>(f, M + L::off(G, ch, ng, nsb), lane, m); const float* x = z + (ch * 32 + lane) * 32;
#pragma unroll
        for (int r = 0; r < R; r++) if (r == rr) { const uint32_t e = ebyte<T>(f, r), q = T::HAS_SC ? (f.sc >> (8 * r)) & 0xff : 0; float d[T::ND], fs[T::NSUB], mn = 0.f;
#pragma unroll
            for (int j = 0; j < T::ND; j++) d[j] = __half2float(f.d[r][j]); T::scale(f.w[r], e, q, lane, d, fs, mn); T::prep(f.w[r], e);
#pragma unroll
            for (int h = 0; h < 4; h++) { const uint2 p = T::pair(h, f.w[r], e, nullptr); float v = 0.f;
#pragma unroll
                for (int k = 0; k < 4; k++) v += (float)(int8_t)(p.x >> (8 * k)) * x[8 * h + k] + (float)(int8_t)(p.y >> (8 * k)) * x[8 * h + 4 + k]; a = fmaf(v, fs[h * T::NSUB / 4], a); } } }
    a = wsum(a); if (lane == 0) out[c] = a; }
enum { DLIST = 640 };   // longest list of candidates: 256 of the head's tables, up to 384 from the text
struct Drafter { dhead::Head H; __half *V, *U; float *e, *x, *y, *g, *z, *sc, *h; int *id; std::vector<int> c; std::vector<uint32_t> mark; uint32_t turn = 0; const Model& m;
    static __half* up(const std::vector<float>& v) { std::vector<uint16_t> t(v.size()); for (size_t i = 0; i < v.size(); i++) t[i] = ggml_fp32_to_fp16(v[i]); __half* p = (__half*)dmalloc<uint16_t>(v.size()); CK(cudaMemcpy(p, t.data(), 2 * t.size(), cudaMemcpyHostToDevice)); return p; }
    Drafter(const std::string& d, const std::string& t, int r, const Model& mm) : H(d, r), m(mm) { H.table(t); if (H.nv != m.nvocab) throw std::runtime_error("the head's tables are for another vocabulary"); V = up(H.V); U = up(H.U); e = dmalloc<float>(E + DLIST); id = (int*)(e + E); x = dmalloc<float>(5 * E); y = dmalloc<float>(r); g = dmalloc<float>(1); z = dmalloc<float>(E); sc = dmalloc<float>(DLIST); mark.assign(m.nvocab, 0); CK(cudaMallocHost(&h, (E + 2 * DLIST) * 4)); if (m.out.type != 14 || m.out.F != 1) throw std::runtime_error("output matrix is not plain Q6_K"); }
    // the draft for the token after x1; X: 4 streams before the last norm, rn: result_norm, both on the card
    int draft(const float* X, const float* rn, int x1, float* margin, const int* more = nullptr, int n_more = 0) { H.cand(x1, c); if (n_more > 0) { if (!++turn) { std::fill(mark.begin(), mark.end(), 0u); turn = 1; } for (int t : c) mark[t] = turn; for (int j = 0; j < n_more && (int)c.size() < DLIST; j++) if (more[j] >= 0 && more[j] < (int)mark.size() && mark[more[j]] != turn) mark[more[j]] = turn, c.push_back(more[j]); }
        const uint16_t* w = m.emb + (size_t)x1 * E; for (int i = 0; i < E; i++) { const uint32_t v = (uint32_t)w[i] << 16; memcpy(h + i, &v, 4); } const int n = c.size(); memcpy(h + E, c.data(), n * 4); CK(cudaMemcpyAsync(e, h, (E + n) * 4, cudaMemcpyHostToDevice, st));
        d_norm<<<6, 512, 0, st>>>(X, e, rn, x, g); d_down<<<H.r, 256, 0, st>>>(V, x, y); d_up<<<E / 4, 128, 0, st>>>(U, y, rn, g, H.r, z); d_cand<Q6K><<<(n + 3) / 4, 128, 0, st>>>(m.out.w, id, n, z, m.out.K, m.out.N, m.out.F, sc);
        float* o = h + E + DLIST; CK(cudaMemcpyAsync(o, sc, n * 4, cudaMemcpyDeviceToHost, st)); CK(cudaStreamSynchronize(st)); int b = -1; float v1 = -1e30f, v2 = -1e30f; for (int i = 0; i < n; i++) if (o[i] > v1) { v2 = v1; v1 = o[i]; b = i; } else if (o[i] > v2) v2 = o[i]; *margin = v1 - v2; return b < 0 ? -1 : c[b]; } };
static Alt A; static bool g_draft = false; static int g_nalt = 2; static std::unique_ptr<Drafter> DH;   // g_dx, g_dr: streams and result_norm of the rows of the last step
bool draft_init(const char* dir, int rank) try { if (A.S[0].empty()) { const char* v = getenv("PE_DRAFT_MAX"); g_nalt = std::min(3, std::max(1, v ? atoi(v) : 3)); A = new_alt(M, g_nalt); } if (dir && *dir && rank <= 0) { const size_t n = dhead::Safe(std::string(dir) + "/head.safetensors").d.size() / 2, k = 6 * (size_t)E; rank = n / k; if (rank < 2 || rank > 1024 || n - rank * k > k / 2) throw std::runtime_error("rank of the head"); }   // U [E][rank], V [rank][5 E], 2 bytes each
    if (dir && *dir) DH.reset(new Drafter(dir, dir, rank, M)); g_draft = true; size_t fr, tot; cudaMemGetInfo(&fr, &tot); fprintf(stderr, "engine: drafts on (%s), card free %.2f GB\n", DH ? "head and lookup" : "lookup", fr / 1e9); return true; } catch (const std::exception& e) { fprintf(stderr, "engine: drafts off: %s\n", e.what()); return false; }
int draft_max() { return g_nalt; }
bool draft_head() { return (bool)DH; }
int draft_next(int row, int x1, float* margin, const int* more, int n_more) { return DH->draft(g_dx + (size_t)row * HD, g_dr + (size_t)row * E, x1, margin, more, n_more); }
void decode_drafts(int nP, const int* sl, const int* t, const int* pos_in, int nD, const int* par, const int* dt, float* v, int* i) {
    if (nP == 1 && !nD) { decode_topk(1, sl, t, pos_in, v, i); g_dx = W.X; g_dr = W.mix; return; }
    Slot* sp[4]; int pos[4], pr[4] = {}, root[4]; const int nc = nP + nD; for (int c = 0; c < nc; c++) { const int b = c < nP ? c : par[c - nP]; root[c] = c < nP ? c : root[b]; const int s = sl[root[c]]; auto& k = TK[s]; pos[c] = k.size(); if (c < nP && pos[c] != pos_in[c]) { fprintf(stderr, "decode: slot %d is at %d, not %d\n", s, pos[c], pos_in[c]); abort(); }
        k.push_back(c < nP ? t[c] : dt[c - nP]); rope_text(S[s], 1); sp[c] = &S[s]; if (c >= nP) pr[c] = par[c - nP]; if (g_cold) host_embed(M, k, pos[c], nullptr); host_embed(M, k, pos[c], he + (size_t)c * 2 * E); }
    CK(cudaMemcpyAsync(Pb.emb, he, (size_t)nc * 2 * E * 4, cudaMemcpyHostToDevice, st)); if (nc == 2) decode_d<2>(M, Pb, W, sp, pos, nP, pr, A, st); else if (nc == 3) decode_d<3>(M, Pb, W, sp, pos, nP, pr, A, st); else decode_d<4>(M, Pb, W, sp, pos, nP, pr, A, st); top(nc, v, i); g_dx = A.X; g_dr = Pb.mix; }
void draft_settle(int k, int s, bool ok) { if (ok) { const int p = A.pos[k]; const size_t RW = QKV + ZD; for (int l = 0; l < M.nl; l++) { SLayer& y = S[s].L[l]; if (A.S[k][l]) { std::swap(A.S[k][l], y.S); std::swap(A.pend[k][l], y.pend); if (A.depth[k] > 1) CK(cudaMemcpyAsync(y.hist + (size_t)(p & 3) * RW, A.hist[k][l], RW * 4, cudaMemcpyDeviceToDevice, st)); }
            else if (A.side[k]) CK(cudaMemcpyAsync(y.c.ik + (size_t)(p % KPOOL) * IDIM, A.ik[k][l] + (size_t)(p % KPOOL) * IDIM, IDIM * 4, cudaMemcpyDeviceToDevice, st)); } } else { TK[s].pop_back(); if (!S[s].rp.empty()) S[s].rp.pop_back(); } }
}
