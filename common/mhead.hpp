/* SPDX-License-Identifier: MPL-2.0 */ // mhead.hpp - trained draft head for Muse: files (head.safetensors, successors.bin, fallback.bin) and the formula on the processor (reference for the cards)
// x = [h / rms(h) ; e / rms(e)], c = U (V x), z = h / rms(h) + c, n = z / sqrt(mean z^2 + 1e-5) * output_norm, score = output.weight[candidate] * n. h: last layer's residual stream before the final norm, e: embedding of the token just chosen
#pragma once
#include "dhead.hpp"
namespace mhead {
struct Head : dhead::Head { static int rank_of(const std::string& dir, int d) { const size_t n = dhead::Safe(dir + "/head.safetensors").d.size() / 2, k = 3 * (size_t)d; const int r = n / k; if (r < 2 || r > 1024 || r % 64 || n - r * k > k / 2) throw std::runtime_error("rank of the head"); return r; }
    static dhead::Head make(const std::string& dir, int d) { return dhead::Head(dir, rank_of(dir, d), d, 1); }
    Head(const std::string& dir, int d) : dhead::Head(make(dir, d)) { table(dir); }
    void n_of(const float* h, const float* e, const float* wn, float* o) const { std::vector<double> x(2 * D), y(r); auto q = [&](const float* v) { double s = 0; for (int i = 0; i < D; i++) s += (double)v[i] * v[i]; return 1 / std::sqrt(s / D); }; const double a = q(h), b = q(e);
        for (int i = 0; i < D; i++) { x[i] = h[i] * a; x[D + i] = e[i] * b; } for (int j = 0; j < r; j++) for (int i = 0; i < 2 * D; i++) y[j] += V[(size_t)j * 2 * D + i] * x[i];
        double s = 0; std::vector<double> z(D); for (int i = 0; i < D; i++) { z[i] = x[i]; for (int j = 0; j < r; j++) z[i] += U[(size_t)i * r + j] * y[j]; s += z[i] * z[i]; } s = 1 / std::sqrt(s / D + 1e-5); for (int i = 0; i < D; i++) o[i] = z[i] * s * wn[i]; } };
}
