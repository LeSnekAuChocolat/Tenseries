/* SPDX-License-Identifier: MPL-2.0 */ // dhead.hpp: reader of a trained draft head folder (head.safetensors, successors.bin, fallback.bin) and its formulas on the processor (reference for the card version)
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
namespace dhead {
inline std::vector<uint8_t> slurp(const std::string& p) { std::ifstream f(p, std::ios::binary); if (!f) throw std::runtime_error("cannot read " + p); return {std::istreambuf_iterator<char>(f), {}}; }
inline float half(uint16_t h) { const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023; const float v = e == 0 ? std::ldexp((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp((float)(m | 1024), (int)e - 25); return s ? -v : v; }
struct Safe { std::vector<uint8_t> d; std::string js; size_t base = 0;
    explicit Safe(const std::string& p) : d(slurp(p)) { uint64_t n; if (d.size() < 8) throw std::runtime_error("short file " + p); memcpy(&n, d.data(), 8); if (n > d.size() - 8) throw std::runtime_error("bad header in " + p); js.assign((char*)d.data() + 8, n); base = 8 + n; }
    const uint8_t* get(const std::string& name, const char* type, size_t bytes) const {   // the header is written by the safetensors library: "name":{"dtype":"F16","shape":[..],"data_offsets":[a,b]}
        const size_t k = js.find("\"" + name + "\":{"); if (k == std::string::npos) throw std::runtime_error("no tensor " + name); const std::string o = js.substr(k, js.find('}', k) - k); if (o.find(std::string("\"") + type + "\"") == std::string::npos) throw std::runtime_error("type of " + name);
        const size_t q = o.find("data_offsets\":["); size_t a, b; if (q == std::string::npos || sscanf(o.c_str() + q + 15, "%zu,%zu", &a, &b) != 2 || b < a || b - a != bytes || b > d.size() - base) throw std::runtime_error("size of " + name); return d.data() + base + a; } };
struct Head { int D, S, r, nv = 0, K = 256; std::vector<float> U, V; std::vector<uint32_t> off, ent, fb;   // U [D][r], V [r][(S + 1) * D]
    Head(const std::string& dir, int rank, int d = 2048, int streams = 4) : D(d), S(streams), r(rank) { Safe s(dir + "/head.safetensors"); auto rd = [&](const char* n, size_t c, std::vector<float>& o) { const uint8_t* p = s.get(n, "F16", 2 * c); o.resize(c); for (size_t i = 0; i < c; i++) { uint16_t h; memcpy(&h, p + 2 * i, 2); o[i] = half(h); } };
        rd("U", (size_t)D * r, U); rd("V", (size_t)r * (S + 1) * D, V); }
    void table(const std::string& dir) { auto b = slurp(dir + "/successors.bin"), f = slurp(dir + "/fallback.bin"); uint32_t h[4]; if (b.size() < 16) throw std::runtime_error("short successors.bin"); memcpy(h, b.data(), 16);
        if (h[0] != 0x31435553u || b.size() != 16 + 4 * ((size_t)h[1] + 1) + 8 * (size_t)h[2]) throw std::runtime_error("bad successors.bin"); nv = h[1]; off.resize(nv + 1); ent.resize(2 * (size_t)h[2]); memcpy(off.data(), b.data() + 16, 4 * off.size()); memcpy(ent.data(), b.data() + 16 + 4 * off.size(), 4 * ent.size());
        fb.resize(f.size() / 4); memcpy(fb.data(), f.data(), 4 * fb.size()); for (int i = 0; i < nv; i++) if (off[i] > off[i + 1] || off[i + 1] > h[2]) throw std::runtime_error("bad offsets"); for (size_t i = 0; i < ent.size(); i += 2) if (ent[i] >= (uint32_t)nv) throw std::runtime_error("bad token"); for (uint32_t t : fb) if (t >= (uint32_t)nv) throw std::runtime_error("bad fallback token"); }
    void cand(int x, std::vector<int>& c) const { c.clear(); for (uint32_t i = off[x]; i < off[x + 1] && (int)c.size() < K; i++) c.push_back(ent[2 * i]); const size_t n = c.size(); for (size_t i = 0; i < fb.size() && (int)c.size() < K; i++) { bool in = false; for (size_t j = 0; j < n && !in; j++) in = c[j] == (int)fb[i]; if (!in) c.push_back(fb[i]); } }
    void z(const float* h, const float* rn, const float* e, float* o) const { std::vector<float> x((S + 1) * D), y(r); auto rms = [&](const float* v) { double s = 0; for (int i = 0; i < D; i++) s += (double)v[i] * v[i]; return std::sqrt(s / D); };
        for (int k = 0; k <= S; k++) { const float* v = k < S ? h + k * D : e; const double q = 1 / rms(v); for (int i = 0; i < D; i++) x[k * D + i] = v[i] * q; }
        for (int j = 0; j < r; j++) { double s = 0; for (size_t i = 0; i < x.size(); i++) s += (double)V[j * x.size() + i] * x[i]; y[j] = s; } const double g = rms(rn);
        for (int i = 0; i < D; i++) { double s = 0; for (int j = 0; j < r; j++) s += (double)U[(size_t)i * r + j] * y[j]; o[i] = rn[i] + g * s; } } };
}
