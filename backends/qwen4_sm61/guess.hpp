/* SPDX-License-Identifier: MPL-2.0 */ // guess.hpp - which tokens to guess and how many (scheduler side of the drafts)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "ggml.h"
#include "engine_api.h"
#include "../../common/lookup.h"
// time of a step with 1 to 4 rows, one row = 1: 10.65 / 14.2 / 17.9 / 21.0 ms (P6000, one conversation with guesses; same/q5)
static const double* row_table() { static const double c[4] = {1, 1.33, 1.68, 1.97}; return c; }
// Step times as they are now: starts with the engine's table and learns only from two steps in a row with different numbers of rows, so that a change of the general speed (long context, K/V in RAM, heat, another agent) is not taken for the price of a row.
// d: log of the time with one row more, by number of rows; what was not seen for long goes back to the table. c: the times, one-row step = 1; lv: ms, for the log
struct StepCost { double c[4] = {}, d[3], lv = 0, last = 0; int lr = 0; bool seen[4] = {};   // the first step of a row count also builds its graph: not counted
    const double* get() { if (!c[0]) { const double* t = row_table(); c[0] = 1; for (int i = 0; i < 3; i++) { d[i] = std::log(t[i + 1] / t[i]); c[i + 1] = t[i + 1] / t[0]; } } return c; }
    void add(int rows, double ms) { if (rows < 1 || rows > 4 || !(ms > 0)) return; const int r = rows - 1; if (!seen[r]) { seen[r] = true; lr = 0; return; } get(); lv += (lv > 0 ? .1 : 1) * (ms / c[r] - lv);
        const int a = lr ? std::min(r, lr - 1) : r, b = lr ? std::max(r, lr - 1) : r; const double e = a < b ? std::min(.3, std::max(-.3, std::log(ms / last * c[lr - 1] / c[r]))) * (r > lr - 1 ? 1 : -1) / (b - a) : 0; const double* t = row_table();
        for (int i = 0; i < 3; i++) { d[i] += i >= a && i < b ? .1 * e : .001 * (std::log(t[i + 1] / t[i]) - d[i]); d[i] = std::max(d[i], .02); c[i + 1] = c[i] * std::exp(d[i]); } lr = rows; last = ms; } };
static StepCost g_cost;   // scheduler thread only
// Guessed tokens (env PE_DRAFT=1: from the text so far; with PE_DRAFT_DIR also from a trained head). The token is always chosen as without them; a guess only saves the next step if it is
// the same token, so the answers keep their distribution. Rates: how often guesses of this kind were right in this answer, also those that were not used
// How often the head is right by its margin (class k: at least cut[k - 1]): start values of every answer, or those of margins.txt in the head's folder (5 rising margins, 6 rates)
struct HeadRate { double cut[5] = {.6, 1, 1.4, 2.4, 4}, p[6] = {.35, .45, .5, .6, .75, .88}; int cls(float m) const { int c = 0; while (c < 5 && m >= cut[c]) c++; return c; }
    bool read(const std::string& f) { FILE* h = fopen(f.c_str(), "r"); if (!h) return false; double v[11]; int n = 0; while (n < 11 && fscanf(h, "%lf", v + n) == 1) n++; fclose(h); if (n < 11) return false; for (int i = 0; i < 11; i++) if (!(v[i] >= 0) || (i > 0 && i < 5 && v[i] <= v[i - 1]) || (i > 4 && v[i] > 1)) return false; std::copy(v, v + 5, cut); std::copy(v + 5, v + 11, p); return true; } };
static HeadRate g_hrate;
// Further candidates from the text for the head (file context.txt in its folder: window, most): the latest distinct tokens of the last `window` positions, the token just chosen included, latest first; the reader leaves out those of the head's own list
struct ContextList { int window = 0, most = 0; std::vector<int> out; std::vector<uint32_t> mark; uint32_t turn = 0;
    bool read(const std::string& f) { FILE* h = fopen(f.c_str(), "r"); if (!h) return false; int w = 0, m = 0; const bool ok = fscanf(h, "%d %d", &w, &m) == 2 && w > 0 && m > 0 && m <= 384; fclose(h); if (ok) window = w, most = m; else fprintf(stderr, "draft head: %s not usable (wanted: window and number of tokens, at most 384), guesses only from the head's own list\n", f.c_str()); return ok; }
    void fill(const std::vector<int>& t) { out.clear(); if (!most) return; if (!++turn) { std::fill(mark.begin(), mark.end(), 0u); turn = 1; }
        for (int i = (int)t.size() - 1, e = std::max(0, (int)t.size() - window); i >= e && (int)out.size() < most; i--) { const int x = t[i]; if (x < 0) continue; if (x >= (int)mark.size()) mark.resize(x + 1 + x / 4, 0u); if (mark[x] != turn) mark[x] = turn, out.push_back(x); } } };   // x < 0: picture or video
static ContextList g_context;   // scheduler thread only
static bool g_drafts = false; static int64_t g_guess_us = 0;   // time spent on finding guesses, counted as writing time
static float g_draft_min = 0.f;   // env PE_DRAFT_MIN: guesses less sure than this are never checked
struct Guess { Lookup L; double pl[6], ph[6]; int tok[2], cls[2]; long n = 0, used = 0, right = 0;
    void start() { L.clear(); const double a[6] = {0, .4, .5, .6, .75, .85}; std::copy(a, a + 6, pl); es = hs = 0; idle = 0; std::fill(cn, cn + 6, 0.); std::fill(ch, ch + 6, 0.); rate(); tok[0] = tok[1] = -1; n = used = right = 0; }
    // The head's rates: start rate x how good the head is on this text (hs of es expected hits, starts a little careful), then the class's own count. Learned from every guess of the head, also those that were not checked;
    // so a language the head knows badly is noticed after some tokens, not class by class
    double es, hs, cn[6], ch[6]; int idle;
    void rate() { const double f = (.8 * 3 + hs) / (3 + es); for (int i = 0; i < 6; i++) ph[i] = std::min(.99, (20 * std::min(1., f * g_hrate.p[i]) + ch[i]) / (20 + cn[i])); }
    void judge(bool ok) { const int c = cls[1]; es = .99 * es + g_hrate.p[c]; hs = .99 * hs + ok; cn[c] = .99 * cn[c] + 1; ch[c] = .99 * ch[c] + ok; rate(); }
    void seen(int x) { if (tok[0] >= 0) { double& p = pl[cls[0]]; p += 0.08 * ((tok[0] == x) - p); } if (tok[1] >= 0) judge(tok[1] == x); tok[0] = tok[1] = -1; L.push(x); n++; }
    int more[3], mcls[3], nmore = 0;   // what followed the found place: guesses 1, 2, 3 of the lookup
    void look() { int len; const int at = L.find(&len); nmore = 0; tok[0] = -1; if (at < 0 || L.t[at] < 0) return; tok[0] = L.t[at]; cls[0] = LookupStat::cls(len);
        for (int k = 0; k < 3 && at + k < (int)L.t.size() && L.t[at + k] >= 0; k++) { more[k] = L.t[at + k]; mcls[k] = LookupStat::cls(std::min(32, len + k)); nmore++; } }
    // nc: conversations writing. The head is not asked when no further row fits into a step, nor while the guess from the text is over 80 % sure, and only every 8th time while none of its guesses can pay
    void next(int row, int x, int nc) { const int64_t t0 = ggml_time_us(); look(); const double* c = g_cost.get(); if (nc < 4 && pe::draft_head() && !(tok[0] >= 0 && pl[cls[0]] > .8) && (*std::max_element(ph, ph + 6) > 1.01 * nc * c[nc] / c[nc - 1] - nc || ++idle % 8 == 0)) { float m; g_context.fill(L.t); tok[1] = pe::draft_next(row, x, &m, g_context.out.data(), (int)g_context.out.size()); cls[1] = g_hrate.cls(m); } g_guess_us += ggml_time_us() - t0; }
    // up to 3 guesses in a row: g[], and the chance p[] that all up to this one are right. Only the lookup gives more than one
    int chain(int* g, double* p) const { const double a = tok[0] >= 0 ? pl[cls[0]] : 0, b = tok[1] >= 0 ? ph[cls[1]] : 0; if (tok[0] < 0 && tok[1] < 0) return 0; if (b > a) { g[0] = tok[1]; p[0] = b; if (tok[0] != tok[1]) return 1; } else { g[0] = tok[0]; p[0] = a; }
        for (int k = 1; k < nmore; k++) { g[k] = more[k]; p[k] = p[k - 1] * pl[mcls[k]]; } return std::max(1, nmore); } };

// Which guesses pay for their rows? The likeliest first, as many as give the most tokens per time. Result: guesses sorted by depth; par: the row before each, own: its agent
template <class Room> static int plan_guesses(int nc, const Guess* const* gs, const int* room, Room ensure, int* par, int* dt, int* own) {
    int g[4][3], n[4], u[4] = {}, last[4], pi[3], np = 0, bn = 0, want[4] = {}, nd = 0; double p[4][3], sum = 0, bv = 0; const int lim = std::min(4 - nc, pe::draft_max());
    for (int i = 0; i < nc; i++) { last[i] = i; n[i] = std::min(gs[i]->chain(g[i], p[i]), room[i]); if (n[i] > 0 && p[i][0] < g_draft_min) n[i] = 0; }
    const double* cost = g_cost.get(); bv = 1.01 * nc / cost[nc - 1];   // tokens per time without guesses; with them it has to be at least 1 % more
    while (np < lim) { int b = -1; for (int i = 0; i < nc; i++) if (u[i] < n[i] && (b < 0 || p[i][u[i]] > p[b][u[b]])) b = i; if (b < 0) break; sum += p[b][u[b]++]; pi[np++] = b; const double v = (nc + sum) / cost[nc + np - 1]; if (v > bv) { bv = v; bn = np; } }
    for (int k = 0; k < bn; k++) want[pi[k]]++; for (int i = 0; i < nc; i++) while (want[i] && !ensure(i, want[i])) want[i]--;
    for (int d = 0; d < 3; d++) for (int i = 0; i < nc; i++) if (d < want[i]) { par[nd] = last[i]; last[i] = nc + nd; own[nd] = i; dt[nd++] = g[i][d]; } return nd; }
