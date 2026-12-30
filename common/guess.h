/* SPDX-License-Identifier: MPL-2.0 */ // guess.h - guessed tokens from the text so far (Muse servers, env PE_DRAFT=1): which tokens to guess and how many. A step checks them in further rows of the same conversation.
// The token is always chosen as without guesses; a guess only saves the next step if it is the same token, so the answers do not change.
#pragma once
#include <algorithm>
#include <cmath>
#include "engine_api.h"
#include "lookup.h"
#include <cstdio>
#include <string>
// How often the trained head is right by its margin (class k: at least cut[k - 1]). Start values, or those of the head's file margins.txt (5 margins, then 6 rates); kept over the answers and learned from every guess, also those that were not checked
struct HeadRate { double cut[5] = {.6, 1, 1.4, 2.4, 4}, p[6] = {.35, .45, .5, .6, .75, .88}; int cls(float m) const { int c = 0; while (c < 5 && m >= cut[c]) c++; return c; }
    bool read(const std::string& f) { FILE* h = fopen(f.c_str(), "r"); if (!h) return false; double v[11]; int n = 0; while (n < 11 && fscanf(h, "%lf", v + n) == 1) n++; fclose(h); if (n < 11) return false; for (int i = 0; i < 11; i++) if (!(v[i] >= 0) || (i > 0 && i < 5 && v[i] <= v[i - 1]) || (i > 4 && v[i] > 1)) return false; std::copy(v, v + 5, cut); std::copy(v + 5, v + 11, p); return true; } };
static HeadRate g_hrate;   // scheduler thread only
// time of a step with 1 to 4 rows, one row = 1
enum { MAXROW = 6 };   // most rows of a step in any engine; rows_max(): in this one
inline int rows_max() { static const int r = std::min<int>(MAXROW, pe::max_rows ? pe::max_rows() : std::min(4, pe::max_slots())); return r; }
static const double* row_table() { static const double c[MAXROW] = {1, 1.26, 1.53, 1.85, 2.2, 2.6}; return pe::row_cost ? pe::row_cost() : c; }
// Step times as they are now: starts with the engine's table and learns only from two steps in a row with different numbers of rows, so that a change of the general speed (long context, K/V in RAM, heat, another agent) is not taken for the price of a row.
// d: log of the time with one row more, by number of rows; what was not seen for long goes back to the table. c: the times, one-row step = 1; lv: ms, for the log
struct StepCost { double c[MAXROW] = {}, d[MAXROW - 1] = {}, lv = 0, last = 0; int lr = 0; bool seen[MAXROW] = {};   // the first step of a row count also builds its graph: not counted
    const double* get() { if (!c[0]) { const double* t = row_table(); c[0] = 1; for (int i = 0; i + 1 < rows_max(); i++) { d[i] = std::log(t[i + 1] / t[i]); c[i + 1] = t[i + 1] / t[0]; } } return c; }
    void add(int rows, double ms) { if (rows < 1 || rows > rows_max() || !(ms > 0)) return; const int r = rows - 1; if (!seen[r]) { seen[r] = true; lr = 0; return; } get(); lv += (lv > 0 ? .1 : 1) * (ms / c[r] - lv);
        const int a = lr ? std::min(r, lr - 1) : r, b = lr ? std::max(r, lr - 1) : r; const double e = a < b ? std::min(.3, std::max(-.3, std::log(ms / last * c[lr - 1] / c[r]))) * (r > lr - 1 ? 1 : -1) / (b - a) : 0; const double* t = row_table();
        for (int i = 0; i + 1 < rows_max(); i++) { d[i] += i >= a && i < b ? .1 * e : .001 * (std::log(t[i + 1] / t[i]) - d[i]); d[i] = std::max(d[i], .02); c[i + 1] = c[i] * std::exp(d[i]); } lr = rows; last = ms; } };
static StepCost g_cost;   // scheduler thread only
static const double* row_costs() { return g_cost.get(); }
// chance from which one more row pays with nc agents
inline double guess_limit(int nc) { const double* c = row_costs(); return nc < 1 || nc >= rows_max() ? 1 : 1.01 * nc * c[nc] / c[nc - 1] - nc; }
// Candidates from the text for a head that was trained with them (file context.txt in its folder: window, most): the latest distinct tokens of the last `window` positions, the token just chosen included, latest first. The reader leaves out those that the head's own list has. Scheduler thread only
struct ContextList { int window = 0, most = 0; std::vector<int> out; std::vector<uint32_t> mark; uint32_t turn = 0;
    bool read(const std::string& f) { FILE* h = fopen(f.c_str(), "r"); if (!h) return false; int w = 0, m = 0; const bool ok = fscanf(h, "%d %d", &w, &m) == 2 && w > 0 && m > 0 && m <= 384; fclose(h); if (ok) window = w, most = m; else fprintf(stderr, "draft head: %s not usable (wanted: window and number of tokens, at most 384), guesses only from the head's own list\n", f.c_str()); return ok; }
    void fill(const std::vector<int>& t) { out.clear(); if (!most) return; if (!++turn) { std::fill(mark.begin(), mark.end(), 0u); turn = 1; }
        for (int i = (int)t.size() - 1, e = std::max(0, (int)t.size() - window); i >= e && (int)out.size() < most; i--) { const int x = t[i]; if (x < 0) continue; if (x >= (int)mark.size()) mark.resize(x + 1 + x / 4, 0u); if (mark[x] != turn) mark[x] = turn, out.push_back(x); } } };   // x < 0: picture or video
static ContextList g_context;
struct Guess { Lookup L; double pl[6], ph[6]; int g[3], cls[3], n = 0, hd = -1, hc = 0;   // hd: guess of the trained head, hc: class of its margin
    long band[6][4] = {};   // by class of the margin: guesses of the head, right; of these checked, right
    long used = 0, right = 0, tokens = 0;   // pl: how often a guess after a match of this length was right in this answer, also those that were not checked
    template <class P> void start(const P& p, int np) { const double a[6] = {0, .4, .5, .6, .75, .85}; std::copy(a, a + 6, pl); std::copy(g_hrate.p, g_hrate.p + 6, ph); hd = -1; L.clear(); for (int i = 0; i < np; i++) L.push(p[i]); n = 0; used = right = tokens = 0; std::fill(gain, gain + 4, .1); idle = 0; std::fill(&band[0][0], &band[0][0] + 24, 0L); }
    void seen(int x) { if (hd >= 0) { band[hc][0]++; band[hc][1] += hd == x; ph[hc] += .08 * ((hd == x) - ph[hc]); g_hrate.p[hc] += .01 * ((hd == x) - g_hrate.p[hc]); } hd = -1; if (n) pl[cls[0]] += .08 * ((g[0] == x) - pl[cls[0]]); L.push(x); tokens++; look(); }   // x was really written: learn, then look for what may follow
    void head(int row, int x, int nc) { hd = -1;   // x, just written, was chosen from this row of the last step
         const double a = n ? pl[cls[0]] : 0; if (a > .8) return; const int w = std::min(4, std::max(1, nc)) - 1;   // silent while the text guess is sure, and while it brings less than its own time (then only every 8th token, to notice when that changes)
        const double* c = row_costs(); if (gain[w] < .008 * c[0] * (w + 1) / c[w] && ++idle % 8) return;
        g_context.fill(L.t); float m; hd = pe::draft_next(row, x, &m, g_context.out.data(), (int)g_context.out.size()); if (hd < 0) return; hc = g_hrate.cls(m); gain[w] += .06 * (std::max(0., ph[hc] - std::max(a, guess_limit(nc))) - gain[w]); }
    double gain[4] = {.1, .1, .1, .1}; int idle = 0;   // by number of agents: mean chance above what a row needs
    int chain(int* t, double* p) const { const double a = n ? pl[cls[0]] : 0, b = hd >= 0 ? ph[hc] : 0; if (!n && hd < 0) return 0; if (b > a) { t[0] = hd; p[0] = b; if (!n || g[0] != hd) return 1; } else { t[0] = g[0]; p[0] = a; }   // up to 3 guesses in a row, p: chance that all up to this one are right
        for (int k = 1; k < n; k++) { t[k] = g[k]; p[k] = p[k - 1] * pl[cls[k]]; } return n; }
    void look() { int len; const int at = L.find(&len); n = 0; if (at < 0) return; for (int k = 0; k < 3 && at + k < (int)L.t.size() && L.t[at + k] >= 0; k++) { g[k] = L.t[at + k]; cls[k] = LookupStat::cls(std::min(32, len + k)); n++; } } };
// nc: agents, at most 4. most: rows a step can have, at most MAXROW. Which guesses pay for their rows? The likeliest first, as many as give the most tokens per time, at least 1 % more than without: with more agents a step already brings more tokens, so a guess must be surer. Sorted by depth; own: the agent of each. room[i]: most guesses for agent i; ensure(i, k): is there K/V memory for k guesses?
template <class Room> static int plan_guesses(int nc, int most, const Guess* const* gs, const int* room, Room ensure, int* dt, int* own) {
    const double* cost = row_costs(); int g[4][3], n[4], u[4] = {}, pick[MAXROW], np = 0, bn = 0, want[4] = {}, nd = 0; double ch[4][3], sum = 0, bv = 1.01 * nc / cost[nc - 1]; for (int i = 0; i < nc; i++) n[i] = gs[i]->chain(g[i], ch[i]);
    while (np < most - nc) { int b = -1; double bp = 0; for (int i = 0; i < nc; i++) if (u[i] < std::min(n[i], room[i])) { const double p = ch[i][u[i]]; if (p > bp) { bp = p; b = i; } }
        if (b < 0) break; u[b]++; sum += bp; pick[np++] = b; const double v = (nc + sum) / cost[nc + np - 1]; if (v > bv) { bv = v; bn = np; } }
    for (int k = 0; k < bn; k++) want[pick[k]]++;
    for (int i = 0; i < nc; i++) while (want[i] && !ensure(i, want[i])) want[i]--;
    for (int d = 0; d < 3; d++) for (int i = 0; i < nc; i++) if (d < want[i]) { own[nd] = i; dt[nd++] = g[i][d]; }
    return nd; }
