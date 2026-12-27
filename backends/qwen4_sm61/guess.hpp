/* SPDX-License-Identifier: MPL-2.0 */ // guess.hpp - which tokens to guess and how many (scheduler side of the drafts)
#pragma once
#include <algorithm>
#include <cstdint>
#include "ggml.h"
#include "engine_api.h"
#include "../../common/lookup.h"
// Guessed tokens (env PE_DRAFT=1: from the text so far; with PE_DRAFT_DIR also from a trained head). The token is always chosen as without them; a guess only saves the next step if it is
// the same token, so the answers keep their distribution. Rates: how often guesses of this kind were right in this answer, also those that were not used
static bool g_drafts = false; static int64_t g_guess_us = 0;   // time spent on finding guesses, counted as writing time
static float g_draft_min = 0.46f;   // a guess costs 0.44 of the time it can save (measured, 1 to 3 agents)
struct Guess { Lookup L; double pl[6], ph[6]; int tok[2], cls[2]; long n = 0, used = 0, right = 0;
    void start() { L.clear(); const double a[6] = {0, .4, .5, .6, .75, .85}, b[6] = {.35, .45, .5, .6, .75, .88}; std::copy(a, a + 6, pl); std::copy(b, b + 6, ph); tok[0] = tok[1] = -1; n = used = right = 0; }
    void seen(int x) { for (int k = 0; k < 2; k++) if (tok[k] >= 0) { double& p = (k ? ph : pl)[cls[k]]; p += 0.08 * ((tok[k] == x) - p); } tok[0] = tok[1] = -1; L.push(x); n++; }
    int more[3], mcls[3], nmore = 0;   // what followed the found place: guesses 1, 2, 3 of the lookup
    void look() { int len; const int at = L.find(&len); nmore = 0; tok[0] = -1; if (at < 0 || L.t[at] < 0) return; tok[0] = L.t[at]; cls[0] = LookupStat::cls(len);
        for (int k = 0; k < 3 && at + k < (int)L.t.size() && L.t[at + k] >= 0; k++) { more[k] = L.t[at + k]; mcls[k] = LookupStat::cls(std::min(32, len + k)); nmore++; } }
    void next(int row, int x) { const int64_t t0 = ggml_time_us(); look(); if (pe::draft_head()) { float m; tok[1] = pe::draft_next(row, x, &m); cls[1] = (m >= .6f) + (m >= 1.f) + (m >= 1.4f) + (m >= 2.4f) + (m >= 4.f); } g_guess_us += ggml_time_us() - t0; }
    // up to 3 guesses in a row: g[], and the chance p[] that all up to this one are right. Only the lookup gives more than one
    int chain(int* g, double* p) const { const double a = tok[0] >= 0 ? pl[cls[0]] : 0, b = tok[1] >= 0 ? ph[cls[1]] : 0; if (tok[0] < 0 && tok[1] < 0) return 0; if (b > a) { g[0] = tok[1]; p[0] = b; if (tok[0] != tok[1]) return 1; } else { g[0] = tok[0]; p[0] = a; }
        for (int k = 1; k < nmore; k++) { g[k] = more[k]; p[k] = p[k - 1] * pl[mcls[k]]; } return std::max(1, nmore); } };

// Which guesses pay for their rows? The likeliest first, as many as save more time than they cost. Result: guesses sorted by depth; par: the row before each, own: its agent
static const double g_row_ms[4] = {10.6, 15.4, 18.7, 21.4};   // ms per step for 1 to 4 rows (P6000, measured)
template <class Room> static int plan_guesses(int nc, const Guess* const* gs, const int* room, Room ensure, int* par, int* dt, int* own) {
    int g[4][3], n[4], u[4] = {}, last[4], pi[3], np = 0, bn = 0, want[4] = {}, nd = 0; double p[4][3], sum = 0, bv = 0; const int lim = std::min(4 - nc, pe::draft_max());
    for (int i = 0; i < nc; i++) { last[i] = i; n[i] = std::min(gs[i]->chain(g[i], p[i]), room[i]); if (n[i] > 0 && p[i][0] < g_draft_min) n[i] = 0; }
    while (np < lim) { int b = -1; for (int i = 0; i < nc; i++) if (u[i] < n[i] && (b < 0 || p[i][u[i]] > p[b][u[b]])) b = i; if (b < 0) break; sum += p[b][u[b]++]; pi[np++] = b; const double v = sum * 9.5 - (g_row_ms[nc + np - 1] - g_row_ms[nc - 1]); if (v > bv) { bv = v; bn = np; } }   // 9.5 ms: worth of a saved token
    for (int k = 0; k < bn; k++) want[pi[k]]++; for (int i = 0; i < nc; i++) while (want[i] && !ensure(i, want[i])) want[i]--;
    for (int d = 0; d < 3; d++) for (int i = 0; i < nc; i++) if (d < want[i]) { par[nd] = last[i]; last[i] = nc + nd; own[nd] = i; dt[nd++] = g[i][d]; } return nd; }
