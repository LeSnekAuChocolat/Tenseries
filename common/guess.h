/* SPDX-License-Identifier: MPL-2.0 */ // guess.h - guessed tokens from the text so far (Muse servers, env PE_DRAFT=1): which tokens to guess and how many. A step checks them in further rows of the same conversation.
// The token is always chosen as without guesses; a guess only saves the next step if it is the same token, so the answers do not change.
#pragma once
#include <algorithm>
#include "engine_api.h"
#include "lookup.h"
struct Guess { Lookup L; double pl[6]; int g[3], cls[3], n = 0; long used = 0, right = 0, tokens = 0;   // pl: how often a guess after a match of this length was right in this answer, also those that were not checked
    template <class P> void start(const P& p, int np) { const double a[6] = {0, .4, .5, .6, .75, .85}; std::copy(a, a + 6, pl); L.clear(); for (int i = 0; i < np; i++) L.push(p[i]); n = 0; used = right = tokens = 0; }
    void seen(int x) { if (n) pl[cls[0]] += .08 * ((g[0] == x) - pl[cls[0]]); L.push(x); tokens++; look(); }   // x was really written: learn, then look for what may follow
    void look() { int len; const int at = L.find(&len); n = 0; if (at < 0) return; for (int k = 0; k < 3 && at + k < (int)L.t.size() && L.t[at + k] >= 0; k++) { g[k] = L.t[at + k]; cls[k] = LookupStat::cls(std::min(32, len + k)); n++; } } };
// the engines split long attention differently from these positions on. A guess must not take a step over such a border, else its values are rounded differently than without guesses
inline int guess_border(int maxpos) { for (int e : {8192, 65536}) if (maxpos < e) return e - 1; return 1 << 30; }   // last position before the next border
// time of a step with 1 to 4 rows, one row = 1; a saved token is worth 0.9 of a one-row step
static const double* row_costs() { static const double c[4] = {1, 1.26, 1.53, 1.85}; return pe::row_cost ? pe::row_cost() : c; }
// most: rows a step can have, at most 4. Which guesses pay for their rows? The likeliest first, as many as save more time than they cost. Sorted by depth; own: the agent of each. room[i]: most guesses for agent i; ensure(i, k): is there K/V memory for k guesses?
template <class Room> static int plan_guesses(int nc, int most, const Guess* const* gs, const int* room, Room ensure, int* dt, int* own) {
    const double* cost = row_costs(); int u[4] = {}, pick[3], np = 0, bn = 0, want[4] = {}, nd = 0; double ch[4], sum = 0, bv = 0; for (int i = 0; i < nc; i++) ch[i] = 1;
    while (np < most - nc) { int b = -1; double bp = 0; for (int i = 0; i < nc; i++) if (u[i] < std::min(gs[i]->n, room[i])) { const double p = ch[i] * gs[i]->pl[gs[i]->cls[u[i]]]; if (p > bp) { bp = p; b = i; } }
        if (b < 0) break; ch[b] = bp; u[b]++; sum += bp; pick[np++] = b; const double v = .9 * sum - (cost[nc + np - 1] - cost[nc - 1]); if (v > bv) { bv = v; bn = np; } }
    for (int k = 0; k < bn; k++) want[pick[k]]++;
    for (int i = 0; i < nc; i++) while (want[i] && !ensure(i, want[i])) want[i]--;
    for (int d = 0; d < 3; d++) for (int i = 0; i < nc; i++) if (d < want[i]) { own[nd] = i; dt[nd++] = gs[i]->g[d]; }
    return nd; }
