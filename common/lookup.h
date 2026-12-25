/* SPDX-License-Identifier: MPL-2.0 */ // lookup.h - what followed the longest earlier match of the last tokens in the same conversation? A guess for the next tokens that costs no model run.
// Shadow (env PE_LOOKUP_STAT=1): only counts how often such guesses would have been right. Numbers in the log at the end of a request, no text, no tokens; nothing is changed.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unordered_map>
#include <vector>
struct Lookup {
    std::vector<int> t, prev;                       // tokens; prev[i] = earlier place with the same three tokens before it, -1 = none
    std::unordered_map<uint64_t, int> last;         // three tokens -> latest index of what followed them
    static uint64_t key(int a, int b, int c) { return ((uint64_t)(uint32_t)a * 0x9E3779B97F4A7C15ull ^ (uint32_t)b) * 0xC2B2AE3D27D4EB4Full ^ (uint32_t)c; }
    void clear() { t.clear(); prev.clear(); last.clear(); }
    void push(int x) {
        const int i = (int)t.size(); t.push_back(x); prev.push_back(-1);
        if (i >= 3) { auto r = last.try_emplace(key(t[i - 3], t[i - 2], t[i - 1]), i); if (!r.second) { prev[i] = r.first->second; r.first->second = i; } }
    }
    // index of the guess for the next token, -1 = none; *len = tokens that match before it (up to 32)
    int find(int* len) const {
        const int n = (int)t.size(); int best = -1; *len = 0; if (n < 3) return -1;
        auto it = last.find(key(t[n - 3], t[n - 2], t[n - 1])); if (it == last.end()) return -1;
        for (int p = it->second, k = 0; p >= 0 && k < 16 && *len < 32; p = prev[p], k++) { int m = 0; while (m < 32 && p - 1 - m >= 0 && t[p - 1 - m] == t[n - 1 - m]) m++; if (m >= 3 && m > *len) { *len = m; best = p; } }
        return best;
    }
};
struct LookupStat {
    static int cls(int len) { return len < 3 ? 0 : len == 3 ? 1 : len < 6 ? 2 : len < 9 ? 3 : len < 20 ? 4 : 5; }
    Lookup L; long n[6] = {}, right[6] = {}, steps[5] = {}, tokens = 0;     // steps[c] = virtual steps with c columns
    int guess[3], ng = 0, at = 0; bool open = false;                                          // guesses of the running virtual step
    void feed(int x) {                                                     // x was really written
        int len; const int p = L.find(&len), c = cls(p < 0 ? 0 : len); n[c]++; right[c] += p >= 0 && L.t[p] == x; tokens++;
        if (!open) { open = true; ng = at = 0; if (p >= 0) for (const int d = len < 6 ? 1 : 3; ng < d && p + ng < (int)L.t.size(); ng++) guess[ng] = L.t[p + ng]; steps[1 + ng]++; }
        if (at < ng && guess[at] == x) at++; else open = false;            // a step gives the right guesses and one more token
        L.push(x);
    }
};
