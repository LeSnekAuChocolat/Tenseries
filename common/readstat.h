/* SPDX-License-Identifier: MPL-2.0 */ // readstat.h - two counters for the log (env PE_LOOKUP_STAT=1), numbers only: no text, no token ids. Scheduler thread only.
// parts: how the tokens that a request has to read are divided by message starts (first number = rest of the message in which reading starts, e.g. the own last answer in its history form; last = the header of the answer to come)
// waited: how much prompt text was read while another request's prompt waited (would reading them in one batch be worth it?)
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
struct ReadStat {
    const bool on = getenv("PE_LOOKUP_STAT") && atoi(getenv("PE_LOOKUP_STAT")); long all = 0, waited = 0;
    template <class P> void parts(int slot, const P& p, int from, int start) const {
        if (!on || start < 0 || from <= 0) return;
        const int n = (int)p.size(); std::string o; int a = from, k = 0;
        for (int i = from + 1; i < n; i++) if (p[i] == start) { if (++k <= 12) o += " " + std::to_string(i - a); a = i; }
        fprintf(stderr, "read: slot %d continues at %d, %d messages start in the new part, tokens per part:%s%s %d\n", slot, from, k, o.c_str(), k > 12 ? " ..." : "", n - a);
    }
    void batch(int tokens, bool other) { all += tokens; if (other) waited += tokens; }
    void done() const { if (on) fprintf(stderr, "read: %ld prompt tokens since the start, %ld of them while another prompt waited\n", all, waited); }
};
