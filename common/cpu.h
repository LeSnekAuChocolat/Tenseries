/* SPDX-License-Identifier: MPL-2.0 */ // cpu.h - core placement. The scheduler thread spins on the GPU (100% of one core); everything else is light.
//   PE_CPU_MAIN=19      core(s) reserved for the scheduler thread
//   PE_CPU_REST=0-17    cores for all other threads (HTTP, loading, image encoding, snapshots, driver threads)
// Unset or invalid: nothing is pinned. A new thread inherits its creator's cores, so main() calls rest() first, and
// every thread started BY the scheduler has to call rest() itself (else it shares the spinning core).
#pragma once
#include <pthread.h>
#include <sched.h>
#include <cstdio>
#include <cstdlib>
namespace cpu {
inline bool parse(const char* v, cpu_set_t& s) {     // "3", "0-7,12"
    CPU_ZERO(&s); if (!v || !*v) return false;
    for (const char* p = v;;) { char* e; const long a = strtol(p, &e, 10); if (e == p || a < 0) return false; long b = a;
        if (*e == '-') { p = e + 1; b = strtol(p, &e, 10); if (e == p || b < a) return false; }
        if (b >= CPU_SETSIZE) return false;
        for (long i = a; i <= b; i++) CPU_SET(i, &s);
        if (!*e) return true; if (*e != ',') return false; p = e + 1; } }
inline void apply(const char* env) { cpu_set_t s; const char* v = getenv(env); if (!v || !*v) return;
    if (!parse(v, s) || pthread_setaffinity_np(pthread_self(), sizeof s, &s)) fprintf(stderr, "%s=%s ignored (not a usable core list)\n", env, v); }
inline void main_thread() { apply("PE_CPU_MAIN"); }
inline void rest() { apply("PE_CPU_REST"); }
}
