/* SPDX-License-Identifier: MPL-2.0 */ // live.h - numbers for the monitor page: work counters (tokens and the time the card spent on them) and one entry per busy slot.
// Reported in /health. Read-only: nothing here influences scheduling.
#pragma once
#include <atomic>
#include <cstdint>
namespace live {
inline std::atomic<int64_t> pf_tok{0}, pf_us{0}, dec_tok{0}, dec_us{0};
inline void prefill(int64_t tok, int64_t us) { pf_tok += tok; pf_us += us; }
inline void decode(int64_t tok, int64_t us) { dec_tok += tok; dec_us += us; }
// J = json. Call with the lock that guards the slots held. s: r (request), done, gen, cache, reused, t_admit, t_gen
template <class J, class S> J slot(int id, const S& s, int64_t now) {
    const int64_t n = (int64_t)s.r->prompt.size();
    return J{ {"id", id}, {"state", s.gen ? "generating" : "prompt"}, {"prompt_tokens", n}, {"prompt_done", s.gen ? n : (int64_t)s.done}, {"prompt_cached", s.reused},
              {"prompt_s", ((s.gen ? s.t_gen : now) - s.t_admit) * 1e-6}, {"generated", s.gen ? (int64_t)s.cache.size() - n + 1 : 0}, {"generate_s", s.gen ? (now - s.t_gen) * 1e-6 : 0.0} };
}
template <class J> J counters() { return J{ {"prefill_tokens", pf_tok.load()}, {"prefill_us", pf_us.load()}, {"decode_tokens", dec_tok.load()}, {"decode_us", dec_us.load()} }; }
}
