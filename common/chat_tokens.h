/* SPDX-License-Identifier: MPL-2.0 */ // Chat prompt -> tokens, for all servers: the tokens llama-server makes by default (the whole text in one piece), without letting a user forge control tokens.
// The rendered prompt consists of template text and pieces from the user (messages, tool descriptions, tool results). Tokenizing each piece alone keeps a control token written
// by the user plain text, but it also cuts words at every seam, above all inside the JSON of the tools (Muse +6 to +16, Cascade +3 to +20 tokens per tool prompt).
// So: whole text in one piece, unless the text of a control token lies fully or partly in a user's piece; then each piece alone, as before. A control token put together from
// several pieces is found too, because the search runs over the joined text. Only text is searched: images and videos are read once.
#pragma once
#include "chat.h"
#include "llama.h"
#include <algorithm>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>
namespace chat_tokens {
// texts of the tokens that llama.cpp recognizes only with parse_special (llama_vocab::impl::tokenizer_st_partition): attributes CONTROL and UNKNOWN
struct Marks {
    std::unordered_set<std::string> text; std::vector<size_t> len; std::vector<bool> start = std::vector<bool>(65536);   // start: first two bytes
    explicit Marks(const llama_vocab* v) {
        for (llama_token t = 0; t < llama_vocab_n_tokens(v); t++) {
            if (!(llama_vocab_get_attr(v, t) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
            const char* s = llama_vocab_get_text(v, t); if (!s || !*s) continue;
            text.insert(s); len.push_back(std::string_view(s).size()); for (int b = 0; b < 256; b++) if (!s[1] || b == (unsigned char)s[1]) start[(unsigned char)*s << 8 | b] = true;
        }
        std::sort(len.begin(), len.end()); len.erase(std::unique(len.begin(), len.end()), len.end());
    }
    // is there a control token's text in s that covers at least one byte of [a, b)?
    bool touch(const std::string& s, size_t a, size_t b) const {
        if (len.empty()) return false;
        std::string k;
        for (size_t i = a >= len.back() ? a - len.back() + 1 : 0; i < b; i++) {
            if (!start[(unsigned char)s[i] << 8 | (i + 1 < s.size() ? (unsigned char)s[i + 1] : 0)]) continue;
            for (const size_t n : len) { if (i + n > s.size()) break; if (i + n <= a) continue; k.assign(s, i, n); if (text.count(k)) return true; }
        }
        return false;
    }
};
// value for tokenize_chat_prompt's chat_input_special: true = the whole text in one piece
inline bool whole(const llama_vocab* v, const common_chat_prompt& p) {
    static const Marks m(v);   // one vocabulary per program
    const std::string s = p.str(); size_t a = 0;
    for (const auto& x : p.parts) { const size_t b = a + x.text.size(); if (x.is_input() && m.touch(s, a, b)) return false; a = b; }
    return true;
}
}
