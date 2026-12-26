/* SPDX-License-Identifier: MPL-2.0 */ #include <numeric>
// server.cpp - HTTP server of tenseries for Qwen4 on one P6000. Derived from common/server.cpp (Muse):
// the request and response side is llama-server's own code; only the scheduler and the load reporting differ.
// Slots have a fixed context each. The model has recurrent state, so a cached prompt can continue only from its live end or from a
// snapshot; snapshots are taken at chat message borders (after the system prompt, before the last message header) and every 16K tokens.
// A prefix may come from any slot, also a busy one: agents with the same system prompt share it.
// usage: qe-server MODEL [PORT=18095] [KV_POOL_TOKENS=614400, shared by all slots] [SLOTS=4]; env PE_SLOT_CTX (most tokens of one slot; default the whole pool), PE_NGRAM (n-gram GGUF), PE_API_KEY, PE_MODEL_NAME (comma list: aliases)
#include "../../common/video.h"
#include "../../common/lookup.h"
#include "engine_api.h"
#include "../../common/cpu.h"
#include "../../common/live.h"
#include "server-common.h"
#include "server-task.h"
#include "server-chat.h"
#include "server-schema.h"
#include "reasoning-budget.h"
#include "sampling.h"
#include "cpp-httplib/httplib.h"
#include "gguf.h"
#include "../../common/readstat.h"
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct Request {
    server_tokens prompt; int np = 0;   // np: its length; the scheduler replaces prompt once it is read, so other threads use np
    std::shared_ptr<video::Hold> media;  // memory of its video frames
    task_params params;                 // sampling, n_predict, stop words, stream, response type
    std::atomic<bool> cancel{false};
    // scheduler -> handler
    std::mutex mu; std::condition_variable cv;
    std::vector<llama_token> toks;     // generated tokens (appended by the scheduler)
    bool done = false; bool limit = false; std::string error;
    server_slot_stats stats;
    int slot = -1; bool waited = false;   // waited: logged that it waits for KV memory
};

static const llama_vocab* g_vocab = nullptr;
static mtmd_context* g_mctx = nullptr;
static std::mutex g_mu;
static std::condition_variable g_cv;
static std::deque<std::shared_ptr<Request>> g_queue;
static std::string g_model_name = "qwen4-35b-a3b";
static common_params g_params;                 // llama-server defaults (sampling etc.)
static std::vector<llama_logit_bias> g_bias_eog;

// sampling over the engine's exact top-K candidates, llama.cpp order: penalties -> top-k -> top-p -> min-p -> temperature
static llama_token sample_cand(std::vector<float> v, const int* t, int n, const common_params_sampling& sp,
                               const std::vector<llama_token>& hist, std::mt19937& rng) {
    if (sp.penalty_present != 0.f || sp.penalty_freq != 0.f || sp.penalty_repeat != 1.f) {
        const int last_n = sp.penalty_last_n < 0 ? (int)hist.size() : sp.penalty_last_n;
        const int from = std::max(0, (int)hist.size() - last_n);
        for (int i = 0; i < n; i++) {
            int cnt = 0; for (int j = from; j < (int)hist.size(); j++) cnt += hist[j] == t[i];
            if (!cnt) continue;
            if (sp.penalty_repeat != 1.f) v[i] = v[i] > 0 ? v[i] / sp.penalty_repeat : v[i] * sp.penalty_repeat;
            v[i] -= cnt * sp.penalty_freq + sp.penalty_present;
        }
    }
    for (const auto& lb : sp.logit_bias) for (int i = 0; i < n; i++) if (t[i] == lb.token) v[i] += lb.bias;
    std::vector<int> o(n); for (int i = 0; i < n; i++) o[i] = i;
    std::sort(o.begin(), o.end(), [&](int a, int b) { return v[a] > v[b]; });
    if (sp.temp <= 0.f) return t[o[0]];
    int k = sp.top_k > 0 ? std::min(sp.top_k, n) : n;
    std::vector<double> p(k); double sum = 0;
    for (int i = 0; i < k; i++) { p[i] = std::exp((double)v[o[i]] - v[o[0]]); sum += p[i]; }
    if (sp.top_p < 1.f) { double cum = 0; for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= sp.top_p) { k = i + 1; break; } } }
    if (sp.min_p > 0.f) { int m = 1; while (m < k && p[m] >= sp.min_p * p[0]) m++; k = m; }
    std::vector<double> w(k);
    for (int i = 0; i < k; i++) w[i] = std::exp(((double)v[o[i]] - v[o[0]]) / sp.temp);
    std::discrete_distribution<int> dist(w.begin(), w.end());
    return (llama_token)t[o[dist(rng)]];
}

// Requests with a grammar, a JSON schema, forced or offered tools, or a reasoning budget: llama.cpp's own sampler stack, as in common/server.cpp (Muse).
// common_sampler is opaque: its leading members are mirrored here (same pinned llama.cpp build). All other requests use sample_cand.
struct cs_prefix { common_params_sampling params; llama_sampler* grmr; llama_sampler* rbudget; llama_sampler* chain; };
static const llama_model* g_vm = nullptr;
static bool constrained(const common_params_sampling& sp) { return !sp.grammar.empty() || sp.reasoning_budget_tokens >= 0; }
static bool grammar_applies(common_sampler* gs) {
    auto* p = (cs_prefix*)gs;
    if (!p->grmr) return false;
    if (!p->rbudget) return true;
    if (p->params.grammar_lazy) { const auto st = common_reasoning_budget_get_state(p->rbudget); return st == REASONING_BUDGET_IDLE || st == REASONING_BUDGET_DONE; }
    return true;
}
// row: where the engine left this sequence's full logits (fallback when the grammar rejects every candidate)
static llama_token sample_gs(common_sampler* gs, const float* v, const int* t, int n, int row) {
    auto* p = (cs_prefix*)gs;
    std::vector<llama_token_data> cur(n);
    auto fill = [&] { cur.resize(n); for (int i = 0; i < n; i++) cur[i] = llama_token_data{t[i], v[i], 0.f}; };
    fill();
    llama_token_data_array cp{cur.data(), cur.size(), -1, false};
    if (p->rbudget) llama_sampler_apply(p->rbudget, &cp);
    llama_sampler_apply(p->chain, &cp);
    llama_token id = cp.data[cp.selected].id;
    if (!grammar_applies(gs)) return id;
    {   // grammar check of the sampled token (rejection sampling, as llama-server)
        llama_token_data one{id, 1.f, 0.f}; llama_token_data_array oa{&one, 1, -1, false};
        llama_sampler_apply(p->grmr, &oa);
        if (oa.data[0].logit != -INFINITY) return id;
    }
    fill();
    cp = llama_token_data_array{cur.data(), cur.size(), -1, false};
    if (p->rbudget) llama_sampler_apply(p->rbudget, &cp);
    llama_sampler_apply(p->grmr, &cp);
    bool any = false; for (size_t i = 0; i < cp.size; i++) any |= cp.data[i].logit != -INFINITY;
    if (!any) {                    // no allowed token among the candidates: full vocabulary
        const int V = pe::n_vocab();
        std::vector<float> lg(V); pe::fetch_logits(row, lg.data());
        cur.resize(V); for (int i = 0; i < V; i++) cur[i] = llama_token_data{i, lg[i], 0.f};
        cp = llama_token_data_array{cur.data(), cur.size(), -1, false};
        if (p->rbudget) llama_sampler_apply(p->rbudget, &cp);
        llama_sampler_apply(p->grmr, &cp);
    }
    llama_sampler_apply(p->chain, &cp);
    return cp.data[cp.selected].id;
}

// ---------------------------------------------------------------- scheduler
// Guessed tokens (env PE_DRAFT=1: from the text so far; with PE_DRAFT_DIR also from a trained head). The token is always chosen as without them; a guess only saves the next step if it is
// the same token, so the answers keep their distribution. Rates: how often guesses of this kind were right in this answer, also those that were not used
static bool g_drafts = false; static int64_t g_guess_us = 0;   // time spent on finding guesses, counted as writing time
static float g_draft_min = 0.46f;   // a guess costs 0.44 of the time it can save (measured, 1 to 3 agents)
struct Guess { Lookup L; double pl[6], ph[6]; int tok[2], cls[2]; long n = 0, used = 0, right = 0;
    void start() { L.clear(); const double a[6] = {0, .4, .5, .6, .75, .85}, b[6] = {.35, .45, .5, .6, .75, .88}; std::copy(a, a + 6, pl); std::copy(b, b + 6, ph); tok[0] = tok[1] = -1; n = used = right = 0; }
    void seen(int x) { for (int k = 0; k < 2; k++) if (tok[k] >= 0) { double& p = (k ? ph : pl)[cls[k]]; p += 0.08 * ((tok[k] == x) - p); } tok[0] = tok[1] = -1; L.push(x); n++; }
    void next(int row, int x) { const int64_t t0 = ggml_time_us(); struct T { int64_t t; ~T() { g_guess_us += ggml_time_us() - t; } } tm{t0}; int len; const int at = L.find(&len); if (at >= 0) { tok[0] = L.t[at]; cls[0] = LookupStat::cls(len); if (tok[0] < 0) tok[0] = -1; }
        if (pe::draft_head()) { float m; tok[1] = pe::draft_next(row, x, &m); cls[1] = (m >= .6f) + (m >= 1.f) + (m >= 1.4f) + (m >= 2.4f) + (m >= 4.f); } }
    int best(double* p) const { const double a = tok[0] >= 0 ? pl[cls[0]] : 0, b = tok[1] >= 0 ? ph[cls[1]] : 0; *p = std::max(a, b); return a >= b ? tok[0] : tok[1]; } };

struct Slot {
    Guess guess;
    std::shared_ptr<Request> r;
    server_tokens cache;          // tokens whose K/V are in this slot (prompt + generated, without the last sampled token)
    std::vector<int> marks;        // prompt positions where a snapshot is taken (ascending)
    int done = 0;                 // prefill progress (prompt tokens processed)
    bool gen = false;             // generating (prefill finished)
    llama_token last = 0;
    std::mt19937 rng;
    common_sampler* gs = nullptr; // set for constrained requests
    int64_t last_use = 0;
    int np = 0;                   // length of the latest prompt
    bool look = false;            // look once more what the others have read, before the next batch
    bool alone = false;           // no room for a copy: reads its prompt itself, without waiting for a partner
    int reused = 0; int64_t t_admit = 0, t_gen = 0;   // for the monitor (live.h)
};
static std::mutex g_slots_mu;     // guards the /slots view
static std::vector<Slot>* g_slots = nullptr;

static void kv_rank(const Slot& s, int rank) { pe::kv_use((int)(&s - g_slots->data()), rank); }   // how hot the slot is: 0 idle, 1 reading its prompt, 2 writing
static void finish(Slot& s, bool limit) {
    kv_rank(s, 0); auto& r = *s.r;
    if (g_drafts && s.gen) fprintf(stderr, "drafts: %ld tokens, %ld guesses checked, %ld right\n", s.guess.n, s.guess.used, s.guess.right);
    { std::lock_guard<std::mutex> lk(r.mu); r.limit = limit; r.done = true; if (s.gen) r.stats.update_gen_last(); }
    r.cv.notify_all();
    if (s.gs) { common_sampler_free(s.gs); s.gs = nullptr; }
    std::lock_guard<std::mutex> lk(g_slots_mu);
    s.r.reset(); s.gen = false; s.last_use = ggml_time_us();
}
static void push_tok(Slot& s, llama_token t) {
    { std::lock_guard<std::mutex> lk(s.r->mu); s.r->toks.push_back(t); s.r->stats.n_gen = s.r->toks.size(); }
    s.r->cv.notify_all();
}

// samples the next token of a constrained request; false: no token satisfies the grammar any more, the request was ended with an error
// Forced tool call: llama.cpp's grammar allows free text before the call, so a model that has said all it wants would ramble on, because it may not end.
// When its best token is the end of the answer and the grammar forbids that, the call is started for it.
static llama_token g_tool_call = -1;           // "<tool_call>", if it is one token
static bool start_call(common_sampler* gs, const float* v, const int* t, int n) {
    auto* p = (cs_prefix*)gs; if (g_tool_call < 0 || !p->grmr || p->params.grammar_lazy || p->params.grammar.type != COMMON_GRAMMAR_TYPE_TOOL_CALLS) return false;
    int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i;
    if (!llama_vocab_is_eog(g_vocab, t[b])) return false;
    auto ok = [&](llama_token x) { llama_token_data one{x, 1.f, 0.f}; llama_token_data_array a{&one, 1, -1, false}; llama_sampler_apply(p->grmr, &a); return a.data[0].logit != -INFINITY; };
    return !ok(t[b]) && ok(g_tool_call);
}
static bool next_gs(Slot& s, const float* v, const int* t, int n, int row) {
    try { s.last = start_call(s.gs, v, t, n) ? g_tool_call : sample_gs(s.gs, v, t, n, row); common_sampler_accept(s.gs, s.last, true); return true; }
    catch (const std::exception& e) { fprintf(stderr, "grammar: %s\n", e.what()); { std::lock_guard<std::mutex> lk(s.r->mu); s.r->error = "the answer cannot continue within the requested format"; } finish(s, false); return false; }
}

static std::atomic<float> g_tps{1300.f};           // measured prefill speed
static ReadStat g_read;
static llama_token g_im_start = -1, g_system = -1;   // g_system: the role name "system", if it is one token

// Agents with the same start. JOIN: fewer common tokens than this are not worth a wait or a copy
enum { JOIN = 1024 };
static int common_part(const server_tokens& a, const server_tokens& b) {   // never ends inside an image; the last token of b is always left to read
    int c = std::min((int)a.get_common_prefix(b), (int)b.size() - 1);
    while (c > 0 && b[c] == LLAMA_TOKEN_NULL && b[c - 1] == LLAMA_TOKEN_NULL) c--;
    return std::max(c, 0);
}
static void add_mark(Slot& s, int m) { auto i = std::lower_bound(s.marks.begin(), s.marks.end(), m); if (i == s.marks.end() || *i != m) s.marks.insert(i, m); }

// Encoded images and groups of video frames, newest last (512 MB, but at least the last 16). One encoding at a time, on its own thread
struct Images {
    struct Item { std::string id; std::vector<float> emb; double ms = 0; std::atomic<bool> ready{false}; };
    std::vector<std::shared_ptr<Item>> v; std::thread th; std::shared_ptr<Item> cur; const Request* who = nullptr;
    // the finished item, or nullptr while it is being encoded or waits for its turn. r keeps the chunk alive
    std::shared_ptr<Item> get(std::shared_ptr<Request> r, const mtmd_input_chunk* ch) {
        const std::string id = std::string(mtmd_input_chunk_get_id(ch)) + "/" + std::to_string(mtmd_input_chunk_get_n_tokens(ch));
        if (cur && cur->ready) { th.join(); cur.reset(); }
        for (size_t i = 0; i < v.size(); i++) if (v[i]->id == id) { auto x = v[i]; if (!x->ready) return nullptr; v.erase(v.begin() + i); v.push_back(x); return x; }
        if (cur) return nullptr;
        auto x = std::make_shared<Item>(); x->id = id; v.push_back(x); cur = x; who = r.get();
        size_t b = 0; for (auto& i : v) if (i->ready) b += i->emb.size() * 4; while (v.size() > 16 && b > (512u << 20)) { if (v[0]->ready) b -= v[0]->emb.size() * 4; v.erase(v.begin()); }   // videos have many
        th = std::thread([x, r, ch] { cpu::rest(); const int64_t t0 = ggml_time_us(); if (mtmd_encode_chunk(g_mctx, ch) == 0) { const float* e = mtmd_get_output_embd(g_mctx); x->emb.assign(e, e + (size_t)mtmd_input_chunk_get_n_tokens(ch) * pe::n_embd()); }
            x->ms = (ggml_time_us() - t0) * 1e-3; x->ready = true; });
        return nullptr;
    }
    void leave(const Request* r) { if (cur && who == r) { th.join(); cur.reset(); } }   // before the pixels of r go: its last picture may still be in work if r took over another slot's text
    void drop(const std::shared_ptr<Item>& x) { v.erase(std::remove(v.begin(), v.end(), x), v.end()); }
};

// room in the KV pool for ntok tokens in slot c: idle slots give up memory, least recently used first, cut back to a restore point where possible
static bool ensure_kv(std::vector<Slot>& slots, int c, int ntok, int keep = -1) {
    while (!pe::kv_ensure(c, ntok)) {
        int v = -1; for (int i = 0; i < (int)slots.size(); i++) if (i != c && i != keep && !slots[i].r && slots[i].cache.size() > 0 && (v < 0 || slots[i].last_use < slots[v].last_use)) v = i;
        if (v < 0) return false;
        const int before = (int)slots[v].cache.size(), left = pe::kv_evict(v, std::max(1, pe::kv_missing(c, ntok)));
        fprintf(stderr, "KV pool: idle slot %d cut from %d to %d tokens\n", v, before, left);
        std::lock_guard<std::mutex> lk(g_slots_mu); slots[v].cache.keep_first(left);
    }
    return true;
}
// tokens kept in reserve per running request for what it will write; more is taken from the pool as needed
static const int KV_RESERVE = getenv("PE_KV_RESERVE") ? atoi(getenv("PE_KV_RESERVE")) : 4096;
// before a prompt is read (on): take over what another slot has meanwhile read of the same text, if that is further
static void join(std::vector<Slot>& slots, int c) {
    Slot& s = slots[c]; auto& P = s.r->prompt; const int n = (int)P.size(); int src = -1, pos = s.done + JOIN - 1;
    for (int i = 0; i < (int)slots.size(); i++) if (i != c && (int)slots[i].cache.size() > pos) {
        const int u = pe::resume_pos(i, common_part(slots[i].cache, P), (int)slots[i].cache.size()); if (u > pos) { pos = u; src = i; } }
    if (src < 0) return;
    if (!ensure_kv(slots, c, pos, src)) { s.alone = true; fprintf(stderr, "slot %d: no room to take over %d tokens from slot %d, reads on at %d\n", c, pos, src, s.done); return; }
    pe::resume(c, src, pos); pe::snapshot(c);
    server_tokens keep = g_mctx ? video::slim(P, pos) : P.clone(); keep.keep_first(pos);
    { std::lock_guard<std::mutex> lk(s.r->mu); s.r->stats.n_prompt_cached = pos; s.r->stats.n_prompt_processed = n - pos; }
    { std::lock_guard<std::mutex> lk(g_slots_mu); s.cache = std::move(keep); s.done = s.reused = pos; }
    fprintf(stderr, "slot %d: took over %d tokens from slot %d\n", c, pos, src);
}
static int kv_claim(size_t n) { return pe::kv_need(std::min((int)n + 1 + KV_RESERVE, pe::n_ctx())); }

static void scheduler() {
    Images images;
    const int S = pe::max_slots(), PB = pe::prefill_batch(), NCTX = pe::n_ctx(), NK = pe::topk_count();
    // while others generate: smaller prompt batches, then decoding for DEC_SHARE of the time the batch took
    const int PB_SHARED = getenv("PE_SHARED_BATCH") ? atoi(getenv("PE_SHARED_BATCH")) : 2048;
    const double DEC_SHARE = getenv("PE_DECODE_SHARE") ? atof(getenv("PE_DECODE_SHARE")) : 0.35;
    std::vector<Slot> slots(S);
    for (auto& s : slots) s.cache = server_tokens(llama_tokens{}, g_mctx != nullptr);
    { std::lock_guard<std::mutex> lk(g_slots_mu); g_slots = &slots; }
    std::vector<float> cv((size_t)4 * NK); std::vector<int> ct((size_t)4 * NK);
    int rr = 0; double dec_budget = 0;
    std::vector<std::vector<int>> same(S, std::vector<int>(S, 0));   // common start of the prompts that two slots are working on
    for (;;) {
        for (;;) {   // admit queued requests into free slots
            int nfree = 0; for (auto& s : slots) nfree += !s.r;
            std::shared_ptr<Request> r;
            {
                std::unique_lock<std::mutex> lk(g_mu);
                if (g_queue.empty() && nfree == S) g_cv.wait(lk, [] { return !g_queue.empty(); });
                if (g_queue.empty() || nfree == 0) break;
                r = g_queue.front();
                if (nfree < S && !r->cancel && (int)r->prompt.size() + 1 < NCTX) {   // wait while the running requests need the pool for themselves
                    int claim = kv_claim(r->prompt.size()); for (auto& s : slots) if (s.r) claim += kv_claim(std::max(s.cache.size(), s.r->prompt.size()));
                    if (claim > pe::kv_chunks()) { if (!r->waited) { r->waited = true; fprintf(stderr, "KV pool: a request of %zu tokens waits for running ones to finish\n", r->prompt.size()); } break; }
                }
                g_queue.pop_front();
            }
            const int n = (int)r->prompt.size();
            if (r->cancel) { std::lock_guard<std::mutex> lk(r->mu); r->done = true; r->cv.notify_all(); continue; }
            if (n > 0 && r->prompt[n - 1] == LLAMA_TOKEN_NULL) { std::lock_guard<std::mutex> lk(r->mu); r->error = "a prompt cannot end with an image"; r->done = true; r->cv.notify_all(); continue; }
            if (n == 0 || n + 1 >= NCTX) {
                std::lock_guard<std::mutex> lk(r->mu);
                r->error = "the request exceeds the available context size (" + std::to_string(n) + " prompt tokens, context " + std::to_string(NCTX) + " per slot)";
                r->done = true; r->cv.notify_all(); continue;
            }
            // longest reusable prefix over all slots; a free slot is preferred as its source (no copy)
            int src = -1, pos = 0, part = 0, com = 0;   // part: where it parts from the most similar conversation, com: from the source
            for (int c = 0; c < S; c++) {
                const int len = (int)slots[c].cache.size(); if (!len) continue;
                const int cp = common_part(slots[c].cache, r->prompt), u = pe::resume_pos(c, cp, len); part = std::max(part, cp);
                if (u > pos || (u == pos && u > 0 && slots[src].r && !slots[c].r)) { pos = u; src = c; com = cp; }
            }
            int dst = -1;   // least recently used free slot (empty ones have last_use 0) ...
            for (int c = 0; c < S; c++) if (!slots[c].r && (dst < 0 || slots[c].last_use < slots[dst].last_use)) dst = c;
            if (src >= 0 && !slots[src].r) {   // ... or the source itself, if the request goes on with its conversation or little of it is lost
                const int L = (int)slots[src].cache.size(), np = std::min(slots[src].np, L); const bool empty = slots[dst].cache.size() == 0;
                if (com >= np - 8 || (pos * 2 >= np && (empty ? L - pos <= 256 : np - pos <= JOIN))) dst = src;
            }
            if (!pos) src = dst;
            pe::kv_use(dst, 1);
            if (dst != src) {   // a copy: the slot's old content goes first, then other idle slots; without room for a copy an idle source is used itself
                pe::resume(dst, dst, 0); { std::lock_guard<std::mutex> lk(g_slots_mu); slots[dst].cache.clear(); }
                if (!ensure_kv(slots, dst, pos, src)) { if (!slots[src].r) dst = src; else { src = dst; pos = 0; } pe::kv_use(dst, 1); }
            }
            r->stats.n_prompt_cached = pos; r->stats.n_prompt_processed = n - pos; r->stats.update_prompt_start();
            pe::resume(dst, src, pos);
            if (pos >= 256) pe::snapshot(dst);   // restore point where this turn starts: the next request may change everything after it (edited or retried message)
            Slot& s = slots[dst];
            server_tokens keep = g_mctx ? video::slim(r->prompt, pos) : r->prompt.clone(); keep.keep_first(pos);
            s.marks.clear();
            int first = -1, last = -1, seen = 0, sys = -1;   // sys: end of the system messages (Qwen4's template puts a short one of its own before the client's)
            for (int i = 0; i < n; i++) if (r->prompt[i] == g_im_start) { if (++seen == 2) first = i; last = i; if (seen > 1 && sys < 0 && (i + 1 >= n || r->prompt[i + 1] != g_system)) sys = i; }
            for (int m = 16384; m < n; m += 16384) { int q = m; while (q > 0 && r->prompt[q] == LLAMA_TOKEN_NULL && r->prompt[q - 1] == LLAMA_TOKEN_NULL) q--; if (q > pos) s.marks.push_back(q); }   // never inside an image
            if (first >= 256 && (sys == first || sys >= first + JOIN)) s.marks.push_back(first);
            if (sys >= 256) s.marks.push_back(sys);
            if (part > pos + JOIN && std::none_of(s.marks.begin(), s.marks.end(), [&](int m) { return m <= part && m > part - 256; })) s.marks.push_back(part);   // the next agent with this start finds it
            if (last > 0) s.marks.push_back(last);
            if (!seen && n - pos >= 1024 && r->prompt[n - 32] != LLAMA_TOKEN_NULL && r->prompt[n - 33] != LLAMA_TOKEN_NULL) s.marks.push_back(n - 32);   // raw prompt: just before its end
            std::sort(s.marks.begin(), s.marks.end()); s.marks.erase(std::unique(s.marks.begin(), s.marks.end()), s.marks.end());
            for (int c = 0; c < S; c++) if (c != dst && slots[c].r && !slots[c].gen) same[dst][c] = same[c][dst] = std::min(common_part(slots[c].r->prompt, r->prompt), (int)slots[c].r->prompt.size() - 1);
            {
                std::lock_guard<std::mutex> lk(g_slots_mu);
                s.cache = std::move(keep);
                s.r = r; s.np = n; s.alone = false; s.look = true; s.done = pos; s.gen = false; s.reused = pos; s.t_admit = ggml_time_us();
            }
            const uint32_t seed = r->params.sampling.seed;
            s.rng.seed(seed != LLAMA_DEFAULT_SEED ? seed : (uint32_t)std::random_device{}());
            r->slot = dst;
            if (constrained(r->params.sampling)) {
                std::string err; try { s.gs = common_sampler_init(g_vm, r->params.sampling); if (!s.gs) err = "cannot use this grammar"; } catch (const std::exception& e) { err = e.what(); }
                if (!err.empty()) { { std::lock_guard<std::mutex> lk(r->mu); r->error = "sampler: " + err; } finish(s, false); continue; }
            }
            g_read.parts(dst, r->prompt, pos, g_im_start);
            fprintf(stderr, "slot %d: prompt %d tokens, reused %d%s\n", dst, n, pos, pos && src != dst ? (" from slot " + std::to_string(src)).c_str() : "");
        }
        for (auto& s : slots) if (s.r && s.r->cancel) finish(s, false);
        bool any_gen = false; for (auto& s : slots) any_gen |= s.r && s.gen;
        bool waiting = false, worked = false;   // waiting: some slot needs an image that is not encoded yet
        auto requeue = [&](Slot& s) {   // out of memory in the middle of a prompt: back to the front of the queue; what it has so far stays as an idle cache
            fprintf(stderr, "KV pool: prompt of %zu tokens put back into the queue at %d\n", s.r->prompt.size(), s.done);
            { std::lock_guard<std::mutex> lk(s.r->mu); s.r->stats = server_slot_stats(); }   // its timer cannot be started twice
            { std::lock_guard<std::mutex> lk(g_mu); g_queue.push_front(s.r); } kv_rank(s, 0); if (s.gs) { common_sampler_free(s.gs); s.gs = nullptr; } std::lock_guard<std::mutex> lk(g_slots_mu); s.r.reset(); s.gen = false; s.last_use = ggml_time_us(); };
        // two prompts with the same start: the one that is further (or came first) reads it, the other one waits for the restore point at its end.
        // Decided anew each time, so nobody waits for a request that was cancelled, put back or has passed that point
        std::vector<char> held(S, 0);
        for (int c = 0; c < S; c++) for (int t = 0; t < S; t++) { Slot &s = slots[c], &l = slots[t]; if (c == t || !s.r || s.gen || s.alone || !l.r || l.gen) continue;
            const int q = same[c][t]; if (l.done >= q || q - s.done < JOIN || l.done < s.done || (l.done == s.done && (l.t_admit > s.t_admit || (l.t_admit == s.t_admit && t > c)))) continue;
            held[c] = 1; s.look = true; add_mark(l, q); }
        // one prompt batch for one request (round robin), unless decoding still has time left from the last batch
        if (!any_gen || dec_budget <= 0) for (int k = 0; k < S; k++) {
            const int c = (rr + k) % S;
            Slot& s = slots[c];
            if (!s.r || s.gen || held[c]) continue;
            rr = c + 1;
            if (s.look && !s.alone) join(slots, c);
            s.look = false;
            auto& P = s.r->prompt;
            const int n = (int)P.size();
            if (P[s.done] == LLAMA_TOKEN_NULL) {   // image: encoded by a thread of its own while the other slots go on, then its embeddings go in like a prompt batch
                const auto& ch = P.find_chunk(s.done); const auto* im = mtmd_input_chunk_get_tokens_image(ch.get());
                if (!im) { { std::lock_guard<std::mutex> lk(s.r->mu); s.r->error = "unsupported media type"; } finish(s, false); break; }
                const auto en = images.get(s.r, ch.get());
                if (!en) { waiting = true; continue; }
                if (en->emb.empty()) { images.drop(en); { std::lock_guard<std::mutex> lk(s.r->mu); s.r->error = "image encode failed"; } finish(s, false); break; }
                const int64_t t1 = ggml_time_us(); const int nt = (int)mtmd_input_chunk_get_n_tokens(ch.get()); std::vector<int> rel((size_t)nt * 3);
                for (int i = 0; i < nt; i++) { const auto q = mtmd_image_tokens_get_decoder_pos(im, 0, i); rel[3 * i] = q.t; rel[3 * i + 1] = q.y; rel[3 * i + 2] = q.x; }
                if (!ensure_kv(slots, c, s.done + nt)) { requeue(s); worked = true; break; }
                const int64_t t2 = ggml_time_us(); pe::prefill_image(c, en->emb.data(), rel.data(), nt, s.done); live::prefill(nt, ggml_time_us() - t2);
                fprintf(stderr, "slot %d: image of %d tokens, encoder %.0f ms, prompt %.0f ms\n", c, nt, en->ms, (ggml_time_us() - t1) * 1e-3);
                dec_budget = (ggml_time_us() - t1) * 1e-6 * DEC_SHARE / (1 - DEC_SHARE); worked = true;
                if (std::find(s.marks.begin(), s.marks.end(), s.done + nt) != s.marks.end()) pe::snapshot(c);
                std::lock_guard<std::mutex> lk(g_slots_mu); s.cache.push_back_placeholder(ch.get()); s.done += nt; break;   // the chat template always puts text after an image
            }
            int e = std::min(n, s.done + (any_gen ? std::min(PB, PB_SHARED) : PB));
            bool mark = false;
            for (int m : s.marks) if (m > s.done && m <= e) { e = m; mark = true; break; }
            for (int i = s.done; i < e; i++) if (P[i] == LLAMA_TOKEN_NULL) { e = i; mark = false; break; }
            std::vector<llama_token> tk; for (int i = s.done; i < e; i++) tk.push_back(P[i]);
            if (!ensure_kv(slots, c, e)) { requeue(s); worked = true; break; }
            pe::kv_balance(); const int64_t t0 = ggml_time_us(); worked = true;
            if (e == n) pe::prefill_topk(c, tk.data(), e - s.done, s.done, cv.data(), ct.data());
            else pe::prefill(c, tk.data(), e - s.done, s.done);
            live::prefill(e - s.done, ggml_time_us() - t0);
            if (mark) pe::snapshot(c);
            const double dt = (ggml_time_us() - t0) * 1e-6;
            { bool other = false; for (auto& t : slots) other |= &t != &s && t.r && !t.gen; g_read.batch(e - s.done, other); if (e == n) g_read.done(); }
            if (tk.size() >= 1024) g_tps = 0.8f * g_tps + 0.2f * (float)(tk.size() / dt);
            dec_budget = dt * DEC_SHARE / (1 - DEC_SHARE);
            { std::lock_guard<std::mutex> lk(g_slots_mu); for (auto t : tk) s.cache.push_back(t); s.done = e; }
            if (s.done == n) {
                { std::lock_guard<std::mutex> lk(s.r->mu); s.r->stats.update_prompt_last(); }
                if (const char* f = getenv("PE_TOPLOG")) {   // test aid: the 20 best first tokens with their log probabilities (over the top candidates)
                    std::vector<int> o(NK); std::iota(o.begin(), o.end(), 0); std::sort(o.begin(), o.end(), [&](int a, int b) { return cv[a] > cv[b]; }); double z = 0; for (int i : o) z += exp((double)cv[i] - cv[o[0]]);
                    FILE* h = fopen(f, "a"); for (int i = 0; i < 20; i++) fprintf(h, "%d:%.4f ", ct[o[i]], (double)cv[o[i]] - cv[o[0]] - log(z)); fprintf(h, "\n"); fclose(h); }
                { std::lock_guard<std::mutex> lk(g_slots_mu); s.t_gen = ggml_time_us(); s.gen = true; } kv_rank(s, 2);
                if (P.n_media()) { images.leave(s.r.get()); auto t = video::slim(P, P.size()); { std::lock_guard<std::mutex> lk(g_slots_mu); std::swap(s.r->prompt, t); } t = server_tokens(); s.r->media.reset(); }   // the pixels are not needed any more
                if (s.gs) { if (!next_gs(s, cv.data(), ct.data(), NK, 0)) break; }
                else s.last = sample_cand(std::vector<float>(cv.begin(), cv.begin() + NK), ct.data(), NK, s.r->params.sampling, {}, s.rng);
                push_tok(s, s.last);
                if (g_drafts) { s.guess.start(); for (int k = 0; k < n; k++) s.guess.L.push(P[k]); s.guess.seen(s.last); s.guess.n = 0; s.guess.next(0, s.last); }
            }
            break;
        }
        for (auto& s : slots) if (s.r && s.gen) {   // stop conditions
            const int ng = (int)s.r->toks.size();
            if (llama_vocab_is_eog(g_vocab, s.last) && !s.r->params.sampling.ignore_eos) finish(s, false);
            else if ((s.r->params.n_predict >= 0 && ng >= s.r->params.n_predict) || (int)s.cache.size() + 1 >= NCTX) finish(s, true);
        }
        for (int c = 0; c < S; c++) if (slots[c].r && slots[c].gen) while (slots[c].r && !ensure_kv(slots, c, (int)slots[c].cache.size() + 1)) {   // no idle cache left: unfinished prompts wait, then this answer ends (finish reason "length")
            int p = -1; for (int i = 0; i < S; i++) if (slots[i].r && !slots[i].gen && (p < 0 || slots[i].done < slots[p].done)) p = i;
            if (p >= 0) requeue(slots[p]); else { fprintf(stderr, "KV pool full: answer in slot %d ended at %zu tokens\n", c, slots[c].cache.size()); finish(slots[c], true); }
        }
        std::vector<int> cols, toks, pos;   // one decode step over all generating slots
        for (int c = 0; c < S; c++) if (slots[c].r && slots[c].gen) { cols.push_back(c); toks.push_back(slots[c].last); pos.push_back((int)slots[c].cache.size()); }
        if (cols.empty()) { if (waiting && !worked) std::this_thread::sleep_for(std::chrono::milliseconds(2)); continue; }
        const int nc = (int)cols.size();
        int nd = 0, par[2], dt[2];   // guesses worth checking, the likeliest first
        if (g_drafts && nc < 4) { double p[4]; int g[4]; for (int i = 0; i < nc; i++) { Slot& s = slots[cols[i]]; g[i] = s.guess.best(&p[i]); const int np = s.r->params.n_predict; if (g[i] < 0 || p[i] < g_draft_min || (np >= 0 && (int)s.r->toks.size() + 2 > np) || pos[i] + 3 >= NCTX) p[i] = 0; }
            while (nd < 2 && nc + nd < 4) { int b = -1; for (int i = 0; i < nc; i++) if (p[i] > 0 && (b < 0 || p[i] > p[b])) b = i; if (b < 0) break; p[b] = 0; if (!pe::kv_ensure(cols[b], pos[b] + 2)) continue; par[nd] = b; dt[nd++] = g[b]; } }
        pe::kv_balance(); const int64_t t0 = ggml_time_us();
        if (g_drafts) pe::decode_drafts(nc, cols.data(), toks.data(), pos.data(), nd, par, dt, cv.data(), ct.data()); else pe::decode_topk(nc, cols.data(), toks.data(), pos.data(), cv.data(), ct.data());
        const int64_t t1 = ggml_time_us(); dec_budget -= (t1 - t0) * 1e-6; int nright = 0;
        auto take = [&](Slot& s, int row) {   // s.last is in the cache now; choose the token after it. false: the request has ended
            { std::lock_guard<std::mutex> lk(g_slots_mu); s.cache.push_back(s.last); }
            if (s.gs) { if (!next_gs(s, cv.data() + (size_t)row * NK, ct.data() + (size_t)row * NK, NK, row)) return false; push_tok(s, s.last); return true; }
            const auto& sp = s.r->params.sampling;
            std::vector<llama_token> hist;
            if (sp.penalty_present != 0.f || sp.penalty_freq != 0.f || sp.penalty_repeat != 1.f) { std::lock_guard<std::mutex> lk(s.r->mu); hist = s.r->toks; }
            s.last = sample_cand(std::vector<float>(cv.begin() + (size_t)row * NK, cv.begin() + (size_t)(row + 1) * NK), ct.data() + (size_t)row * NK, NK, sp, hist, s.rng);
            push_tok(s, s.last); return true;
        };
        for (int i = 0; i < nc; i++) {
            Slot& s = slots[cols[i]]; int k = -1, row = i; for (int j = 0; j < nd; j++) if (par[j] == i) k = j;
            bool on = take(s, i); if (g_drafts && on) s.guess.seen(s.last);
            if (k >= 0) { const bool ok = on && s.last == dt[k] && !llama_vocab_is_eog(g_vocab, s.last); pe::draft_settle(k, cols[i], ok); if (on) { s.guess.used++; s.guess.right += ok; }
                if (ok) { nright++; row = nc + k; on = take(s, row); if (on) s.guess.seen(s.last); } }
            if (g_drafts && on) s.guess.next(row, s.last);
        }
        live::decode(nc + nright, t1 - t0 + g_guess_us); g_guess_us = 0;
    }
}

// ---------------------------------------------------------------- HTTP side
// follows one request's generated tokens: detokenize (holding back incomplete UTF-8 and possible stop-word starts),
// stop words; produces the text chunks that become llama-server partial / final results
struct Follower {
    std::shared_ptr<Request> r;
    std::vector<std::string> stops;
    std::string text;                 // generated text emitted so far
    common_chat_input all;            // all emitted text with its tokens (non-stream final result)
    common_chat_input pending;
    size_t consumed = 0;
    bool stopped = false, eos = false;
    std::string stopping_word;
    size_t max_stop = 0;
    std::function<bool()> gone;       // the client has closed the connection

    // waits for new tokens; returns the newly emitted chunk; finished = no more chunks will follow
    common_chat_input step(bool& finished, std::vector<llama_token>& new_toks) {
        std::vector<llama_token> nt; bool done;
        {
            std::unique_lock<std::mutex> lk(r->mu);
            // while the prompt is read nothing is written, so ask whether the client is still there
            while (!r->cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return r->toks.size() > consumed || r->done; })) if (gone && !r->cancel) { lk.unlock(); const bool g = gone(); lk.lock(); if (g) r->cancel = true; }
            nt.assign(r->toks.begin() + consumed, r->toks.end()); consumed = r->toks.size(); done = r->done;
        }
        char buf[512];
        for (auto t : nt) {
            if (stopped || eos) break;
            if (llama_vocab_is_eog(g_vocab, t) && !r->params.sampling.ignore_eos) { eos = true; break; }
            new_toks.push_back(t);
            const int n = llama_token_to_piece(g_vocab, t, buf, sizeof buf, 0, true);
            if (n > 0) pending.append(std::string(buf, n), t);
            if (!stops.empty()) {
                const std::string cat = text + pending.text;
                const size_t from = text.size() > max_stop ? text.size() - max_stop : 0;
                size_t cut = std::string::npos; std::string word;
                for (auto& st : stops) { const size_t f = cat.find(st, from); if (f != std::string::npos && f < cut) { cut = f; word = st; } }
                if (cut != std::string::npos) {
                    pending.truncate(cut >= text.size() ? cut - text.size() : 0);
                    stopped = true; stopping_word = word; r->cancel = true;
                }
            }
        }
        finished = done || stopped || eos;
        size_t ok = validate_utf8(pending.text);
        if (!finished && !stops.empty()) {      // keep back a tail that could be the start of a stop word
            size_t hold = 0;
            for (auto& st : stops) for (size_t k = std::min(st.size() - 1, ok); k > hold; k--)
                if (pending.text.compare(ok - k, k, st, 0, k) == 0) { hold = k; break; }
            ok -= hold;
        }
        common_chat_input chunk = pending.substr(0, ok);
        pending = pending.substr(ok);
        text += chunk.text;
        all.append(chunk);
        return chunk;
    }
    void wait_done() { std::unique_lock<std::mutex> lk(r->mu); r->cv.wait(lk, [&] { return r->done; }); }
    stop_type stop() const { return stopped ? STOP_TYPE_WORD : eos ? STOP_TYPE_EOS : r->limit ? STOP_TYPE_LIMIT_TOKEN : STOP_TYPE_NONE; }
};

struct Ctx {
    server_chat_params chat;
    std::string api_key;
};

static void send_json(httplib::Response& res, const json& j, int status = 200) {
    res.status = status; res.set_content(j.dump_safe(), "application/json; charset=utf-8");
}
static void send_error(httplib::Response& res, const std::string& msg, error_type t) {
    json e = format_error_response(msg, t);
    send_json(res, json{ {"error", e} }, json_value(e, "code", 500));
}

static std::string sse(task_response_type rt, const json& j) {
    if (rt == TASK_RESPONSE_TYPE_ANTHROPIC) return format_anthropic_sse(j);
    if (rt == TASK_RESPONSE_TYPE_OAI_RESP) return format_oai_resp_sse(j);
    return format_oai_sse(j);
}

// run one completion request: tokens + params prepared; formats the results like llama-server
static void run_completion(const httplib::Request& req, httplib::Response& res, std::shared_ptr<Request> r,
                           common_chat_session session, task_response_type rt) {
    auto fw = std::make_shared<Follower>();
    fw->r = r;
    fw->stops = r->params.antiprompt;
    fw->stops.erase(std::remove(fw->stops.begin(), fw->stops.end(), std::string()), fw->stops.end());
    for (auto& s : fw->stops) fw->max_stop = std::max(fw->max_stop, s.size());
    auto state = std::make_shared<task_result_state>(std::move(session));
    const std::string cmpl_id = gen_chatcmplid();
    r->params.res_type = rt; r->params.oaicompat_cmpl_id = cmpl_id; r->params.oaicompat_model = g_model_name;
    { std::lock_guard<std::mutex> lk(g_mu); g_queue.push_back(r); }
    g_cv.notify_one();

    auto make_final = [r, fw](bool stream) {
        auto f = std::make_unique<server_task_result_cmpl_final>();
        f->id = 0; f->id_slot = r->slot; f->index = 0;
        if (!stream) { f->content = fw->all; f->tokens.assign(r->toks.begin(), r->toks.begin() + std::min(r->toks.size(), fw->consumed)); }
        f->stats = r->stats;
        f->truncated = false;
        f->n_decoded = (int32_t)r->toks.size();
        f->n_prompt_tokens = (int32_t)r->np;
        f->n_prompt_tokens_cache = (int32_t)r->stats.n_prompt_cached;
        f->n_tokens_cached = (int32_t)(r->np + r->toks.size());
        f->has_new_line = fw->text.find('\n') != std::string::npos;
        f->stopping_word = fw->stopping_word;
        f->stop = fw->stop();
        f->post_sampling_probs = false;
        f->verbose = false;
        f->stream = stream;
        f->include_usage = r->params.include_usage;
        f->res_type = r->params.res_type;
        f->oaicompat_model = r->params.oaicompat_model;
        f->oaicompat_cmpl_id = r->params.oaicompat_cmpl_id;
        f->generation_params = r->params;
        return f;
    };
    auto make_partial = [r](const common_chat_input& chunk, const std::vector<llama_token>& toks, bool begin) {
        auto p = std::make_unique<server_task_result_cmpl_partial>();
        p->id = 0; p->index = 0;
        p->is_begin = begin;
        if (!begin) { p->content = chunk; p->tokens = toks; }
        p->n_decoded = (int32_t)r->toks.size();
        p->n_prompt_tokens = (int32_t)r->np;
        p->n_prompt_tokens_cache = (int32_t)r->stats.n_prompt_cached;
        p->post_sampling_probs = false;
        p->verbose = false;
        p->res_type = r->params.res_type;
        p->oaicompat_model = r->params.oaicompat_model;
        p->oaicompat_cmpl_id = r->params.oaicompat_cmpl_id;
        return p;
    };

    if (!r->params.stream) {
        fw->gone = [&req] { return req.is_connection_closed(); };
        bool fin = false;
        int64_t asked = ggml_time_us();
        while (!fin) {                    // step() asks only while no token comes, and here nothing is written that could fail
            std::vector<llama_token> nt; fw->step(fin, nt);
            if (!r->cancel && ggml_time_us() - asked > 500000) { asked = ggml_time_us(); if (fw->gone()) r->cancel = true; }
        }
        fw->wait_done();
        if (!r->error.empty()) { send_error(res, r->error, ERROR_TYPE_EXCEED_CONTEXT_SIZE); return; }
        auto f = make_final(false);
        f->update(*state);
        send_json(res, f->to_json());
        return;
    }
    res.set_header("Cache-Control", "no-cache");
    struct St { bool began = false, fin = false, ended = false; };
    auto st = std::make_shared<St>();
    res.set_chunked_content_provider("text/event-stream", [r, fw, state, st, rt, make_partial, make_final](size_t, httplib::DataSink& sink) {
        auto write = [&](const std::string& s) { return s.empty() || sink.write(s.data(), s.size()); };
        auto emit = [&](server_task_result& x) {
            x.update(*state);
            json j = x.to_json();
            if (j.is_null()) return true;
            return write(sse(rt, j));
        };
        if (!st->began) {
            st->began = true;
            auto p = make_partial({}, {}, true);
            if (!emit(*p)) { r->cancel = true; return false; }
            return true;
        }
        if (!st->fin) {
            std::vector<llama_token> nt;
            fw->gone = [&sink] { return !sink.is_writable(); };
            common_chat_input chunk = fw->step(st->fin, nt);
            if (!chunk.empty() || !nt.empty()) {
                auto p = make_partial(chunk, nt, false);
                if (!emit(*p)) { r->cancel = true; return false; }
            }
            return true;
        }
        fw->wait_done();
        if (!r->error.empty()) {
            json e = format_error_response(r->error, ERROR_TYPE_EXCEED_CONTEXT_SIZE);
            write(rt == TASK_RESPONSE_TYPE_ANTHROPIC ? format_anthropic_sse({ {"event", "error"}, {"data", e} }) : format_oai_sse(json{ {"error", e} }));
            sink.done(); return true;
        }
        auto f = make_final(true);
        emit(*f);
        if (rt != TASK_RESPONSE_TYPE_NONE && rt != TASK_RESPONSE_TYPE_OAI_RESP && rt != TASK_RESPONSE_TYPE_ANTHROPIC) write("data: [DONE]\n\n");
        sink.done();
        return true;
    }, [r](bool) { r->cancel = true; });
}

int main(int argc, char** argv) { cpu::rest();
    if (argc < 2) { fprintf(stderr, "usage: qe-server MODEL [PORT] [KV_POOL_TOKENS] [SLOTS] [MMPROJ]\n"); return 1; }
    const int port = argc > 2 ? atoi(argv[2]) : 18095, ctx = argc > 3 ? atoi(argv[3]) : 614400, nslots = argc > 4 ? atoi(argv[4]) : 4;
    if (getenv("PE_MODEL_NAME")) g_model_name = getenv("PE_MODEL_NAME");
    std::vector<std::string> names; { std::stringstream ss(g_model_name); std::string x; while (std::getline(ss, x, ',')) if (!x.empty()) names.push_back(x); }
    g_model_name = names.at(0);
    Ctx C;
    if (getenv("PE_API_KEY")) C.api_key = getenv("PE_API_KEY");
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    // tokenizer and chat template: from a temporary metadata-only copy of the GGUF, as llama.cpp refuses a split file with a missing part
    char tmpf[] = "/tmp/qe-vocab-XXXXXX"; { const int fd = mkstemp(tmpf); if (fd < 0) { perror("mkstemp"); return 1; } close(fd); }
    { gguf_context* src = gguf_init_from_file(argv[1], { true, nullptr }); if (!src) return 1; gguf_context* dst = gguf_init_empty(); gguf_set_kv(dst, src);
      for (const char* k : {"split.no", "split.count", "split.tensors.count"}) gguf_remove_key(dst, k);
      const bool ok = gguf_write_to_file(dst, tmpf, true); gguf_free(src); gguf_free(dst); if (!ok) { fprintf(stderr, "cannot write %s\n", tmpf); return 1; } }
    llama_model* vm = llama_model_load_from_file(tmpf, mp); unlink(tmpf);
    if (!vm) { fprintf(stderr, "vocab load failed\n"); return 1; }
    g_vocab = llama_model_get_vocab(vm); g_vm = vm;
    for (int t = 0; t < llama_vocab_n_tokens(g_vocab); t++) if (llama_vocab_is_eog(g_vocab, t)) g_bias_eog.push_back({t, -INFINITY});
    { llama_token t[8]; if (llama_tokenize(g_vocab, "<|im_start|>", 12, t, 8, false, true) == 1) g_im_start = t[0]; if (llama_tokenize(g_vocab, "system", 6, t, 8, false, false) == 1) g_system = t[0]; if (llama_tokenize(g_vocab, "<tool_call>", 11, t, 8, false, true) == 1) g_tool_call = t[0]; }
    if (!pe::init(argv[1], ctx, getenv("PE_SLOT_CTX") ? atoi(getenv("PE_SLOT_CTX")) : 0, nslots)) { fprintf(stderr, "engine init failed\n"); return 1; }
    if (const char* v = getenv("PE_DRAFT"); v && atoi(v)) {   // the head: PE_DRAFT_DIR, else ~/.local/state/tenseries/heads/<model> if that exists, else guesses from the text only
        std::string d = getenv("PE_DRAFT_DIR") ? getenv("PE_DRAFT_DIR") : ""; if (d.empty() && getenv("HOME")) { d = std::string(getenv("HOME")) + "/.local/state/tenseries/heads/qwen4-35b-a3b"; if (access((d + "/head.safetensors").c_str(), R_OK)) d.clear(); }
        g_drafts = pe::draft_init(d.c_str(), 0); if (!g_drafts && !d.empty()) g_drafts = pe::draft_init("", 0); if (getenv("PE_DRAFT_MIN")) g_draft_min = atof(getenv("PE_DRAFT_MIN")); }
    static const std::string marker = get_media_marker();
    if (argc > 5 && argv[5][0]) {   // vision encoder, on the engine's card
        mtmd_context_params p = mtmd_context_params_default();
        { const char* v = getenv("PE_MMPROJ_CPU"); p.use_gpu = !(v && atoi(v) != 0); } p.n_threads = 8; p.print_timings = false; p.warmup = true; p.media_marker = marker.c_str(); p.device = ggml_backend_dev_by_name("CUDA0");
        if (getenv("PE_IMAGE_MAX_TOKENS")) p.image_max_tokens = atoi(getenv("PE_IMAGE_MAX_TOKENS"));
        g_mctx = mtmd_init_from_file(argv[5], vm, p); if (!g_mctx) { fprintf(stderr, "cannot load the vision encoder %s\n", argv[5]); return 1; }
        if (!mtmd_decode_use_mrope(g_mctx)) { fprintf(stderr, "unexpected position type of the vision encoder\n"); return 1; }
    }
    C.chat.use_jinja = true; C.chat.prefill_assistant = true; C.chat.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    C.chat.tmpls = common_chat_templates_init(vm, "");
    C.chat.allow_image = g_mctx && mtmd_support_vision(g_mctx); C.chat.allow_audio = false; C.chat.allow_video = g_mctx && video::supported(g_mctx);
    C.chat.enable_thinking = true;
    std::thread sched([] { cpu::main_thread(); scheduler(); }); sched.detach();

    httplib::Server srv;
    // auth (llama-server semantics: Bearer or x-api-key; /health and the model list are public)
    srv.set_pre_routing_handler([&C](const httplib::Request& req, httplib::Response& res) {
        if (C.api_key.empty()) return httplib::Server::HandlerResponse::Unhandled;
        static const std::set<std::string> pub = {"/health", "/v1/health", "/models", "/v1/models"};
        if (pub.count(req.path) || req.method == "OPTIONS") return httplib::Server::HandlerResponse::Unhandled;
        std::string k = req.get_header_value("X-Api-Key");
        const std::string a = req.get_header_value("Authorization");
        if (k.empty() && a.rfind("Bearer ", 0) == 0) k = a.substr(7);
        if (k == C.api_key) return httplib::Server::HandlerResponse::Unhandled;
        send_error(res, "Invalid API Key", ERROR_TYPE_AUTHENTICATION);
        return httplib::Server::HandlerResponse::Handled;
    });
    auto health = [names, &C](const httplib::Request&, httplib::Response& res) {   // load report, read by the router
        int busy = 0, gen = 0, used = 0; long pend = 0; json act = json::array(), wait = json::array(); const int64_t now = ggml_time_us();
        { std::lock_guard<std::mutex> lk(g_slots_mu); if (g_slots) for (auto& s : *g_slots) if (s.r) { busy++; gen += s.gen; used += (int)std::max(s.cache.size(), s.r->prompt.size());   /* idle caches can be evicted: not counted */ if (!s.gen) pend += (long)s.r->prompt.size() - s.done; act.push_back(live::slot<json>((int)(&s - g_slots->data()), s, now)); } }
        pe::Residency m; pe::residency(&m); json sl = json::array();   // what lies on the card and what in RAM
        { std::lock_guard<std::mutex> lk(g_slots_mu); if (g_slots) for (size_t i = 0; i < g_slots->size(); i++) { const Slot& s = (*g_slots)[i]; long long v = 0, r = 0; pe::kv_slot_bytes((int)i, &v, &r); const long long n = s.cache.size(), nv = v + r ? n * v / (v + r) : 0;
            sl.push_back({ {"id", i}, {"state", !s.r ? "idle" : s.gen ? "generating" : "prompt"}, {"tokens", n}, {"vram_tokens", nv}, {"ram_tokens", v + r ? n - nv : 0} }); } }
        const pe::Table nt = pe::table();
        const json mem{ {"ngram", { {"ready", nt.ready}, {"fits", nt.fits}, {"bytes", nt.bytes}, {"in_ram_bytes", nt.in_ram} }}, {"layers", m.layers}, {"layers_ram", m.layers_ram}, {"kv_vram_tokens", m.kv_vram_tokens}, {"kv_ram_limit_tokens", m.kv_ram_limit_tokens}, {"kv_ram_bytes", m.kv_ram_bytes},
                        {"swapped_in_bytes", m.swapped_in}, {"swapped_out_bytes", m.swapped_out}, {"swap_us", m.swap_us}, {"slots", sl} };
        size_t q; { std::lock_guard<std::mutex> lk(g_mu); q = g_queue.size(); for (auto& r : g_queue) { pend += (long)r->prompt.size(); if (wait.size() < 16) wait.push_back(r->prompt.size()); } }
        send_json(res, json{ {"status", "ok"}, {"engine", getenv("PE_ENGINE_NAME") ? getenv("PE_ENGINE_NAME") : "tenseries (Qwen4)"}, {"model", g_model_name}, {"models", names}, {"slots", pe::max_slots()}, {"slots_busy", busy}, {"slots_generating", gen},
                             {"n_ctx_slot", pe::n_ctx()}, {"kv_tokens", pe::kv_pool_tokens()}, {"kv_used_tokens", used}, {"kv_shared", true}, {"queued", q},
                             {"pending_prefill_tokens", pend}, {"prefill_tps", std::round(g_tps.load())}, {"vision", C.chat.allow_image},
                             {"active", act}, {"queued_prompts", wait}, {"counters", live::counters<json>()}, {"memory", mem}, {"ngram_ready", nt.ready} });
    };
    srv.Get("/health", health); srv.Get("/v1/health", health);
    auto models = [names](const httplib::Request&, httplib::Response& res) {
        json d = json::array(); for (auto& x : names) d.push_back({ {"id", x}, {"object", "model"}, {"created", (long)std::time(nullptr)}, {"owned_by", "tenseries"}, {"meta", { {"n_ctx", pe::n_ctx()}, {"n_ctx_slot", pe::n_ctx()}, {"slots", pe::max_slots()} }} });
        send_json(res, json{ {"object", "list"}, {"data", d} });
    };
    srv.Get("/v1/models", models); srv.Get("/models", models);
    srv.Get("/props", [&C](const httplib::Request&, httplib::Response& res) {
        send_json(res, json{ {"model_alias", g_model_name}, {"total_slots", pe::max_slots()},
                             {"default_generation_settings", { {"n_ctx", pe::n_ctx()} }}, {"kv_pool_tokens", pe::kv_pool_tokens()}, {"kv_free_tokens", pe::kv_free_tokens()},
                             {"modalities", { {"vision", C.chat.allow_image}, {"audio", false} }}, {"media_marker", get_media_marker()},
                             {"chat_template", common_chat_templates_source(C.chat.tmpls.get())}, {"build_info", "tenseries"} });
    });
    srv.Get("/slots", [](const httplib::Request&, httplib::Response& res) {
        json arr = json::array();
        std::lock_guard<std::mutex> lk(g_slots_mu);
        if (g_slots) for (size_t i = 0; i < g_slots->size(); i++) {
            const Slot& s = (*g_slots)[i];
            arr.push_back({ {"id", (int)i}, {"n_ctx", pe::n_ctx()}, {"is_processing", (bool)s.r},
                            {"n_prompt_tokens", (int)s.cache.size()}, {"n_cached_tokens", (int)s.cache.size()} });
        }
        send_json(res, arr);
    });

    // chat-style endpoints: body -> (convert) -> oaicompat_chat_params_parse -> tokens + params
    auto chat_like = [&C](const httplib::Request& req, httplib::Response& res, task_response_type rt) {
        std::shared_ptr<Request> r;
        common_chat_session session;
        try {
            json body = json::parse(req.body);
            if (rt == TASK_RESPONSE_TYPE_ANTHROPIC) body = server_chat_convert_anthropic_to_oai(body);
            else if (rt == TASK_RESPONSE_TYPE_OAI_RESP) body = server_chat_convert_responses_to_chatcmpl(body);
            std::vector<raw_buffer> files;
            json data = oaicompat_chat_params_parse(g_vocab, body, C.chat, files, session, true);
            if (!files.empty() && !g_mctx) throw std::invalid_argument("image input needs the server started with an mmproj");
            r = std::make_shared<Request>();
            video::Load media(g_mctx, [&req] { return req.is_connection_closed(); });
            r->prompt = media.run([&] { return tokenize_chat_prompt(g_vocab, g_mctx, session, files, false, media.opt()); }); r->np = (int)r->prompt.size(); r->media = media.hold();
            r->params = server_schema::eval_llama_cmpl_schema(g_vocab, g_params, g_bias_eog, data);
            if (session.has_template()) {
                session.apply_sampling(r->params.sampling);
                r->params.chat_format = session.format();
                r->params.antiprompt.insert(r->params.antiprompt.end(), session.additional_stops().begin(), session.additional_stops().end());
            }
        } catch (const std::exception& e) { send_error(res, e.what(), ERROR_TYPE_INVALID_REQUEST); return; }
        run_completion(req, res, r, std::move(session), rt);
    };
    srv.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& s) { chat_like(q, s, TASK_RESPONSE_TYPE_OAI_CHAT); });
    srv.Post("/chat/completions", [&](const httplib::Request& q, httplib::Response& s) { chat_like(q, s, TASK_RESPONSE_TYPE_OAI_CHAT); });
    srv.Post("/v1/messages", [&](const httplib::Request& q, httplib::Response& s) { chat_like(q, s, TASK_RESPONSE_TYPE_ANTHROPIC); });
    srv.Post("/v1/responses", [&](const httplib::Request& q, httplib::Response& s) { chat_like(q, s, TASK_RESPONSE_TYPE_OAI_RESP); });
    srv.Post("/responses", [&](const httplib::Request& q, httplib::Response& s) { chat_like(q, s, TASK_RESPONSE_TYPE_OAI_RESP); });
    srv.Post("/v1/messages/count_tokens", [&C](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
            std::vector<raw_buffer> files; common_chat_session session;
            json data = oaicompat_chat_params_parse(g_vocab, body, C.chat, files, session, true);
            video::Load media(g_mctx, [&req] { return req.is_connection_closed(); });
            auto toks = media.run([&] { return tokenize_chat_prompt(g_vocab, g_mctx, session, files, false, media.opt(), true); });
            send_json(res, json{ {"input_tokens", (int)toks.size()} });
        } catch (const std::exception& e) { send_error(res, e.what(), ERROR_TYPE_INVALID_REQUEST); }
    });
    // raw prompt endpoints
    auto cmpl = [](const httplib::Request& req, httplib::Response& res, task_response_type rt) {
        std::shared_ptr<Request> r;
        try {
            json data = json::parse(req.body);
            if (!data.contains("prompt")) throw std::invalid_argument("\"prompt\" is required");
            video::Load media(g_mctx, [&req] { return req.is_connection_closed(); });
            auto inputs = media.run([&] { return tokenize_input_prompts(g_vocab, g_mctx, data.at("prompt"), true, true, media.opt()); });
            if (inputs.size() != 1) throw std::invalid_argument("one prompt per request");
            r = std::make_shared<Request>();
            r->prompt = std::move(inputs[0]); r->np = (int)r->prompt.size(); r->media = media.hold();
            r->params = server_schema::eval_llama_cmpl_schema(g_vocab, g_params, g_bias_eog, data);
        } catch (const std::exception& e) { send_error(res, e.what(), ERROR_TYPE_INVALID_REQUEST); return; }
        run_completion(req, res, r, common_chat_session(), rt);
    };
    srv.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& s) { cmpl(q, s, TASK_RESPONSE_TYPE_OAI_CMPL); });
    srv.Post("/completions", [&](const httplib::Request& q, httplib::Response& s) { cmpl(q, s, TASK_RESPONSE_TYPE_OAI_CMPL); });
    srv.Post("/completion", [&](const httplib::Request& q, httplib::Response& s) { cmpl(q, s, TASK_RESPONSE_TYPE_NONE); });
    srv.Post("/tokenize", [](const httplib::Request& req, httplib::Response& res) {
        try {
            const json b = json::parse(req.body);
            const std::string c = json_value(b, "content", std::string());
            std::vector<llama_token> t(c.size() + 8);
            const int n = llama_tokenize(g_vocab, c.c_str(), (int32_t)c.size(), t.data(), (int32_t)t.size(), json_value(b, "add_special", false), json_value(b, "parse_special", true));
            t.resize(std::max(0, n));
            send_json(res, json{ {"tokens", t} });
        } catch (const std::exception& e) { send_error(res, e.what(), ERROR_TYPE_INVALID_REQUEST); }
    });

    srv.new_task_queue = [] { return new httplib::ThreadPool(32); };
    srv.set_read_timeout(3600); srv.set_write_timeout(3600);
    fprintf(stderr, "qe-server listening on 127.0.0.1:%d (KV pool %d tokens, up to %d per slot, %d slots%s%s)\n", port, pe::kv_pool_tokens(), pe::n_ctx(), pe::max_slots(),
            g_mctx ? ", vision" : "", C.api_key.empty() ? "" : ", api key");
    srv.listen("127.0.0.1", port);
    return 0;
}
