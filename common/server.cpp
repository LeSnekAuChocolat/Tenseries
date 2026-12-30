/* SPDX-License-Identifier: MPL-2.0 */ // server.cpp — llama-server-compatible HTTP server for tenseries (two-GPU Muse Glimmer).
// Endpoints: POST /v1/chat/completions, /v1/messages (Anthropic), /v1/messages/count_tokens, /v1/responses,
// /v1/completions, /completion; GET /health, /v1/models, /props, /slots.
// The request side and the response side are llama-server's own code (libserver-context): request conversion
// (Anthropic / Responses -> chat), oaicompat_chat_params_parse (template, tools, reasoning_effort, images),
// tokenize_chat_prompt, eval_llama_cmpl_schema (sampling defaults and parameters), task_result_state +
// server_task_result_cmpl_partial/final::to_json (reasoning / content / tool-call deltas in every API format).
// Images: mtmd (mmproj) encodes them, the engine prefills the embeddings.
// Scheduler: one thread owns the GPUs. Each iteration runs one prefill batch (round robin over admitted requests) and
// one batched decode step over all generating slots. Prefix cache per slot: a new request goes to the free slot whose
// cached tokens share the longest prefix; SWA layers are restored from the slot's end-of-prompt checkpoint when needed.
// Auth: env PE_API_KEY (Bearer or x-api-key), as llama-server's --api-key; /health and /models stay public.
// usage: pe-server MODEL [PORT=18094] [CTX=32768] [MMPROJ]
#include "video.h"
#include "guess.h"
#include "lookup.h"
#include "readstat.h"
#include "engine_api.h"
#include "cpu.h"
#include "live.h"
#include "chat_tokens.h"
#include "server-common.h"
#include "server-task.h"
#include "server-chat.h"
#include "server-schema.h"
#include "sampling.h"
#include "reasoning-budget.h"
#include "cpp-httplib/httplib.h"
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
#include <functional>
#include <random>
#include <set>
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
    int slot = -1;
    std::shared_ptr<Request> lead; int lead_n = 0;   // waits in the queue until this request has read their common start, so many tokens
};

static const llama_vocab* g_vocab = nullptr;
static mtmd_context* g_mctx = nullptr;
static std::mutex g_mu;
static std::condition_variable g_cv;
static std::deque<std::shared_ptr<Request>> g_queue;
static std::string g_model_name = "muse-glimmer-1.5-30b";
// names a client may ask for (router model routing); env PE_MODEL_ALIASES = comma list (default: production's aliases)
static std::vector<std::string> g_model_aliases;
static common_params g_params;                 // llama-server defaults (sampling etc.)
static std::vector<llama_logit_bias> g_bias_eog;

// Sampling: llama.cpp's own sampler stack per request (common_sampler_init: logit bias + suppressed tokens, penalties,
// DRY, top-k/p, min-p, temperature, dist; grammar with lazy triggers; reasoning budget), applied to the engine's exact
// top-K candidates (256: identical to full-vocab sampling whenever top_k <= 256). common_sampler is opaque: its leading
// members are mirrored here (same pinned llama.cpp build) to reach the grammar / budget / chain samplers.
struct cs_prefix { common_params_sampling params; llama_sampler* grmr; llama_sampler* rbudget; llama_sampler* chain; };
static const llama_model* g_vm = nullptr;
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
// restore points: with them a prompt can continue at earlier positions than the rings of the sliding-window layers reach back, e.g. a new agent after the shared
// system prompt and tools. Taken after the first message, before the last one, every 16K tokens, and where two prompts were seen to part. Never changed, shared between slots
// Their memory is used again: pinning 78 MB takes ten times as long as filling it. Up to SPARE unused blocks are kept. Scheduler thread only
struct PointMem { enum { SPARE = 4 }; std::vector<void*> spare; size_t n = 0;   // n: blocks that exist, in use or spare
    void* get(size_t most, bool room) { if (!spare.empty()) { void* d = spare.back(); spare.pop_back(); return d; } if (n >= most || !room) return nullptr; void* d = pe::snap_alloc(); if (d) n++; return d; }
    void put(void* d) { if (spare.size() < SPARE) spare.push_back(d); else { pe::snap_free(d); n--; } } };
static PointMem& point_mem() { static PointMem* m = new PointMem; return *m; }   // never destroyed: points may outlive static objects at exit
struct Point { int pos = 0, lo = 0; void* d = nullptr; int64_t used = 0; ~Point() { if (d) point_mem().put(d); } };
static ReadStat g_read;
static const bool g_lookstat = getenv("PE_LOOKUP_STAT") && atoi(getenv("PE_LOOKUP_STAT"));   // count what lookup drafts would bring (lookup.h)
static const bool g_drafts = getenv("PE_DRAFT") && atoi(getenv("PE_DRAFT"));   // guessed tokens (guess.h)
static bool g_head = false;       // trained head loaded (PE_DRAFT_DIR)
static int64_t g_guess_us = 0;   // time spent on finding guesses, counted as writing time
template <class F> static void guessing(F f) { if (!g_drafts) return; const int64_t t = ggml_time_us(); f(); g_guess_us += ggml_time_us() - t; }
struct Slot {
    std::shared_ptr<LookupStat> look;
    Guess guess;
    std::vector<std::shared_ptr<Point>> pts;   // positions <= cache.size()
    std::vector<int> marks;       // positions of this prompt where a restore point is taken
    std::shared_ptr<Request> r;
    server_tokens cache;          // tokens whose K/V are in this slot (prompt + generated, without the last sampled token)
    int ck_pos = -1;              // tokens covered by the SWA checkpoint (end of the last prompt), -1 = none
    int ring_lo = 0;              // lowest position whose SWA ring entry is known valid (copied rings: the source's range)
    int ck_lo = 0;                // the same for the checkpoint
    int done = 0;                 // prefill progress (prompt tokens processed)
    int np = 0;                   // length of the latest prompt
    bool gen = false;             // generating (prefill finished)
    llama_token last = 0;
    common_sampler* gs = nullptr;
    int64_t last_use = 0;
    int reused = 0; int64_t t_admit = 0, t_gen = 0;   // for the monitor (live.h)
};
static std::mutex g_slots_mu;     // guards the /slots view
static std::vector<Slot>* g_slots = nullptr;

// two-tier KV memory (optional part of engine_api.h): tell the engine how hot a slot is. 0 idle, 1 reading its prompt, 2 writing
static void kv_rank(const Slot& s, int rank) { if (pe::kv_use) pe::kv_use((int)(&s - g_slots->data()), rank); }

static void finish(Slot& s, bool limit) {
    kv_rank(s, 0);
    auto& r = *s.r;
    { std::lock_guard<std::mutex> lk(r.mu); r.limit = limit; r.done = true; if (s.gen) r.stats.update_gen_last(); }
    r.cv.notify_all();
    if (s.gs) { common_sampler_free(s.gs); s.gs = nullptr; }
    if (s.look && s.look->tokens) { auto& l = *s.look; std::string o; for (int c = 0; c < 6; c++) o += " " + std::to_string(l.right[c]) + "/" + std::to_string(l.n[c]);
        fprintf(stderr, "lookup: %ld tokens; right/seen by match length none, 3, 4-5, 6-8, 9-19, 20+:%s; steps with 1, 2, 3, 4 columns: %ld %ld %ld %ld\n", l.tokens, o.c_str(), l.steps[1], l.steps[2], l.steps[3], l.steps[4]); }
    s.look.reset();
    if (g_drafts && s.gen) { const double* c = row_costs(); fprintf(stderr, "guesses: %ld tokens, %ld guesses checked, %ld right; step %.1f ms, times by rows 1 %.3f %.3f %.3f %.3f %.3f\n", s.guess.tokens, s.guess.used, s.guess.right, g_cost.lv * c[0], c[1] / c[0], c[2] / c[0], c[3] / c[0], c[4] / c[0], c[5] / c[0]); }
    if (g_head && s.gen) { fprintf(stderr, "head bands:"); for (auto& b : s.guess.band) fprintf(stderr, " %ld/%ld/%ld/%ld", b[0], b[1], b[2], b[3]); fprintf(stderr, "\n"); }
    std::lock_guard<std::mutex> lk(g_slots_mu);
    s.r.reset(); s.gen = false; s.last_use = ggml_time_us();
}
static void push_tok(Slot& s, llama_token t) {
    if (s.look) s.look->feed(t);
    { std::lock_guard<std::mutex> lk(s.r->mu); s.r->toks.push_back(t); s.r->stats.n_gen = s.r->toks.size(); }
    s.r->cv.notify_all();
}

// how much of prompt p slot s holds: n tokens can be kept, continuing from the live rings (0), the checkpoint (1) or a restore point (2). common = tokens that are equal
struct Reuse { int n = 0, how = 0, common = 0; std::shared_ptr<Point> pt; };
static Reuse reusable(const Slot& s, const server_tokens& p) {
    Reuse u;
    const int n = (int)p.size(), L = (int)s.cache.size();
    int c = std::min((int)s.cache.get_common_prefix(p), n - 1);
    if (c <= 0) return u;
    while (c > 0 && p[c] == LLAMA_TOKEN_NULL && p[c - 1] == LLAMA_TOKEN_NULL) c--;   // never resume inside a media chunk
    u.common = c;
    const int R = pe::swa_ring(), W = pe::swa_window();
    // the SWA rings must hold the window before the resume position: positions [max(0, c - W + 1), c)
    if (std::max(0, c - W + 1) >= std::max(L - R, s.ring_lo)) { u.n = c; return u; }
    if (pe::has_checkpoints() && s.ck_pos > 0 && s.ck_pos <= c && std::max(0, s.ck_pos - W + 1) >= s.ck_lo) { u.n = s.ck_pos; u.how = 1; }
    for (auto& x : s.pts) if (x->pos <= c && x->pos > u.n) { u.n = x->pos; u.how = 2; u.pt = x; }
    return u;
}
static void drop_points(Slot& s, int keep) { s.pts.erase(std::remove_if(s.pts.begin(), s.pts.end(), [&](auto& x) { return x->pos > keep; }), s.pts.end()); if (s.ck_pos > keep) s.ck_pos = -1; }
static long ram_free_mb() { FILE* f = fopen("/proc/meminfo", "r"); if (!f) return 1L << 40; char l[128]; long kb = -1; while (fgets(l, sizeof l, f)) if (sscanf(l, "MemAvailable: %ld", &kb) == 1) break; fclose(f); return kb < 0 ? 1L << 40 : kb >> 10; }
// RAM for restore points: env PE_SNAP_RAM_MB (default 2048, 0 = none). Full: the one that was not used for the longest time goes, in all slots
static size_t point_max() { static const size_t one = pe::snap_bytes && pe::snap_copy ? pe::snap_bytes() : 0, most = one ? ((size_t)(getenv("PE_SNAP_RAM_MB") ? atol(getenv("PE_SNAP_RAM_MB")) : 2048) << 20) / one : 0; return most; }
static bool point_room() { return ram_free_mb() >= (getenv("PE_SNAP_RAM_LEFT_MB") ? atol(getenv("PE_SNAP_RAM_LEFT_MB")) : 6144) + (long)(pe::snap_bytes() >> 20); }
static void point_reserve() { auto& m = point_mem(); while (m.spare.size() < PointMem::SPARE && m.n < point_max() && point_room()) { void* d = pe::snap_alloc(); if (!d) break; m.n++; m.spare.push_back(d); } }
static void take_point(std::vector<Slot>& slots, Slot& s, int pos) {
    const size_t most = point_max(); static std::vector<std::weak_ptr<Point>> all;
    const int lo = std::max(0, pos - pe::swa_window());
    if (!most || std::max(0, pos - pe::swa_window() + 1) < std::max(s.done - pe::swa_ring(), s.ring_lo)) return;   // not in the rings any more
    for (auto& x : s.pts) if (x->pos == pos) return;
    const int64_t t0 = ggml_time_us(); auto pt = std::make_shared<Point>(); auto& mem = point_mem();
    pt->d = mem.get(most, point_room());
    all.erase(std::remove_if(all.begin(), all.end(), [](auto& w) { return w.expired(); }), all.end());
    if (!pt->d && mem.n >= most) {   // all in use: the one that was not used for the longest time goes, in all slots
        std::shared_ptr<Point> old; for (auto& w : all) { auto x = w.lock(); if (x && (!old || x->used < old->used)) old = x; }
        if (!old) return;
        for (auto& t : slots) t.pts.erase(std::remove(t.pts.begin(), t.pts.end(), old), t.pts.end());
        if (old.use_count() == 1) std::swap(pt->d, old->d);
    }
    if (!pt->d) { static bool said = false; if (!said && mem.n < most) { said = true; fprintf(stderr, "restore points: too little free RAM, no new ones\n"); } return; }
    pt->pos = pos; pt->lo = lo; pt->used = t0;
    pe::snap_copy((int)(&s - slots.data()), pos, pt->d, true); s.pts.push_back(pt); all.push_back(pt);
    fprintf(stderr, "slot %d: restore point at %d (%.0f MB, %.1f ms), %zu of %zu\n", (int)(&s - slots.data()), pos, pe::snap_bytes() / 1048576., (ggml_time_us() - t0) / 1000., std::min(all.size(), most), most);
}
// where restore points are worth taking in prompt p, of which `from` tokens are already there; part = where it parts from another conversation (0 = unknown)
static std::vector<int> point_marks(const server_tokens& p, int from, int part) {
    std::vector<int> m; const int n = (int)p.size(); int start = -1, first = -1, last = -1, seen = 0;
    auto media = [&](int i) { return i > 0 && i < n && p[i] == LLAMA_TOKEN_NULL && p[i - 1] == LLAMA_TOKEN_NULL; };
    for (int i = 0; i < n; i++) {   // a message starts with the token that the prompt starts with after BOS, if that is a special one (Muse's <|start|> is 'user defined', not 'control')
        const llama_token t = p[i]; if (t == LLAMA_TOKEN_NULL) continue;
        if (start < 0 && t != llama_vocab_bos(g_vocab)) { if (!(llama_vocab_get_attr(g_vocab, t) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) break; start = t; }
        if (t == start && start >= 0) { if (++seen == 2) first = i; last = i; }
    }
    for (int q = 16384; q < n; q += 16384) m.push_back(q);
    m.push_back(first); m.push_back(last);
    if (std::none_of(m.begin(), m.end(), [&](int q) { return q > from && q >= 256 && q <= part && q > part - 256; })) m.push_back(part);   // a point just before it serves as well
    for (int& q : m) while (q > 0 && media(q)) q--;
    std::sort(m.begin(), m.end()); m.erase(std::unique(m.begin(), m.end()), m.end());
    m.erase(std::remove_if(m.begin(), m.end(), [&](int q) { return q < 256 || q <= from || q >= n; }), m.end());
    return m;
}

// Agents with the same start that come together: the first one reads it, the others wait in the queue until it is done, then copy it. Fewer common tokens than JOIN are
// not worth a wait. Decided anew each time, so nobody waits for a request that has ended. true: r stays in the queue for now
enum { JOIN = 1024 };
static bool wait_for_start(std::vector<Slot>& slots, Request& r) {
    auto reading = [&](const Request* q) { for (auto& s : slots) if (s.r.get() == q && !s.gen) return &s; return (Slot*)nullptr; };
    if (r.lead) { Slot* l = reading(r.lead.get()); if (l && l->done < r.lead_n) return true; r.lead.reset(); }
    int have = 0; for (auto& s : slots) if (s.cache.size()) have = std::max(have, reusable(s, r.prompt).n);
    Slot* best = nullptr; int q = have + JOIN - 1;
    for (auto& s : slots) if (s.r && !s.gen) {
        int c = std::min((int)s.r->prompt.get_common_prefix(r.prompt), std::min((int)r.prompt.size(), (int)s.r->prompt.size()) - 1);
        while (c > 0 && r.prompt[c] == LLAMA_TOKEN_NULL && r.prompt[c - 1] == LLAMA_TOKEN_NULL) c--;   // never inside an image
        if (c > q && s.done < c) { q = c; best = &s; } }
    if (!best) return false;
    r.lead = best->r; r.lead_n = q; auto& m = best->marks; auto i = std::lower_bound(m.begin(), m.end(), q); if (i == m.end() || *i != q) m.insert(i, q);   // the restore point they start from
    fprintf(stderr, "a prompt of %zu tokens waits for the first %d tokens that slot %d is reading\n", r.prompt.size(), q, (int)(best - slots.data()));
    return true;
}

// make room in the KV pool for slot `c` to hold `ntok` positions: evict idle slots' caches (least recently used first)
static bool ensure_kv(std::vector<Slot>& slots, int c, int ntok, int keep = -1) {
    while (!pe::kv_ensure(c, ntok)) {
        int victim = -1;
        for (int i = 0; i < (int)slots.size(); i++)
            if (i != c && i != keep && !slots[i].r && slots[i].cache.size() > 0 && (victim < 0 || slots[i].last_use < slots[victim].last_use)) victim = i;
        if (victim < 0) return false;
        fprintf(stderr, "KV pool: evicting the cache of idle slot %d (%zu tokens)\n", victim, slots[victim].cache.size());
        std::lock_guard<std::mutex> lk(g_slots_mu);
        pe::kv_trim(victim, 0); slots[victim].cache.clear(); drop_points(slots[victim], 0); slots[victim].ck_pos = -1; slots[victim].ring_lo = 0;
    }
    return true;
}

static void scheduler() {
    const int S = pe::max_slots(), PB = pe::prefill_batch(), NCTX = pe::n_ctx(), NK = pe::topk_count(), E = pe::n_embd(), R = std::max(S, rows_max());   // R: rows a step can have
    std::vector<Slot> slots(S);
    for (auto& s : slots) s.cache = server_tokens(llama_tokens{}, g_mctx != nullptr);
    { std::lock_guard<std::mutex> lk(g_slots_mu); g_slots = &slots; }
    std::vector<float> cv((size_t)R * NK); std::vector<int> ct((size_t)R * NK);
    int rr = 0; point_reserve();
    // while a prompt is being processed and other slots are generating, the generating slots get this share of the
    // time (decode steps between prefill batches; env PE_DECODE_SHARE, 0 = one decode step per prefill batch)
    static const double share = getenv("PE_DECODE_SHARE") ? atof(getenv("PE_DECODE_SHARE")) : 0.2;
    double credit_ms = 0;
    for (;;) {
        // admit queued requests into free slots (best prefix match, then least recently used)
        for (;;) {
            int nfree = 0; for (auto& s : slots) nfree += !s.r;
            std::shared_ptr<Request> r;
            {
                std::unique_lock<std::mutex> lk(g_mu);
                if (g_queue.empty() && nfree == S) g_cv.wait(lk, [] { return !g_queue.empty(); });
                if (g_queue.empty() || nfree == 0) break;
                auto it = g_queue.begin(); while (it != g_queue.end() && !(*it)->cancel && wait_for_start(slots, **it)) ++it;
                if (it == g_queue.end()) break;
                r = *it; g_queue.erase(it); r->lead.reset();
            }
            const int n = (int)r->prompt.size();
            if (r->cancel) { std::lock_guard<std::mutex> lk(r->mu); r->done = true; r->cv.notify_all(); continue; }
            if (n == 0 || n + 1 >= NCTX) {
                std::lock_guard<std::mutex> lk(r->mu);
                r->error = "the request exceeds the available context size (" + std::to_string(n) + " prompt tokens, context " + std::to_string(NCTX) + " per slot)";
                r->done = true; r->cv.notify_all(); continue;
            }
            // the longest reusable prefix over all slots, busy or idle; a free slot is preferred as its source (no copy)
            int src = -1, part = 0; Reuse u;
            for (int c = 0; c < S; c++) {
                if (slots[c].cache.size() == 0) continue;
                Reuse v = reusable(slots[c], r->prompt); part = std::max(part, v.common);
                if (v.n > u.n || (v.n == u.n && v.n > 0 && slots[src].r && !slots[c].r)) { u = v; src = c; }
            }
            // where to: the source itself if the request goes on with its conversation or little of it is lost, else the least recently used free slot (empty ones first)
            int best = -1;
            auto older = [&](const Slot& a, const Slot& b) { const bool ea = a.cache.size() == 0, eb = b.cache.size() == 0; return ea != eb ? ea : a.last_use < b.last_use; };
            for (int c = 0; c < S; c++) if (!slots[c].r && (best < 0 || older(slots[c], slots[best]))) best = c;
            if (src >= 0 && !slots[src].r) {
                const int L = (int)slots[src].cache.size(), P = std::min(slots[src].np, L); const bool goes_on = u.common >= P - 8;   // its whole latest prompt is in the new one (the answer often comes back shortened)
                const bool empty = best >= 0 && slots[best].cache.size() == 0;
                if (goes_on || (u.common * 2 >= P && (empty ? L - u.common <= 256 : P - u.common <= 1024))) best = src;
            }
            if (src != best && u.n <= 64) { src = best; u = reusable(slots[best], r->prompt); }   // not worth a copy
            kv_rank(slots[best], 1);                                  // before pages are mapped: an idle slot's pages would be the first to leave the card
            if (src != best && !ensure_kv(slots, best, u.n, src)) {   // no room for a copy: an idle source is used itself
                pe::kv_trim(best, (int)slots[best].cache.size());
                if (!slots[src].r) { kv_rank(slots[best], 0); best = src; kv_rank(slots[best], 1); } else { src = best; u = reusable(slots[best], r->prompt); }
            }
            Slot& s = slots[best];
            int breuse = u.n; const bool brest = u.how != 0;
            if (src != best) {
                pe::kv_copy(best, src, breuse, u.how == 1);
                std::lock_guard<std::mutex> lk(g_slots_mu);
                s.cache = slots[src].cache.clone(); s.cache.keep_first(breuse); s.ck_pos = -1; s.pts = slots[src].pts;
                s.ring_lo = u.how == 1 ? slots[src].ck_lo : std::max((int)slots[src].cache.size() - pe::swa_ring(), slots[src].ring_lo);
                fprintf(stderr, "slot %d: copied %d cached tokens from slot %d%s\n", best, breuse, src, u.how == 1 ? " (SWA checkpoint)" : u.how == 2 ? " (restore point)" : "");
            } else if (u.how == 1) { pe::checkpoint(best, false); s.ring_lo = s.ck_lo; }
            else if (u.how == 0) s.ring_lo = std::max(s.ring_lo, (int)s.cache.size() - pe::swa_ring());   // the longer old text has overwritten what lies below; a shorter cache no longer shows that
            if (u.how == 2) { pe::snap_copy(best, breuse, u.pt->d, false); s.ring_lo = u.pt->lo; u.pt->used = ggml_time_us(); }
            drop_points(s, breuse);
            s.marks = point_marks(r->prompt, breuse, part > breuse + 1024 ? part : 0);
            if (breuse == 0) s.ring_lo = 0;                       // fresh start: every ring entry will be written by this request
            {
                std::lock_guard<std::mutex> lk(g_slots_mu);
                s.cache.keep_first(breuse);
                pe::kv_trim(best, breuse);
                if (s.ck_pos > breuse) s.ck_pos = -1;             // the checkpoint holds text that this request replaces: if the client leaves before a new one is taken, it must not count for the new tokens
                s.r = r; s.np = n; s.done = breuse; s.gen = false; s.reused = breuse; s.t_admit = ggml_time_us();
            }
            try { s.gs = common_sampler_init(g_vm, r->params.sampling); }
            catch (const std::exception& e) {
                { std::lock_guard<std::mutex> lk(r->mu); r->error = std::string("sampler: ") + e.what(); }
                r->slot = best; finish(s, false); continue;
            }
            if (g_lookstat) { s.look = std::make_shared<LookupStat>(); for (int i = 0; i < n; i++) s.look->L.push(r->prompt[i]); }
            r->slot = best;
            r->stats.n_prompt_cached = breuse; r->stats.n_prompt_processed = n - breuse;
            r->stats.update_prompt_start();
            if (g_read.on) { int st = -1; for (int i = 0; i < n && st < 0; i++) if (r->prompt[i] != LLAMA_TOKEN_NULL && r->prompt[i] != llama_vocab_bos(g_vocab)) { st = r->prompt[i]; break; }
                if (st >= 0 && llama_vocab_get_attr(g_vocab, st) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED)) g_read.parts(best, r->prompt, breuse, st); }
            fprintf(stderr, "slot %d: prompt %d tokens, reused %d%s\n", best, n, breuse, !brest ? "" : u.how == 1 ? " (SWA checkpoint)" : " (restore point)");
        }
        for (auto& s : slots) if (s.r && s.r->cancel) finish(s, false);
        bool any_gen = false, any_pf = false;
        for (auto& s : slots) if (s.r) { if (s.gen) any_gen = true; else any_pf = true; }
        if (!any_pf || !any_gen) credit_ms = 0;
        const bool do_pf = any_pf && (!any_gen || credit_ms <= 0);
        const int64_t tp0 = ggml_time_us();
        // one prefill batch for one admitted request (round robin)
        for (int k = 0; k < S && do_pf; k++) {
            const int c = (rr + k) % S;
            Slot& s = slots[c];
            if (!s.r || s.gen) continue;
            rr = c + 1;
            auto& P = s.r->prompt;
            const int n = (int)P.size(), was = s.done; bool other = false; for (auto& t : slots) other |= &t != &s && t.r && !t.gen;
            if (!ensure_kv(slots, c, std::min(n, s.done + std::max(PB, P[s.done] == LLAMA_TOKEN_NULL ? (int)mtmd_input_chunk_get_n_tokens(P.find_chunk(s.done).get()) : 0)))) {
                { std::lock_guard<std::mutex> lk(s.r->mu); s.r->error = "the KV pool is full (all of it is held by running requests)"; }
                finish(s, false); break;
            }
            if (pe::kv_balance) pe::kv_balance();                    // pages of this slot that went to RAM while it was idle come back first
            if (P[s.done] == LLAMA_TOKEN_NULL) {                     // media chunk: encode, then prefill its embeddings
                const auto& ch = P.find_chunk(s.done);
                if (mtmd_encode_chunk(g_mctx, ch.get()) != 0) { { std::lock_guard<std::mutex> lk(s.r->mu); s.r->error = "image encode failed"; } finish(s, false); break; }
                const float* emb = mtmd_get_output_embd(g_mctx);
                const int nt = (int)mtmd_input_chunk_get_n_tokens(ch.get());
                const int64_t tl = ggml_time_us();
                for (int b = 0; b < nt; b += PB) pe::prefill_embd(c, emb + (size_t)b * E, std::min(PB, nt - b), s.done + b);
                live::prefill(nt, ggml_time_us() - tl);
                std::lock_guard<std::mutex> lk(g_slots_mu);
                s.cache.push_back_placeholder(ch.get());
                s.done += nt;
            } else {
                int e = std::min(n, s.done + PB);
                for (int i = s.done; i < e; i++) if (P[i] == LLAMA_TOKEN_NULL) { e = i; break; }
                std::vector<llama_token> tk; for (int i = s.done; i < e; i++) tk.push_back(P[i]);
                const int64_t tl = ggml_time_us();
                if (e == n) pe::prefill_topk(c, tk.data(), e - s.done, s.done, cv.data(), ct.data());
                else pe::prefill_nolog(c, tk.data(), e - s.done, s.done);
                live::prefill(e - s.done, ggml_time_us() - tl);
                std::lock_guard<std::mutex> lk(g_slots_mu);
                for (auto t : tk) s.cache.push_back(t);
                s.done = e;
            }
            g_read.batch(s.done - was, other); if (s.done == n) g_read.done();
            while (!s.marks.empty() && s.marks.front() <= s.done) { take_point(slots, s, s.marks.front()); s.marks.erase(s.marks.begin()); }
            if (s.done == n) {
                if (pe::has_checkpoints()) { pe::checkpoint(c, true); s.ck_pos = n; s.ck_lo = std::max(n - pe::swa_ring(), s.ring_lo); }
                { std::lock_guard<std::mutex> lk(s.r->mu); s.r->stats.update_prompt_last(); }
                { std::lock_guard<std::mutex> lk(g_slots_mu); s.t_gen = ggml_time_us(); s.gen = true; } kv_rank(s, 2);
                if (P.n_media()) { auto t = video::slim(P, P.size()); { std::lock_guard<std::mutex> lk(g_slots_mu); std::swap(s.r->prompt, t); } t = server_tokens(); s.r->media.reset(); }   // the pixels are not needed any more
                s.last = sample_gs(s.gs, cv.data(), ct.data(), NK, c);
                common_sampler_accept(s.gs, s.last, true);
                push_tok(s, s.last);
                guessing([&] { s.guess.start(P, n); s.guess.seen(s.last); if (g_head) s.guess.head(0, s.last, 1); });
            }
            break;
        }
        if (do_pf && any_gen && share > 0 && share < 1) credit_ms += (ggml_time_us() - tp0) / 1000.0 * share / (1 - share);
        // stop conditions for generating slots
        for (auto& s : slots) if (s.r && s.gen) {
            const int ng = (int)s.r->toks.size();
            if (llama_vocab_is_eog(g_vocab, s.last) && !s.r->params.sampling.ignore_eos) finish(s, false);
            else if ((s.r->params.n_predict >= 0 && ng >= s.r->params.n_predict) || (int)s.cache.size() + 1 >= NCTX) finish(s, true);
        }
        // KV room for the next position of every generating slot (a slot that cannot grow stops at its length)
        for (int c = 0; c < S; c++) if (slots[c].r && slots[c].gen && !ensure_kv(slots, c, (int)slots[c].cache.size() + 1)) finish(slots[c], true);
        // one decode step over all generating slots
        std::vector<int> cols, toks, pos;
        for (int c = 0; c < S; c++) if (slots[c].r && slots[c].gen) { cols.push_back(c); toks.push_back(slots[c].last); pos.push_back((int)slots[c].cache.size()); }
        if (cols.empty()) continue;
        const int nc = (int)cols.size();
        if (pe::kv_balance) pe::kv_balance();
        const int64_t td0 = ggml_time_us();
        int nd = 0, dt[MAXROW], own[MAXROW];                                    // guesses worth checking: row nc + k holds guess k of agent own[k]
        if (g_drafts && nc < rows_max() && nc <= 4) {
            const Guess* gs[4]; int room[4];
            for (int i = 0; i < nc; i++) { Slot& s = slots[cols[i]]; gs[i] = &s.guess; const int np = s.r->params.n_predict; room[i] = std::min(np >= 0 ? np - (int)s.r->toks.size() - 1 : 3, NCTX - 3 - pos[i]); }
            nd = plan_guesses(nc, rows_max(), gs, room, [&](int i, int k) { return pe::kv_ensure(cols[i], pos[i] + 1 + k); }, dt, own);
            int at[4] = {}; for (int k = 0; k < nd; k++) { const int i = own[k]; cols.push_back(cols[i]); toks.push_back(dt[k]); pos.push_back(pos[i] + ++at[i]); }
            for (int i = 0; i < nc; i++) { Slot& s = slots[cols[i]]; s.ring_lo = std::max(s.ring_lo, pos[i] + 1 + at[i] - pe::swa_ring()); }   // a wrong guess, too, has taken the place of an old position in the sliding-window rings
        }
        pe::decode_topk(nc + nd, cols.data(), toks.data(), pos.data(), cv.data(), ct.data());
        const int64_t td1 = ggml_time_us(); int nright = 0; if (g_drafts && !(pe::step_built && pe::step_built())) g_cost.add(nc + nd, (td1 - td0) / 1e3);
        if (credit_ms > 0) credit_ms -= (td1 - td0) / 1000.0;
        auto take = [&](Slot& s, int row) {                           // s.last is in the cache now; choose the token after it
            { std::lock_guard<std::mutex> lk(g_slots_mu); s.cache.push_back(s.last); }
            s.last = sample_gs(s.gs, cv.data() + (size_t)row * NK, ct.data() + (size_t)row * NK, NK, row);
            common_sampler_accept(s.gs, s.last, true);
            push_tok(s, s.last);
        };
        for (int i = 0; i < nc; i++) {
            Slot& s = slots[cols[i]]; take(s, i); bool run = true; int row = i;   // row: the one the last token was chosen from
            for (int k = 0; k < nd && run; k++) if (own[k] == i) {
                s.guess.used++; if (s.guess.hd == dt[k]) { s.guess.band[s.guess.hc][2]++; s.guess.band[s.guess.hc][3] += s.last == dt[k]; } run = s.last == dt[k] && !llama_vocab_is_eog(g_vocab, s.last);
                guessing([&] { s.guess.seen(s.last); });
                if (run) { s.guess.right++; nright++; take(s, row = nc + k); }
            }
            if (run) guessing([&] { s.guess.seen(s.last); });
            if (g_head && nc < rows_max() && nc <= 4) guessing([&] { s.guess.head(row, s.last, nc); });
        }
        live::decode(nc + nright, td1 - td0 + g_guess_us); g_guess_us = 0;
        {   // env PE_STEP_STATS: where a decode step's wall time goes (GPU call / sampling / rest of the loop)
            static const bool on = getenv("PE_STEP_STATS") != nullptr; static double a = 0, b = 0, c = 0; static int n = 0; static int64_t prev = 0;
            if (on) { const int64_t now = ggml_time_us(); a += (td1 - td0) / 1e3; b += (now - td1) / 1e3; if (prev) c += (td0 - prev) / 1e3; prev = now;
                if (++n == 256) { fprintf(stderr, "step stats (avg ms, nc=%d): gpu call %.2f, sampling %.2f, rest of loop %.2f\n", nc, a / n, b / n, c / (n - 1)); a = b = c = 0; n = 0; prev = 0; } }
        }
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
    std::function<bool()> gone;       // the client has closed the connection (set by the caller; asked while nothing is written, e.g. during the prompt)

    // waits for new tokens; returns the newly emitted chunk; finished = no more chunks will follow
    common_chat_input step(bool& finished, std::vector<llama_token>& new_toks) {
        std::vector<llama_token> nt; bool done;
        {
            std::unique_lock<std::mutex> lk(r->mu);
            // while the prompt is read nothing is written, so ask every 500 ms whether the client is still there; if not, cancel (the scheduler checks between batches)
            while (!r->cv.wait_for(lk, std::chrono::milliseconds(500), [&] { return r->toks.size() > consumed || r->done; }))
                if (gone && !r->cancel) { lk.unlock(); const bool g = gone(); lk.lock(); if (g) r->cancel = true; }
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
    res.status = status; res.set_content(safe_json_to_str(j), "application/json; charset=utf-8");   // a reply may end inside a UTF-8 character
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
        int64_t asked = ggml_time_us();   // step() asks for a lost client only while no token comes, and here nothing is written that could fail
        while (!fin) { std::vector<llama_token> nt; fw->step(fin, nt); if (!r->cancel && ggml_time_us() - asked > 500000) { asked = ggml_time_us(); if (fw->gone()) r->cancel = true; } }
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
        fw->gone = [&sink] { return !sink.is_writable(); };   // valid during this call, which is where step() runs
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
    if (argc < 2) { fprintf(stderr, "usage: pe-server MODEL [PORT] [CTX] [MMPROJ]\n"); return 1; }
    const int port = argc > 2 ? atoi(argv[2]) : 18094, ctx = argc > 3 ? atoi(argv[3]) : 32768;
    const char* mmproj = argc > 4 ? argv[4] : nullptr;
    if (getenv("PE_MODEL_NAME")) g_model_name = getenv("PE_MODEL_NAME");
    {
        std::string al = getenv("PE_MODEL_ALIASES") ? getenv("PE_MODEL_ALIASES") : "muse-glimmer-1.5-30b,muse-glimmer";
        size_t i = 0; while (i <= al.size()) { size_t j = al.find(',', i); if (j == std::string::npos) j = al.size(); if (j > i) g_model_aliases.push_back(al.substr(i, j - i)); i = j + 1; }
        if (std::find(g_model_aliases.begin(), g_model_aliases.end(), g_model_name) == g_model_aliases.end()) g_model_aliases.insert(g_model_aliases.begin(), g_model_name);
    }
    Ctx C;
    if (getenv("PE_API_KEY")) C.api_key = getenv("PE_API_KEY");
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* vm = llama_model_load_from_file(argv[1], mp);
    if (!vm) { fprintf(stderr, "vocab load failed\n"); return 1; }
    g_vocab = llama_model_get_vocab(vm); g_vm = vm;
    for (int t = 0; t < llama_vocab_n_tokens(g_vocab); t++) if (llama_vocab_is_eog(g_vocab, t)) g_bias_eog.push_back({t, -INFINITY});
    // CTX = KV pool tokens shared by all slots (as llama-server's --ctx-size with --kv-unified); one slot may use up to
    // PE_SLOT_CTX (default: the whole pool). PE_FIXED_KV=1: the old fixed CTX per slot.
    // the image encoder is loaded after the engine: keep room for it on the card (its weights + about 200 MB of work buffers), unless it runs on the CPU
    if (mmproj && !(getenv("PE_MMPROJ_CPU") && atoi(getenv("PE_MMPROJ_CPU")))) if (FILE* f = fopen(mmproj, "rb")) { fseek(f, 0, SEEK_END); setenv("PE_VISION_MB", std::to_string(ftell(f) / 1048576 + 200).c_str(), 0); fclose(f); }
    const bool fixed = getenv("PE_FIXED_KV") != nullptr;
    const int slot_ctx = getenv("PE_SLOT_CTX") ? atoi(getenv("PE_SLOT_CTX")) : ctx;
    if (!pe::init(argv[1], fixed ? ctx : slot_ctx, fixed ? 0 : ctx)) { fprintf(stderr, "engine init failed\n"); return 1; }
    if (g_drafts && pe::max_slots() < 2) fprintf(stderr, "guessed tokens: need at least two agent slots, off\n");
    if (g_drafts && pe::draft_init) {   // the head: PE_DRAFT_DIR, else ~/.local/state/tenseries/heads/<model> if that exists, else guesses from the text only
        std::string d = getenv("PE_DRAFT_DIR") ? getenv("PE_DRAFT_DIR") : ""; if (d.empty() && getenv("HOME")) { d = std::string(getenv("HOME")) + "/.local/state/tenseries/heads/muse-glimmer-1.5-30b"; if (access((d + "/head.safetensors").c_str(), R_OK)) d.clear(); }
        if (!d.empty() && pe::max_slots() > 1) g_head = pe::draft_init(d.c_str()); if (g_head) fprintf(stderr, "draft head: %s\n", g_hrate.read(d + "/margins.txt") ? "rates from margins.txt" : "no margins.txt, start rates");
        if (g_head && g_context.read(d + "/context.txt")) fprintf(stderr, "draft head: up to %d more candidates from the last %d tokens\n", g_context.most, g_context.window); }
    static const std::string marker = get_media_marker();
    if (mmproj) {
        mtmd_context_params p = mtmd_context_params_default();
        { const char* v = getenv("PE_MMPROJ_CPU"); p.use_gpu = !(v && atoi(v) != 0); } p.n_threads = 8; p.print_timings = false; p.warmup = false;
        p.media_marker = marker.c_str();
        // vision encoder on the second GPU by default (the P100 has ~2.7 GB left at 4 x 256k, the GP100 ~0.5 GB)
        const char* vdev = getenv("PE_MMPROJ_DEV") ? getenv("PE_MMPROJ_DEV") : "CUDA1";
        p.device = ggml_backend_dev_by_name(vdev);
        if (!p.device) fprintf(stderr, "mmproj device %s not found, using the default\n", vdev);
        g_mctx = mtmd_init_from_file(mmproj, vm, p);
        if (!g_mctx) { fprintf(stderr, "mmproj load failed\n"); return 1; }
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
    // router fields (shared with the Qwen4 engine's server): load, context and KV usage
    auto health = [&C](const httplib::Request&, httplib::Response& res) {
        int busy = 0, used = 0; long pending = 0, queued = 0; json act = json::array(), wait = json::array(); const int64_t now = ggml_time_us();
        {
            std::lock_guard<std::mutex> lk(g_slots_mu);
            if (g_slots) for (auto& s : *g_slots) {
                // idle slots' caches are evictable: only running requests count as used
                if (s.r) { busy++; used += (int)std::max(s.cache.size(), s.r->prompt.size()); if (!s.gen) pending += (long)s.r->prompt.size() - s.done; act.push_back(live::slot<json>((int)(&s - g_slots->data()), s, now)); }
            }
        }
        { std::lock_guard<std::mutex> lk(g_mu); queued = (long)g_queue.size(); for (auto& r : g_queue) { pending += (long)r->prompt.size(); if (wait.size() < 16) wait.push_back(r->prompt.size()); } }
        json mem = nullptr;                      // what lies on the card and what in RAM
        if (pe::residency && pe::kv_slot_pages) {
            pe::Residency m; pe::residency(&m); json sl = json::array(); std::lock_guard<std::mutex> lk(g_slots_mu);
            for (int i = 0; i < pe::max_slots(); i++) { int v = 0, r = 0; pe::kv_slot_pages(i, &v, &r); const Slot* s = g_slots ? &(*g_slots)[i] : nullptr;
                sl.push_back({ {"id", i}, {"state", !s || !s->r ? "idle" : s->gen ? "generating" : "prompt"}, {"tokens", s ? (int)s->cache.size() : 0}, {"vram_tokens", v * m.page_tokens}, {"ram_tokens", r * m.page_tokens} }); }
            mem = json{ {"layers", m.layers}, {"layers_ram", m.layers_ram}, {"kv_vram_tokens", m.kv_vram_tokens}, {"kv_ram_limit_tokens", m.kv_ram_limit_tokens}, {"kv_ram_bytes", m.kv_ram_bytes},
                        {"swapped_in_bytes", m.swapped_in}, {"swapped_out_bytes", m.swapped_out}, {"swap_us", m.swap_us}, {"slots", sl} };
        }
        send_json(res, json{ {"status", "ok"}, {"model", g_model_name}, {"slots", pe::max_slots()}, {"slots_busy", busy},
                             {"n_ctx_slot", pe::n_ctx()}, {"kv_tokens", pe::kv_pool_tokens()}, {"kv_used_tokens", used},
                             {"queued", queued}, {"pending_prefill_tokens", pending}, {"prefill_tps", 400.0},
                             {"vision", C.chat.allow_image}, {"models", g_model_aliases}, {"engine", getenv("PE_ENGINE_NAME") ? getenv("PE_ENGINE_NAME") : "tenseries (Muse)"},
                             {"active", act}, {"queued_prompts", wait}, {"counters", live::counters<json>()}, {"memory", mem},
                             {"kv_shared", pe::kv_pool_tokens() != pe::max_slots() * pe::n_ctx() || getenv("PE_FIXED_KV") == nullptr} });
    };
    srv.Get("/health", health); srv.Get("/v1/health", health);
    auto models = [](const httplib::Request&, httplib::Response& res) {
        send_json(res, json{ {"object", "list"}, {"data", json::array({ { {"id", g_model_name}, {"object", "model"}, {"created", (long)std::time(nullptr)}, {"owned_by", "tenseries"} } })} });
    };
    srv.Get("/v1/models", models); srv.Get("/models", models);
    srv.Get("/props", [&C](const httplib::Request&, httplib::Response& res) {
        send_json(res, json{ {"model_alias", g_model_name}, {"total_slots", pe::max_slots()},
                             {"default_generation_settings", { {"n_ctx", pe::n_ctx()} }}, {"kv_pool_tokens", pe::kv_pool_tokens()},
                             {"kv_free_tokens", pe::kv_free_tokens()},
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
            r->prompt = media.run([&] { return tokenize_chat_prompt(g_vocab, g_mctx, session, files, chat_tokens::whole(g_vocab, session.prompt()), media.opt()); }); r->np = (int)r->prompt.size(); r->media = media.hold();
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
            auto toks = media.run([&] { return tokenize_chat_prompt(g_vocab, g_mctx, session, files, chat_tokens::whole(g_vocab, session.prompt()), media.opt(), true); });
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
    fprintf(stderr, "pe-server listening on 127.0.0.1:%d (KV pool %d tokens, up to %d per slot, %d slots%s%s)\n", port, pe::kv_pool_tokens(), pe::n_ctx(), pe::max_slots(),
            g_mctx ? ", vision" : "", C.api_key.empty() ? "" : ", api key");
    srv.listen("127.0.0.1", port);
    return 0;
}
