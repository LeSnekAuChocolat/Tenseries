/* SPDX-License-Identifier: MPL-2.0 */ // engine_api.h — host API of the two-GPU Muse Glimmer engine (tp.cu), used by the server.
#pragma once
#include <cstddef>
namespace pe {
// loads both GPUs; returns false on failure. n_ctx: max positions per slot. pool_tokens > 0: the global layers' KV
// is a paged pool of that many tokens shared by all slots (map with kv_ensure before use); 0: n_ctx per slot, fixed
bool init(const char* model_path, int n_ctx, int pool_tokens = 0);
bool kv_ensure(int slot, int ntok);   // slot can hold positions [0, ntok)? maps pages as needed; false = pool full
int kv_trim(int slot, int ntok);      // release pages beyond ntok; returns tokens still held (>= ntok, page-rounded)
int kv_free_tokens();
int kv_page_tokens();
int kv_pool_tokens();
int n_vocab();
int max_slots();
int n_ctx();
int prefill_batch();                               // max tokens per prefill call
// prompt tokens of `slot` at positions p0 .. p0+n-1 (n <= prefill_batch()); logits_out (n_vocab floats) = last token's logits
void prefill(int slot, const int* toks, int n, int p0, float* logits_out);
// one decode step for slots 0..nc-1 (toks[c] at position pos[c]); logits_out: nc * n_vocab floats
void decode(int nc, const int* toks, const int* pos, float* logits_out);
// same, but returns only the top candidates: per slot topk_count() (value, token) pairs, unsorted (exact top-K)
int n_embd();
// prompt input given as embeddings (host, n x n_embd floats, e.g. image tokens from the vision encoder); n <= prefill_batch()
void prefill_embd(int slot, const float* embd, int n, int p0);
void prefill_nolog(int slot, const int* toks, int n, int p0);
int topk_count();
void fetch_logits(int row, float* out);   // full logits of the last step: decode column / prefill slot
// column c decodes for KV slot slots[c] (slots[i]: slot of row i, several rows (guesses at the next positions) may have the same)
void decode_topk(int nc, const int* slots, const int* toks, const int* pos, float* vals_out, int* toks_out);
// prefix reuse: SWA layers keep only the last swa_ring() positions; checkpoint(slot, true) saves them (call at the end of
// a prompt), checkpoint(slot, false) restores them so the slot can continue from that position again
int swa_window();
int swa_ring();
bool has_checkpoints();
void checkpoint(int slot, bool save);
// copy slot src's cached positions [0, ntok) into slot dst (SWA rings from src's checkpoint if from_ckpt)
void kv_copy(int dst, int src, int ntok, bool from_ckpt);
void prefill_topk(int slot, const int* toks, int n, int p0, float* vals_out, int* toks_out);
// ---- optional (weak): engines that can keep part of the KV memory or some layers in RAM. Check the address before calling.
struct Residency { int layers, layers_ram; int kv_vram_tokens, kv_ram_limit_tokens; long long kv_ram_bytes, swapped_in, swapped_out, swap_us; int page_tokens; };   // bytes copied RAM -> card / card -> RAM so far
// restore points in RAM: the SWA rings' last swa_window() positions before `pos` (the global layers' K/V are never overwritten). snap_save: the ring must still hold them
__attribute__((weak)) size_t snap_bytes();                          // of one restore point
__attribute__((weak)) void* snap_alloc();                           // pinned host memory, nullptr = none left
__attribute__((weak)) void snap_free(void* p);
__attribute__((weak)) void snap_copy(int slot, int pos, void* host, bool save);
__attribute__((weak)) void kv_use(int slot, int rank);              // 0 idle, 1 reading its prompt, 2 writing. Idle slots leave the card first, least recently used first
__attribute__((weak)) void kv_balance();                            // bring pages of active slots back to the card if there is room; call before a batch or step
__attribute__((weak)) void residency(Residency* r);                 // any thread
__attribute__((weak)) void kv_slot_pages(int slot, int* vram, int* ram);   // any thread
// Trained draft head (mhead.cuh): the guess for the token after x1, which was chosen from this row of the last decode_topk (or from prefill_topk: row 0). Call before the next step; -1 = none; margin = how sure
__attribute__((weak)) bool draft_init(const char* dir);
__attribute__((weak)) bool draft_head();
__attribute__((weak)) int draft_next(int row, int x1, float* margin, const int* more, int n_more);   // more: further candidates from the text (guess.h, ContextList)
__attribute__((weak)) void draft_hidden(int row, float* h);   // the residual stream the guess is made from (tests, training data)
__attribute__((weak)) int draft_scores(const int** cand, const float** score);   // of the last guess (tests)
__attribute__((weak)) bool step_built();                              // the last decode step had to build its graph first: its time is not the price of its rows
__attribute__((weak)) int max_rows();                              // rows a decode step can have, at most 6 (guess.h); without it as many as slots. More rows than slots: guesses, several rows of one slot
__attribute__((weak)) const double* row_cost();                       // time of a decode step with 1 to max_rows() rows, one row = 1, measured (guess.h)
} // namespace pe
