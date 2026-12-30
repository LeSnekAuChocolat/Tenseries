/* SPDX-License-Identifier: MPL-2.0 */ // engine_api.h - host API between the HTTP server and an engine (same shape as engine/src/engine_api.h of the two-GPU engine).
// Difference: resuming a cached prefix is decided by the engine, because recurrent state cannot be cut back to any position.
#pragma once
namespace pe {
// pool_tokens: KV memory shared by all slots; slot_ctx: most tokens of one slot (0 = the whole pool)
bool init(const char* model_path, int pool_tokens, int slot_ctx, int slots);
// The pool is handed out in chunks of 2 MB. A slot must hold room for every position before it is used (kv_ensure)
bool kv_ensure(int slot, int ntok);        // room for positions [0, ntok)? false = too few free chunks, nothing changed
int kv_evict(int slot, int chunks);        // give back at least that many: cut the slot to a restore point or empty it; returns the tokens left
int kv_missing(int slot, int ntok);         // chunks short of that
int kv_need(int ntok); int kv_chunks(); int kv_free_chunks(); int kv_pool_tokens(); int kv_free_tokens();
// Two-tier pool (env PE_KV_RAM_GB > 0): chunks of idle slots that do not fit on the card lie in RAM and come back, all of them, in kv_ensure before the slot is used (PE_KV_RAM_ACTIVE=1: active slots may lie in RAM too; slow prefill). kv_use: 0 idle, 1 reading its prompt, 2 writing. kv_balance: chunks of active slots back to the card
struct Residency { int layers, layers_ram; int kv_vram_tokens, kv_ram_limit_tokens; long long kv_ram_bytes, swapped_in, swapped_out, swap_us; int page_tokens; };
void kv_use(int slot, int rank); void kv_balance(); void residency(Residency* r); void kv_slot_bytes(int slot, long long* vram, long long* ram);
struct Table { long long bytes, in_ram; bool ready, fits; }; Table table();   // n-gram table in host memory; ready: all of it; fits: enough free RAM for all of it
void fetch_logits(int row, float* out);      // all logits of a row of the last decode_topk; row 0 after prefill_topk
int n_vocab(); int max_slots(); int n_ctx(); int prefill_batch(); int topk_count();
const char* model_name();
// Where could slot `src` hand over its state, if the new prompt shares `common` tokens with the `len` tokens it holds? 0 = nowhere.
int resume_pos(int src, int common, int len);
// Make slot dst continue at position pos of slot src (dst == src: cut back, frees chunks). pos from resume_pos; 0 = empty slot. dst != src: kv_ensure(dst, pos) first.
void resume(int dst, int src, int pos);
void snapshot(int slot);                                 // remember the current position as a resume point
void prefill(int slot, const int* toks, int n, int p0);  // n <= prefill_batch()
// n image tokens: emb = n x n_embd() floats from the encoder, rel = n x {time, row, column} relative to the image's start. Any n that fits the context
void prefill_image(int slot, const float* emb, const int* rel, int n, int p0);
int n_embd();
void prefill_topk(int slot, const int* toks, int n, int p0, float* vals_out, int* toks_out);   // + the exact top candidates of the last token
void decode_topk(int nc, const int* slots, const int* toks, const int* pos, float* vals_out, int* toks_out);   // nc = 1..4 distinct slots
// Guessed tokens (drafts), optional. dir: folder of a trained head (head.safetensors, successors.bin, fallback.bin), nullptr: only the caller's own guesses; rank 0: from the file's size
bool draft_init(const char* dir, int rank); bool draft_head(); int draft_max();   // draft_max: guesses per step
int draft_next(int row, int x1, float* margin, const int* more = nullptr, int n_more = 0);   // more: further candidates from the text (guess.hpp, ContextList)
         // the head's guess for the token after x1, which was chosen from this row of the last decode_drafts / prefill_topk; margin = how sure
// one token for each of nP slots and nD <= 3 guesses, guess k follows the token of row par[k]; nP + nD <= 4, kv_ensure(slot, pos + 1 + guesses of the slot). Rows of the result: nP tokens, then nD guesses
void decode_drafts(int nP, const int* slots, const int* toks, const int* pos, int nD, const int* par, const int* guess, float* vals_out, int* toks_out);
// par[k]: row before guess k: a slot (< nP) or an earlier guess of the same slot (nP + j, j < k); guesses sorted by depth. Settle a chain in its order; after a wrong one all later ones are wrong too
void draft_settle(int k, int slot, bool right);         // required for each guess before anything else is done with its slot
}
