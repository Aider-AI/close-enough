// The judge on llama.cpp: one sequence per judge row, in one unified cache, so that rows share their common tokens.
// kb/judge_llama.py calls it through ctypes on the Mac, for the yardstick (kb/yardstick.py). The keyboard calls the
// same code through its bridging header.
#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct llama_judge llama_judge;

/// Loads a GGUF judge, mapped from disk, and makes its context. `kv_q8` picks an 8-bit cache (else f16).
/// Returns NULL on failure.
llama_judge *lj_open(const char *gguf, int n_ctx, int n_seq, int n_batch, int kv_q8, int threads);
/// As lj_open; with `states` 0 the judge gives no hidden state, so no compact rows (for timing only).
llama_judge *lj_open2(const char *gguf, int n_ctx, int n_seq, int n_batch, int kv_q8, int threads, int states);
void lj_close(llama_judge *j);
/// Loads a LoRA adapter (a GGUF file from llama.cpp's convert_lora_to_gguf.py) and applies it at `scale` on top of
/// the judge's weights: the per-user judge without a second copy of the model. Returns 0, or a negative number on
/// failure. Call it before the first lj_decode.
int lj_set_lora(llama_judge *j, const char *path, float scale);
int lj_n_vocab(const llama_judge *j);
/// The type of the weights, as llama.cpp names it: "all F32", "Q8_0" and so on.
const char *lj_weights(const llama_judge *j);

/// Feeds `n` tokens: token `tok[i]` of sequence `seq[i]` at position `pos[i]`, in calls of at most n_batch tokens.
/// For each token with `want[i]` set, its logits (n_vocab floats) go to `out`, in token order.
/// Returns 0, or llama_process's error code.
int lj_decode(llama_judge *j, int n, const int32_t *tok, const int32_t *seq, const int32_t *pos, const int8_t *want,
              float *out);

/// Sequence `dst` gets all of sequence `src`'s cells (shared, not copied).
void lj_seq_cp(llama_judge *j, int src, int dst);
/// Removes sequence `seq` from the cache. Cells that no sequence holds are freed.
void lj_seq_rm(llama_judge *j, int seq);
/// Empties the cache.
void lj_clear(llama_judge *j);

/// The token ids of `text` (`n_bytes` of UTF-8), with no special tokens added, by the GGUF file's own tokenizer.
/// Returns their number, or minus the number needed when `max` is too small.
int lj_tokenize(const llama_judge *j, const char *text, int n_bytes, int32_t *out, int max);

/// Keeps one thread pool for the judge's life, with polling level `poll` (0 to 100), as the phone's fast setup has it
/// (6 threads and poll 50, as ios/Probe/Probe.swift timed it). Its threads take the calling thread's QoS. Returns 0,
/// or 1 on failure.
int lj_keep_pool(llama_judge *j, int threads, int poll);
/// The turns that a thread spins at a barrier before it yields its core (scripts/build_llama.sh, ggml-cpu.c). For all
/// judges in the process. INT_MAX gives llama.cpp's own barrier, which spins only.
void lj_set_barrier_spins(int n);
int lj_barrier_spins(void);

/// The compact form of a judge row: `lj_state_bytes` bytes (616 for SmolLM2 135M) in place of n_vocab floats. It is
/// the log-sum-exp of the row's logits and the last hidden state in 8 bits, as llama.cpp itself reads it for the
/// output layer, so `lj_state_logp` gives exactly llama.cpp's log-probability of any token. 0 bytes: the output
/// weights are not Q8_0, and the compact form is not there.
int lj_state_bytes(const llama_judge *j);
float lj_state_logp(const llama_judge *j, const unsigned char *state, int tok);
/// Feeds `n` tokens, as lj_decode. For token i: with `ask[i]` >= 0, `logp[i]` gets the log-probability of token
/// `ask[i]` after it; with `keep[i]` set, its state goes to `states`, in token order. Returns 0 or a failure.
int lj_feed(llama_judge *j, int n, const int32_t *tok, const int32_t *seq, const int32_t *pos, const int32_t *ask,
            float *logp, const int8_t *keep, unsigned char *states);

#ifdef __cplusplus
}
#endif
