// The judge probe (judge_replay.c): replays the judge's calls per touch from a trace, with the real gaps. It is in
// no build now: it is a benchmark of the judge on the phone, kept for reference.
#pragma once

#include "judge_probe.h"

#ifdef __cplusplus
extern "C" {
#endif

/// One setup to time: a judge file, the compute threads, the tokens per llama.cpp call, and an 8-bit cache. Version 3
/// adds the levers on the time per call:
/// - `pool`: 1 keeps one thread pool for the context's life (llama_attach_threadpool), with polling level `poll`
///   (0 to 100); 0 lets llama.cpp make new threads for each call, as version 2 did;
/// - `qos`: the replay thread's QoS, which llama.cpp's threads inherit: 0 as the caller's, 1 userInitiated,
///   2 userInteractive;
/// - `warm_ms`: 0, or the replay thread spins for this long before each touch, as a touch-down could start it;
/// - `gaps`: 1 makes each touch wait its real gap; 0 runs the touches back to back.
typedef struct {
    const char *model;
    int threads;
    int n_batch;
    int kv_q8;
    int pool;
    int poll;
    int qos;
    int warm_ms;
    int gaps;
} judge_replay_setup;

/// Replays `trace` in each setup. The trace is a sample of the judge's calls per touch on logged messages, as text
/// (the format is at `parse` in judge_replay.c). The setups take turns, `round` runs at a time, in alternating order.
/// The first context of each setup also times a prompt pass of `cold_tokens` tokens (0 for none): with the model's
/// load, that is a cold start. Emits one JSON line per run and setup, with each touch's times. Returns 0, or a small
/// number on failure.
int judge_replay_run(const char *trace, const judge_replay_setup *setups, int n_setups, int round, int cold_tokens,
                     judge_probe_emit emit, void *user);

/// One request at a time (probe v4). `judge_session_open` loads the judge and makes one context in the setup, with a
/// warm pass; it sets the calling thread's QoS, as the setup says. `judge_session_ops` runs the judge's records of one
/// request: 'P' TOKENS, 'F' K and K quads, 'R' K and K rows, as ints (the "ops" of a request in the probe's cases
/// file). It gives the time and the tokens fed, and returns 0 or a failure.
typedef struct judge_session judge_session;
judge_session *judge_session_open(const judge_replay_setup *su, int seqs, int n_ctx, double *load_ms, double *ctx_ms);
int judge_session_ops(judge_session *s, const int *ops, int n, double *ms, int *tokens);
void judge_session_close(judge_session *s);
/// The process's memory in MB: footprint now, its peak, and what iOS leaves (0 where that is not known).
void judge_memory(double out[3]);
/// Waits until `target_ms` on judge_now_ms's clock; the last `spin_ms` are a spin, as a touch-down could start.
void judge_wait_until(double target_ms, int spin_ms);
double judge_now_ms(void);

#ifdef __cplusplus
}
#endif
