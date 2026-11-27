// The judge probe (judge_probe.c): can a small judge run inside the keyboard extension? It is C, so that a test
// build of the keyboard (through its bridging header) and a command-line build on the Mac run the same code. It is in
// no build now: it is a benchmark of the judge on the phone, kept for reference.
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/// Receives one JSON object per stage, as one line of text.
typedef void (*judge_probe_emit)(const char *line, void *user);

/// The setups that judge_probe_run can run, as bits of its `setups` argument.
enum { JUDGE_PROBE_LEAN = 1, JUDGE_PROBE_FULL = 2 };

/// Loads the judge from `model_path` (a GGUF file, mapped from disk) and runs judge-sized passes on the CPU.
/// `text` gives the tokens: the first ones are the prompt, and the rows reuse them. It runs each setup in `setups`,
/// "lean" first, if the memory that is left covers it. Returns 0 when all ran.
int judge_probe_run(const char *model_path, const char *text, int setups, judge_probe_emit emit, void *user);

#ifdef __cplusplus
}
#endif
