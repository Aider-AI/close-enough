// The judge probe: times and sizes a small judge as the keyboard extension would run it, with llama.cpp on the CPU
// and the weights in a memory-mapped file. Clean pages of a mapped file do not count in a process's footprint
// (phys_footprint), which is what iOS holds to the extension's memory limit. The cache, the buffers and the code
// should count. The probe reads the footprint at each stage and emits one JSON line per stage.
// It is in no build now: it is a benchmark of the judge on the phone, kept for reference.
//
// A test build of the keyboard ran it once, from the first version of ios/Probe/Probe.swift. The same file builds
// as a command for the Mac:
//   xcrun clang -O2 -DJUDGE_PROBE_MAIN -Ivendor/llama.cpp/include -Ivendor/llama.cpp/ggml/include \
//     ios/Probe/judge_probe.c vendor/build/macosx/libllama.a -framework Accelerate -lc++ -o judge_probe
//   ./judge_probe data/probe/judge-probe.gguf ios/Probe/probe-text.txt [SETUPS]     (SETUPS: 1 lean, 2 full, 3 both)
// With f32 weights, the BLAS backend (Accelerate) takes the matrix products of 32 tokens or more
// (scripts/build_llama.sh).
// The shapes of the passes come from a measurement of the judge's work per touch: a pass has p50 9 rows, p90 22,
// max 50, and at most 5 new tokens per row. 16 rows of 12 tokens is the pass that an earlier comparison of the
// candidate judges timed.

#include "judge_probe.h"

#include "llama.h"

#include <Accelerate/Accelerate.h>
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if TARGET_OS_IOS
#include <os/proc.h>
#endif

enum { SEQS = 64, REPS = 3 };

// Two setups. "lean" is sized for the keyboard: a 256-token prompt, an 8-bit cache, 32 rows of logits. "full" is
// the setup of the first Mac run: a 512-token prompt, an f16 cache, 64 rows of logits.
typedef struct { const char *name; int n_ctx, chunk, prompt; enum ggml_type kv; } setup_t;
static const setup_t SETUPS[] = {{"lean", 768, 32, 256, GGML_TYPE_Q8_0}, {"full", 1024, 64, 512, GGML_TYPE_F16}};

typedef struct {
    judge_probe_emit emit;
    void *user;
    char buf[4096];
} out_t;

static void emitf(out_t *o, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(o->buf, sizeof o->buf, fmt, ap);
    va_end(ap);
    o->emit(o->buf, o->user);
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static double mib(double b) { return b / 1048576.0; }

// The footprint that iOS holds to the limit, its peak since the process began, and the memory left before iOS stops
// the process (0 where there is no limit, as on the Mac).
typedef struct { double now, peak, left; } mem_t;

static mem_t mem(void) {
    mem_t m = {0, 0, 0};
    task_vm_info_data_t v;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n) == KERN_SUCCESS) {
        m.now = mib((double)v.phys_footprint);
        if (n >= TASK_VM_INFO_REV3_COUNT) m.peak = mib((double)v.ledger_phys_footprint_peak);
    }
#if TARGET_OS_IOS
    m.left = mib((double)os_proc_available_memory());
#endif
    return m;
}

#define MEMFMT "\"footprint_mb\":%.1f,\"peak_mb\":%.1f,\"left_mb\":%.1f"
#define MEMARGS(m) (m).now, (m).peak, (m).left

// log p(tok) from one row of logits, with Accelerate, as the judge's scoring would run on the phone.
static double logprob(const float *lg, float *tmp, int nv, int tok) {
    float top, neg, sum;
    vDSP_maxv(lg, 1, &top, nv);
    neg = -top;
    vDSP_vsadd(lg, 1, &neg, tmp, 1, nv);
    int n = nv;
    vvexpf(tmp, tmp, &n);
    vDSP_sve(tmp, 1, &sum, nv);
    return (double)lg[tok] - top - log((double)sum);
}

static int add(struct llama_batch_ext *b, llama_seq_id seq, llama_token tok, llama_pos pos) {
    int idx = llama_batch_ext_add_token(b, seq, tok);
    if (idx < 0) return idx;
    llama_batch_ext_set_pos(b, idx, &pos);
    llama_batch_ext_set_output_logits(b, idx, true);
    return idx;
}

// Feeds the prompt to sequence 0, `chunk` tokens at a time, and sums log p of each next token: the check value.
static int run_prompt(struct llama_context *ctx, struct llama_batch_ext *b, const llama_token *pt, int np, int nv,
                      float *tmp, int chunk, double *lp, double *proc_ms) {
    *lp = 0;
    *proc_ms = 0;
    for (int s = 0; s < np; s += chunk) {
        int e = s + chunk < np ? s + chunk : np;
        llama_batch_ext_clear(b);
        for (int i = s; i < e; i++)
            if (add(b, 0, pt[i], i) < 0) return -10;
        double t = now_ms();
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        *proc_ms += now_ms() - t;
        if (rc != 0) return rc;
        for (int i = s; i < e && i + 1 < np; i++) *lp += logprob(llama_get_logits_ith(ctx, i - s), tmp, nv, pt[i + 1]);
    }
    return 0;
}

// One judge pass: `rows` rows that share the prompt, each fed `toks` new tokens, with every new position scored.
// Tokens go in position by position (every row's token t before any token t + 1), `chunk` to a call.
static int judge_pass(struct llama_context *ctx, struct llama_batch_ext *b, const llama_token *pt, int np, int nv,
                      float *tmp, int chunk, int rows, int toks, double *ms, double *proc_ms) {
    llama_memory_t memory = llama_get_memory(ctx);
    for (int r = 1; r <= rows; r++) llama_memory_seq_cp(memory, 0, r, -1, -1);
    double t0 = now_ms(), sink = 0;
    *proc_ms = 0;
    int total = rows * toks, k = 0, rc = 0;
    while (k < total && rc == 0) {
        llama_batch_ext_clear(b);
        int n = 0;
        for (; k < total && n < chunk; k++, n++) {
            int t = k / rows, r = 1 + k % rows;
            if (add(b, r, pt[(r * 37 + t * 11) % np], np + t) < 0) return -10;
        }
        double t = now_ms();
        rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
        *proc_ms += now_ms() - t;
        for (int i = 0; rc == 0 && i < n; i++) sink += logprob(llama_get_logits_ith(ctx, i), tmp, nv, pt[i % np]);
    }
    *ms = now_ms() - t0;
    for (int r = 1; r <= rows; r++) llama_memory_seq_rm(memory, r, -1, -1);
    return rc != 0 ? rc : isfinite(sink) ? 0 : -11;
}

static struct llama_context *make_context(struct llama_model *model, const setup_t *su, int threads) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = su->n_ctx;
    cp.n_batch = cp.n_ubatch = su->chunk;
    // llama.cpp keeps a logits row of the whole vocabulary for each sequence (llama-context.cpp, output_reserve), so
    // the buffer holds max(chunk, SEQS) rows: 12.6 MB for SEQS = 64 and a vocabulary of 49,152.
    cp.n_seq_max = SEQS;
    cp.n_outputs_max = SEQS > su->chunk ? SEQS : su->chunk;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = su->kv;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // an 8-bit V cache needs it
    cp.kv_unified = true;  // one pool of cells: the rows share the prompt's cells
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    return llama_init_from_model(model, cp);
}

static void sort3(double *v) {
    for (int i = 0; i < REPS; i++)
        for (int j = i + 1; j < REPS; j++)
            if (v[j] < v[i]) { double t = v[i]; v[i] = v[j]; v[j] = t; }
}

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)user;
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

int judge_probe_run(const char *model_path, const char *text, int setups, judge_probe_emit emit, void *user) {
    out_t o = {emit, user, {0}};
    mem_t m = mem();
    llama_log_set(quiet, NULL);
    llama_backend_init();
    char sys[1024];
    snprintf(sys, sizeof sys, "%s", llama_print_system_info());
    for (char *c = sys; *c; c++)
        if (*c == '"' || *c == '\\' || *c == '\n') *c = ' ';
    emitf(&o, "{\"stage\":\"start\",\"setups\":%d," MEMFMT ",\"system\":\"%s\"}", setups, MEMARGS(m), sys);

    // The weights stay in the mapped file: no repacking, which would copy them into the footprint.
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    double t0 = now_ms();
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    double ms = now_ms() - t0;
    m = mem();
    if (!model) {
        emitf(&o, "{\"stage\":\"load\",\"error\":\"the model did not load\"," MEMFMT "}", MEMARGS(m));
        return 1;
    }
    int layers = llama_model_n_layer(model), kv_heads = llama_model_n_head_kv(model);
    int head_dim = llama_model_n_embd(model) / llama_model_n_head(model);
    double kv_kib = 2.0 * layers * kv_heads * head_dim * 2 / 1024;  // keys and values per token, f16
    emitf(&o, "{\"stage\":\"load\",\"ms\":%.1f,\"model_mb\":%.1f,\"params_m\":%.1f,\"kv_kib_per_token\":%.1f," MEMFMT "}",
          ms, mib((double)llama_model_size(model)), llama_model_n_params(model) / 1e6, kv_kib, MEMARGS(m));

    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    int nv = llama_vocab_n_tokens(vocab), cap = (int)strlen(text) + 16;
    llama_token *pt = malloc(sizeof *pt * cap);
    float *tmp = malloc(sizeof *tmp * nv);
    int ntext = llama_tokenize(vocab, text, (int)strlen(text), pt, cap, false, false);

    static const int shapes[][2] = {{9, 4}, {22, 5}, {50, 5}, {16, 12}};
    static const int threads[] = {2, 4, 6};
    int failed = 0;
    for (int ui = 0; ui < 2 && !failed; ui++) {
        if (!(setups & (1 << ui))) continue;
        const setup_t *su = &SETUPS[ui];
        int np = ntext < su->prompt ? ntext : su->prompt;
        // The cache, the logits rows and a margin for the compute buffers (about 8 MB on the Mac).
        double kv = kv_kib * su->n_ctx / 1024 * (su->kv == GGML_TYPE_F16 ? 1.0 : 34.0 / 64.0);
        double need = kv + mib(4.0 * (SEQS > su->chunk ? SEQS : su->chunk) * nv) + 24;
        m = mem();
        if (m.left > 0 && m.left < need) {
            emitf(&o, "{\"stage\":\"context\",\"setup\":\"%s\",\"skipped\":\"needs about %.0f MB\"," MEMFMT "}",
                  su->name, need, MEMARGS(m));
            break;
        }
        t0 = now_ms();
        struct llama_context *ctx = make_context(model, su, 2);
        ms = now_ms() - t0;
        m = mem();
        if (!ctx || np < 16) {
            emitf(&o, "{\"stage\":\"context\",\"setup\":\"%s\",\"error\":\"%s\"," MEMFMT "}", su->name,
                  ctx ? "too few tokens" : "no context", MEMARGS(m));
            failed = 2;
            break;
        }
        emitf(&o, "{\"stage\":\"context\",\"setup\":\"%s\",\"n_ctx\":%d,\"chunk\":%d,\"kv\":\"%s\",\"kv_mb\":%.1f,"
              "\"ms\":%.1f," MEMFMT "}", su->name, su->n_ctx, su->chunk, ggml_type_name(su->kv), kv, ms, MEMARGS(m));
        struct llama_batch_ext *b = llama_batch_ext_init(ctx);

        // The prompt: the text before the message. The first pass over the weights also faults their pages in.
        double lp, proc;
        t0 = now_ms();
        int rc = run_prompt(ctx, b, pt, np, nv, tmp, su->chunk, &lp, &proc);
        ms = now_ms() - t0;
        m = mem();
        emitf(&o, "{\"stage\":\"prompt\",\"setup\":\"%s\",\"rc\":%d,\"tokens\":%d,\"first\":[%d,%d,%d,%d,%d,%d],"
              "\"logprob_sum\":%.4f,\"ms\":%.1f,\"process_ms\":%.1f," MEMFMT "}", su->name, rc, np, pt[0], pt[1],
              pt[2], pt[3], pt[4], pt[5], lp, ms, proc, MEMARGS(m));
        for (int ti = 0; ti < 3 && rc == 0; ti++) {
            llama_set_n_threads(ctx, threads[ti], threads[ti]);
            for (int si = 0; si < 4 && rc == 0; si++) {
                double t[REPS], p[REPS];
                for (int r = 0; r < REPS && rc == 0; r++)
                    rc = judge_pass(ctx, b, pt, np, nv, tmp, su->chunk, shapes[si][0], shapes[si][1], &t[r], &p[r]);
                if (rc != 0) break;
                sort3(t);
                sort3(p);
                m = mem();
                emitf(&o, "{\"stage\":\"pass\",\"setup\":\"%s\",\"threads\":%d,\"rows\":%d,\"tokens\":%d,\"ms\":%.1f,"
                      "\"ms_min\":%.1f,\"ms_max\":%.1f,\"process_ms\":%.1f," MEMFMT "}", su->name, threads[ti],
                      shapes[si][0], shapes[si][1], t[1], t[0], t[2], p[1], MEMARGS(m));
            }
        }
        if (rc != 0) {
            emitf(&o, "{\"stage\":\"error\",\"setup\":\"%s\",\"rc\":%d}", su->name, rc);
            failed = 3;
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
        m = mem();
        emitf(&o, "{\"stage\":\"freed\",\"setup\":\"%s\"," MEMFMT "}", su->name, MEMARGS(m));
    }

    llama_model_free(model);
    llama_backend_free();
    free(pt);
    free(tmp);
    m = mem();
    emitf(&o, "{\"stage\":\"end\"," MEMFMT "}", MEMARGS(m));
    return failed;
}

#ifdef JUDGE_PROBE_MAIN
static void print_line(const char *line, void *user) {
    (void)user;
    printf("%s\n", line);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf TEXT.txt [SETUPS]\n", argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = calloc(n + 1, 1);
    if (fread(text, 1, n, f) != (size_t)n) return 2;
    fclose(f);
    return judge_probe_run(argv[1], text, argc > 3 ? atoi(argv[3]) : JUDGE_PROBE_LEAN | JUDGE_PROBE_FULL, print_line, NULL);
}
#endif
