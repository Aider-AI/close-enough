// The judge probe (v2 and v3): replays the judge's calls per touch from a trace, with the real gaps between touches,
// and times each touch as the keyboard's judge would run it. It is in no build now: it is a benchmark of the judge
// on the phone, kept for reference.
//
// The trace comes from the Mac: logged phone messages, replayed through kb/decoder.py, with kb/judge_llama.py's
// `trace` on. It keeps no text and no token ids. The trace is cut into windows of a few touches. Each window first
// rebuilds the judge's rows as it found them, untimed. The setup follows the judge (ios/Judge/llama_judge.c):
// weights in a mapped file with no repacking, flash attention, one unified cache, no GPU.
// A touch's time covers its llama.cpp calls and the log-softmax of every output row with Accelerate, as
// kb/judge_llama.py computes them. The tokens are stand-ins, because the work does not depend on which tokens they
// are. The rows, the positions and the order of the calls are the decoder's, so the cache has the same layout.
//
// Version 3 adds levers on the time per llama.cpp call (judge_replay.h): a thread pool that the context keeps, the
// thread's QoS, a warm-up spin before each touch, and gaps per setup. Each window's line holds its clock time.
//
// Test builds of the keyboard ran it from ios/Probe/Probe.swift, which now uses the one-request calls at the end
// (judge_session_open). The same file builds as a command for the Mac:
//   xcrun clang -O2 -DJUDGE_REPLAY_MAIN -Ivendor/llama.cpp/include -Ivendor/llama.cpp/ggml/include -Iios/Probe \
//     ios/Probe/judge_replay.c vendor/build/macosx/libllama.a -framework Accelerate -lc++ -o judge_replay
//   ./judge_replay TRACE.txt NOGAPS COLD MODEL.gguf:THREADS:N_BATCH:POOL:POLL:QOS:WARM_MS:GAPS ...
// NOGAPS 1 runs every setup back to back, whatever its GAPS. COLD is cold_tokens. With -DJUDGE_REPLAY_CHECK, each
// feed first checks that every parent row holds the cells up to the length that the trace gives it, and that every
// new row is empty.

#include "judge_replay.h"

#include "ggml-cpu.h"
#include "llama.h"

#include <Accelerate/Accelerate.h>
#include <pthread/qos.h>
#include <TargetConditionals.h>
#include <mach/mach.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if TARGET_OS_IOS
#include <os/proc.h>
#endif

enum { GAP_CAP_MS = 1000, MAX_SETUPS = 6, WARM_TOKENS = 16 };

// ---- output: one JSON line at a time, of any length
typedef struct {
    judge_probe_emit emit;
    void *user;
    char *buf;
    size_t cap, len;
} out_t;

static void put(out_t *o, const char *fmt, ...) {
    for (;;) {
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(o->buf + o->len, o->cap - o->len, fmt, ap);
        va_end(ap);
        if (n < 0) return;
        if (o->len + (size_t)n < o->cap) {
            o->len += (size_t)n;
            return;
        }
        o->cap = 2 * (o->cap + (size_t)n);
        o->buf = realloc(o->buf, o->cap);
    }
}

static void flush(out_t *o) {
    o->emit(o->buf, o->user);
    o->len = 0;
    o->buf[0] = 0;
}

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static double unix_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

// Waits until `target` (now_ms). With `spin_ms`, it sleeps until spin_ms before the target, then spins: the
// warm-up that a touch-down could start, so that the cores' clock is up when the decode starts.
static void wait_until(double target, int spin_ms) {
    double now = now_ms();
    double wake = target - (spin_ms > 0 ? spin_ms : 0);
    if (wake > now) usleep((useconds_t)((wake - now) * 1000));
    if (spin_ms > 0) {
        volatile unsigned long x = 0;
        while (now_ms() < target) x++;
    } else if (target > now_ms()) {
        usleep((useconds_t)((target - now_ms()) * 1000));
    }
}

static void set_qos(int qos) {
    if (qos == 1) pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    if (qos == 2) pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
}

static double mib(double b) { return b / 1048576.0; }

// The footprint that iOS holds to the limit, its peak, and the memory left before iOS stops the process (0 on the
// Mac). As in judge_probe.c.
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

// ---- the trace, as one array of ints. Records: N run message | T gap final mac_us mac_judge_us | P tokens |
// F k (parent row length tokens) x k | R k row x k
typedef struct {
    int *v;
    size_t n, cap;
} ivec;

static void push(ivec *a, long x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? 2 * a->cap : 1 << 16;
        a->v = realloc(a->v, a->cap * sizeof *a->v);
    }
    a->v[a->n++] = (int)x;
}

static size_t rec_len(const int *v) {
    switch (v[0]) {
    case 'N': return 3;
    case 'T': return 5;
    case 'P': return 2;
    case 'F': return 2 + 4 * (size_t)v[1];
    case 'R': return 2 + (size_t)v[1];
    }
    return 0;
}

static int parse(const char *text, ivec *a, int *seqs, int *ctx, int *runs, int *touches) {
    if (sscanf(text, "judge-trace 2 %d %d %d %d", seqs, ctx, runs, touches) != 4) return 1;
    for (const char *p = strchr(text, '\n'); p && p[1]; p = strchr(p + 1, '\n')) {
        const char *q = p + 2;
        char *e;
        int c = p[1];
        push(a, c);
        switch (c) {
        case 'N':
            push(a, strtol(q, &e, 10));
            push(a, strtol(e, &e, 10));
            break;
        case 'T':
            push(a, strtol(q, &e, 10));
            push(a, strtol(e, &e, 10));
            push(a, lround(1000 * strtod(e, &e)));
            push(a, lround(1000 * strtod(e, &e)));
            break;
        case 'P':
            push(a, strtol(q, &e, 10));
            break;
        case 'F':
        case 'R': {
            long k = strtol(q, &e, 10);
            push(a, k);
            for (long i = 0; i < (c == 'F' ? 4 * k : k); i++) push(a, strtol(e, &e, 10));
            break;
        }
        default:
            return 2;
        }
        if (*e != '\n' && *e != 0) return 3;  // the line had more fields than its record
    }
    return 0;
}

// ---- the replay
typedef struct {
    struct llama_context *ctx;
    struct ggml_threadpool *pool;  // the setup's own thread pool, or NULL
    struct llama_batch_ext *b;
    llama_memory_t mem;
    int n_batch, nv, prompt;
    float *row, *tmp;  // a kept log-softmax row; scratch
    int *seq, *pos;
    signed char *want, *keep;
    int room;
    double proc_ms;  // time inside llama_process, this touch
    int tokens;      // tokens fed, this touch
} rp_t;

static void grow(rp_t *r, int n) {
    if (n <= r->room) return;
    r->room = 2 * n;
    r->seq = realloc(r->seq, sizeof *r->seq * r->room);
    r->pos = realloc(r->pos, sizeof *r->pos * r->room);
    r->want = realloc(r->want, r->room);
    r->keep = realloc(r->keep, r->room);
}

// log of the sum of exp over one row of logits, with Accelerate.
static float lse(const float *lg, float *tmp, int nv) {
    float top, neg, sum;
    vDSP_maxv(lg, 1, &top, nv);
    neg = -top;
    vDSP_vsadd(lg, 1, &neg, tmp, 1, nv);
    int n = nv;
    vvexpf(tmp, tmp, &n);
    vDSP_sve(tmp, 1, &sum, nv);
    return top + logf(sum);
}

// Feeds r->seq/pos for n tokens, n_batch to a call. Each wanted output gets its log-softmax normalizer; a kept one
// also gets its whole log-softmax row, as the judge stores a row's next-token scores.
static int run_tokens(rp_t *r, int n) {
    for (int s = 0; s < n; s += r->n_batch) {
        int e = s + r->n_batch < n ? s + r->n_batch : n;
        llama_batch_ext_clear(r->b);
        for (int i = s; i < e; i++) {
            llama_token tok = 1000 + (r->pos[i] * 7 + r->seq[i] * 13) % 20000;
            int idx = llama_batch_ext_add_token(r->b, r->seq[i], tok);
            if (idx < 0) return -100 + idx;
            llama_pos p = r->pos[i];
            llama_batch_ext_set_pos(r->b, idx, &p);
            llama_batch_ext_set_output_logits(r->b, idx, r->want[i] != 0);
        }
        double t = now_ms();
        int rc = llama_process(r->ctx, LLAMA_PROCESS_TYPE_DECODE, r->b);
        r->proc_ms += now_ms() - t;
        if (rc != 0) return rc;
        for (int i = s; i < e; i++) {
            if (!r->want[i]) continue;
            const float *lg = llama_get_logits_ith(r->ctx, i - s);
            float l = -lse(lg, r->tmp, r->nv);
            if (r->keep[i]) vDSP_vsadd(lg, 1, &l, r->row, 1, r->nv);
        }
        r->tokens += e - s;
    }
    return 0;
}

static int do_prompt(rp_t *r, int n) {
    llama_memory_clear(r->mem, false);
    r->prompt = n;
    grow(r, n);
    for (int i = 0; i < n; i++) {
        r->seq[i] = 0;
        r->pos[i] = i;
        r->want[i] = r->keep[i] = i == n - 1;
    }
    return run_tokens(r, n);
}

static int do_feed(rp_t *r, int k, const int *q4) {
    int n = 0;
    for (int i = 0; i < k; i++) n += q4[4 * i + 3];
#ifdef JUDGE_REPLAY_CHECK
    for (int i = 0; i < k; i++) {
        int p = q4[4 * i], c = q4[4 * i + 1], l = q4[4 * i + 2];
        if (llama_memory_seq_pos_max(r->mem, p) != r->prompt + l - 1) return -200;
        if (c != p && llama_memory_seq_pos_max(r->mem, c) != -1) return -201;
    }
#endif
    grow(r, n);
    for (int i = 0; i < k; i++) llama_memory_seq_cp(r->mem, q4[4 * i], q4[4 * i + 1], -1, -1);
    for (int i = 0, t = 0; i < k; i++) {
        int c = q4[4 * i + 1], l = q4[4 * i + 2], q = q4[4 * i + 3];
        for (int j = 0; j < q; j++, t++) {
            r->seq[t] = c;
            r->pos[t] = r->prompt + l + j;
            r->want[t] = 1;
            r->keep[t] = j == q - 1;
        }
    }
    return run_tokens(r, n);
}

static int do_op(rp_t *r, const int *v) {
    switch (v[0]) {
    case 'P': return do_prompt(r, v[1]);
    case 'F': return do_feed(r, v[1], v + 2);
    case 'R':
        for (int i = 0; i < v[1]; i++) llama_memory_seq_rm(r->mem, v[2 + i], -1, -1);
        return 0;
    }
    return -3;
}

// Replays one window (the records v[s, e)) and emits one line with a row per touch:
// [gap, final, mac_ms, mac_judge_ms, ms, process_ms, tokens, late_ms, rc]. `late_ms` is how much later than its
// gap the touch began, because the touch before it was still running. The rebuild before the first touch is not
// timed with the touches, and the first touch waits its gap after it.
static int replay_run(rp_t *r, const int *v, size_t s, size_t e, const judge_replay_setup *su, out_t *o, int setup,
                      double *last_end) {
    size_t k = s + 3;
    int first = 1, rc = 0, gaps = su->gaps;
    double tp = now_ms(), t_unix = unix_s();
    while (k < e && rc == 0 && v[k] != 'T') {
        rc = do_op(r, v + k);
        k += rec_len(v + k);
    }
    *last_end = now_ms();
    put(o, "{\"stage\":\"run\",\"setup\":%d,\"run\":%d,\"message\":%d,\"t\":%.3f,\"rebuild_ms\":%.1f,"
        "\"rebuild_rc\":%d,\"touches\":[", setup, v[s + 1], v[s + 2], t_unix, *last_end - tp, rc);
    double prev_start = *last_end;
    while (k < e && rc == 0 && v[k] == 'T') {
        int gap = v[k + 1], fin = v[k + 2], mac_us = v[k + 3], macj_us = v[k + 4];
        k += 5;
        int wait = gap < 0 || gap > GAP_CAP_MS ? GAP_CAP_MS : gap;
        double target = (gap < 0 || first ? *last_end : prev_start) + wait;
        if (!gaps) target = now_ms();
        wait_until(target, gaps ? su->warm_ms : 0);
        double t0 = now_ms();
        r->proc_ms = 0;
        r->tokens = 0;
        while (k < e && rc == 0 && v[k] != 'T') {
            rc = do_op(r, v + k);
            k += rec_len(v + k);
        }
        double t1 = now_ms();
        put(o, "%s[%d,%d,%.3f,%.3f,%.2f,%.2f,%d,%.1f,%d]", first ? "" : ",", gap, fin, mac_us / 1000.0,
            macj_us / 1000.0, t1 - t0, r->proc_ms, r->tokens, t0 - target > 0 ? t0 - target : 0.0, rc);
        first = 0;
        prev_start = t0;
        *last_end = t1;
    }
    mem_t m = mem();
    put(o, "],\"rc\":%d," MEMFMT "}", rc, MEMARGS(m));
    flush(o);
    return rc;
}

static struct llama_context *make_context(struct llama_model *model, int n_ctx, int n_seq,
                                          const judge_replay_setup *su) {
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = su->n_batch;
    cp.n_seq_max = n_seq;
    // A logits row of the whole vocabulary for each output of a call. scripts/build_llama.sh removes llama.cpp's
    // extra row per sequence.
    cp.n_outputs_max = su->n_batch;
    cp.n_threads = cp.n_threads_batch = su->threads;
    cp.type_k = cp.type_v = su->kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // an 8-bit V cache needs it
    cp.kv_unified = true;  // one pool of cells: a row shares its parent's cells
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    return llama_init_from_model(model, cp);
}

// A thread pool that the context keeps for its life, made on the calling thread, so that its threads take its QoS.
static struct ggml_threadpool *make_pool(struct llama_context *ctx, const judge_replay_setup *su) {
    if (!su->pool) return NULL;
    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(su->threads);
    tpp.poll = (uint32_t)su->poll;
    struct ggml_threadpool *tp = ggml_threadpool_new(&tpp);
    if (tp) llama_attach_threadpool(ctx, tp, tp);
    return tp;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)user;
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

static const char *base(const char *path) {
    const char *b = strrchr(path, '/');
    return b ? b + 1 : path;
}

int judge_replay_run(const char *trace, const judge_replay_setup *setups, int n_setups, int round, int cold_tokens,
                     judge_probe_emit emit, void *user) {
    out_t o = {emit, user, malloc(4096), 4096, 0};
    o.buf[0] = 0;
    llama_log_set(quiet, NULL);
    llama_backend_init();
    ivec a = {0};
    int seqs = 0, n_ctx = 0, runs = 0, touches = 0, failed = 0;
    int prc = parse(trace, &a, &seqs, &n_ctx, &runs, &touches);
    if (prc != 0 || n_setups < 1 || n_setups > MAX_SETUPS || round < 1) {
        put(&o, "{\"stage\":\"start\",\"error\":\"bad input (parse %d, setups %d)\"}", prc, n_setups);
        flush(&o);
        free(o.buf);
        free(a.v);
        return 1;
    }
    size_t *starts = malloc(sizeof *starts * (a.n + 1));
    int nr = 0;
    for (size_t k = 0; k < a.n; k += rec_len(a.v + k))
        if (a.v[k] == 'N') starts[nr++] = k;
    starts[nr] = a.n;

    char sys[1024];
    snprintf(sys, sizeof sys, "%s", llama_print_system_info());
    for (char *c = sys; *c; c++)
        if (*c == '"' || *c == '\\' || *c == '\n') *c = ' ';
    mem_t m = mem();
    put(&o, "{\"stage\":\"start\",\"version\":3,\"runs\":%d,\"touches\":%d,\"seqs\":%d,\"n_ctx\":%d,"
        "\"round\":%d,\"cold_tokens\":%d,\"t\":%.3f,\"setups\":[", nr, touches, seqs, n_ctx, round, cold_tokens,
        unix_s());
    for (int s = 0; s < n_setups; s++)
        put(&o, "%s{\"model\":\"%s\",\"threads\":%d,\"n_batch\":%d,\"kv\":\"%s\",\"pool\":%d,\"poll\":%d,"
            "\"qos\":%d,\"warm_ms\":%d,\"gaps\":%d}", s ? "," : "", base(setups[s].model), setups[s].threads,
            setups[s].n_batch, setups[s].kv_q8 ? "q8_0" : "f16", setups[s].pool, setups[s].poll, setups[s].qos,
            setups[s].warm_ms, setups[s].gaps);
    put(&o, "]," MEMFMT ",\"system\":\"%s\"}", MEMARGS(m), sys);
    flush(&o);

    // The weights stay in their mapped files: no repacking, which would copy them into the footprint.
    struct llama_model *models[MAX_SETUPS] = {0};
    for (int s = 0; s < n_setups && !failed; s++) {
        for (int t = 0; t < s; t++)
            if (!strcmp(setups[t].model, setups[s].model)) models[s] = models[t];
        if (models[s]) continue;
        struct llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
        mp.use_extra_bufts = false;
        double t0 = now_ms();
        models[s] = llama_model_load_from_file(setups[s].model, mp);
        m = mem();
        put(&o, "{\"stage\":\"load\",\"setup\":%d,\"ok\":%d,\"ms\":%.1f," MEMFMT "}", s, models[s] != NULL,
            now_ms() - t0, MEMARGS(m));
        flush(&o);
        if (!models[s]) failed = 2;
    }

    rp_t r = {0};
    int nv = failed ? 0 : llama_vocab_n_tokens(llama_model_get_vocab(models[0]));
    r.nv = nv;
    r.tmp = malloc(sizeof(float) * (nv ? nv : 1));
    r.row = malloc(sizeof(float) * (nv ? nv : 1));
    double last_end = now_ms();
    int seen[MAX_SETUPS] = {0};  // whether the setup has had its first context: that one times a cold start
    for (int r0 = 0; r0 < nr && !failed; r0 += round) {
        int r1 = r0 + round < nr ? r0 + round : nr;
        for (int si = 0; si < n_setups && !failed; si++) {
            int s = (r0 / round) % 2 ? n_setups - 1 - si : si;  // alternate the order, so that heat hits both
            const judge_replay_setup *su = &setups[s];
            struct llama_model *model = models[s];
            int layers = llama_model_n_layer(model), kv_heads = llama_model_n_head_kv(model);
            int head_dim = llama_model_n_embd(model) / llama_model_n_head(model);
            double kv = mib(2.0 * layers * kv_heads * head_dim * (su->kv_q8 ? 34.0 / 32.0 : 2.0) * n_ctx);
            double need = kv + mib(4.0 * su->n_batch * nv) + 24;
            m = mem();
            if (m.left > 0 && m.left < need) {
                put(&o, "{\"stage\":\"context\",\"setup\":%d,\"skipped\":\"needs about %.0f MB\"," MEMFMT "}", s, need,
                    MEMARGS(m));
                flush(&o);
                failed = 3;
                break;
            }
            set_qos(su->qos);
            double tc = now_ms();
            r.ctx = make_context(model, n_ctx, seqs, su);
            if (!r.ctx) {
                put(&o, "{\"stage\":\"context\",\"setup\":%d,\"error\":\"no context\"}", s);
                flush(&o);
                failed = 3;
                break;
            }
            r.pool = make_pool(r.ctx, su);
            r.b = llama_batch_ext_init(r.ctx);
            r.mem = llama_get_memory(r.ctx);
            r.n_batch = su->n_batch;
            double ctx_ms = now_ms() - tc, cold_ms = -1;
            int rc = 0;
            if (!seen[s] && cold_tokens > 0) {
                // The setup's first context: a prompt pass of a real length, timed, as after a cold start.
                double tq = now_ms();
                rc = do_prompt(&r, cold_tokens);
                cold_ms = now_ms() - tq;
            }
            seen[s] = 1;
            // A pass that is not timed: the keyboard's context would be warm.
            if (rc == 0) rc = do_prompt(&r, WARM_TOKENS);
            llama_memory_clear(r.mem, false);
            m = mem();
            put(&o, "{\"stage\":\"context\",\"setup\":%d,\"runs\":[%d,%d],\"kv_mb\":%.1f,\"ctx_ms\":%.1f,"
                "\"cold_ms\":%.1f,\"pool\":%d,\"warm_rc\":%d," MEMFMT "}", s, r0, r1, kv, ctx_ms, cold_ms,
                r.pool != NULL, rc, MEMARGS(m));
            flush(&o);
            for (int ri = r0; ri < r1 && !failed && rc == 0; ri++)
                if (replay_run(&r, a.v, starts[ri], starts[ri + 1], su, &o, s, &last_end) != 0) failed = 4;
            if (rc != 0) failed = 4;
            llama_batch_ext_free(r.b);
            llama_free(r.ctx);
            r.ctx = NULL;
            if (r.pool) ggml_threadpool_free(r.pool);
            r.pool = NULL;
        }
    }
    for (int s = 0; s < n_setups; s++) {
        int dup = 0;
        for (int t = 0; t < s; t++) dup |= models[t] == models[s];
        if (models[s] && !dup) llama_model_free(models[s]);
    }
    llama_backend_free();
    m = mem();
    put(&o, "{\"stage\":\"end\",\"failed\":%d," MEMFMT "}", failed, MEMARGS(m));
    flush(&o);
    free(o.buf);
    free(a.v);
    free(starts);
    free(r.tmp);
    free(r.row);
    free(r.seq);
    free(r.pos);
    free(r.want);
    free(r.keep);
    return failed;
}

// ---- one request at a time (probe v4): the caller runs its own work between the judge's requests
struct judge_session {
    struct llama_model *model;
    rp_t r;
};

judge_session *judge_session_open(const judge_replay_setup *su, int seqs, int n_ctx, double *load_ms, double *ctx_ms) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    judge_session *s = calloc(1, sizeof *s);
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;
    double t0 = now_ms();
    s->model = llama_model_load_from_file(su->model, mp);
    if (load_ms) *load_ms = now_ms() - t0;
    if (!s->model) { free(s); return NULL; }
    set_qos(su->qos);
    t0 = now_ms();
    rp_t *r = &s->r;
    r->ctx = make_context(s->model, n_ctx, seqs, su);
    if (!r->ctx) { llama_model_free(s->model); free(s); return NULL; }
    r->pool = make_pool(r->ctx, su);
    r->b = llama_batch_ext_init(r->ctx);
    r->mem = llama_get_memory(r->ctx);
    r->n_batch = su->n_batch;
    r->nv = llama_vocab_n_tokens(llama_model_get_vocab(s->model));
    r->tmp = malloc(sizeof(float) * r->nv);
    r->row = malloc(sizeof(float) * r->nv);
    do_prompt(r, WARM_TOKENS);  // a pass that is not timed: the keyboard's context would be warm
    llama_memory_clear(r->mem, false);
    if (ctx_ms) *ctx_ms = now_ms() - t0;
    return s;
}

int judge_session_ops(judge_session *s, const int *ops, int n, double *ms, int *tokens) {
    rp_t *r = &s->r;
    r->proc_ms = 0;
    r->tokens = 0;
    int rc = 0;
    double t0 = now_ms();
    for (int k = 0; k < n && rc == 0;) {
        size_t len = rec_len(ops + k);
        if (len == 0 || ops[k] == 'N' || ops[k] == 'T' || k + (int)len > n) { rc = -3; break; }
        rc = do_op(r, ops + k);
        k += (int)len;
    }
    if (ms) *ms = now_ms() - t0;
    if (tokens) *tokens = r->tokens;
    return rc;
}

void judge_session_close(judge_session *s) {
    if (!s) return;
    rp_t *r = &s->r;
    llama_batch_ext_free(r->b);
    llama_free(r->ctx);
    if (r->pool) ggml_threadpool_free(r->pool);
    llama_model_free(s->model);
    free(r->tmp); free(r->row); free(r->seq); free(r->pos); free(r->want); free(r->keep);
    free(s);
}

void judge_memory(double out[3]) {
    mem_t m = mem();
    out[0] = m.now; out[1] = m.peak; out[2] = m.left;
}

void judge_wait_until(double target_ms, int spin_ms) { wait_until(target_ms, spin_ms); }
double judge_now_ms(void) { return now_ms(); }

#ifdef JUDGE_REPLAY_MAIN
static void print_line(const char *line, void *user) {
    (void)user;
    printf("%s\n", line);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s TRACE.txt NOGAPS COLD MODEL.gguf:THREADS:N_BATCH:POOL:POLL:QOS:WARM_MS:GAPS ...\n",
                argv[0]);
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 2;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *text = calloc(n + 1, 1);
    if (fread(text, 1, n, f) != (size_t)n) return 2;
    fclose(f);
    judge_replay_setup su[MAX_SETUPS];
    int ns = 0, nogaps = atoi(argv[2]);
    for (int i = 4; i < argc && ns < MAX_SETUPS; i++) {
        char *spec = argv[i], *colon = strchr(spec, ':');
        if (!colon) return 2;
        *colon = 0;
        judge_replay_setup x = {spec, 0, 0, 1, 0, 0, 0, 0, 1};
        if (sscanf(colon + 1, "%d:%d:%d:%d:%d:%d:%d", &x.threads, &x.n_batch, &x.pool, &x.poll, &x.qos, &x.warm_ms,
                   &x.gaps) != 7)
            return 2;
        if (nogaps) x.gaps = 0;
        su[ns++] = x;
    }
    return judge_replay_run(text, su, ns, 4, atoi(argv[3]), print_line, NULL);
}
#endif
