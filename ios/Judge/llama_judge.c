// The judge on llama.cpp (llama_judge.h). The setup follows the judge probe (ios/Probe/judge_probe.c): weights in a
// mapped file with no repacking, flash attention, one unified cache, and no GPU.

#include "llama_judge.h"

#include "ggml-cpu.h"
#include "gguf.h"
#include "llama.h"

#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <unistd.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct llama_judge {
    struct llama_model *model;
    struct llama_context *ctx;
    struct llama_batch_ext *batch;
    int n_vocab, n_batch, n_embd;
    struct ggml_threadpool *pool;
    // The output weights (Q8_0), mapped from the GGUF file: n_vocab rows of n_embd / 32 blocks.
    const void *map;
    size_t map_size;
    const struct lj_block *out_w;
    float *tmp;  // scratch of n_vocab floats
};

// ggml's Q8_0 block: a scale and 32 values.
struct lj_block {
    _Float16 d;
    int8_t qs[32];
};

// The output weights' place in the file, or NULL if they are not Q8_0 (then a row cannot be a compact state).
static const struct lj_block *map_output(llama_judge *j, const char *gguf) {
    struct gguf_init_params gp = {.no_alloc = true, .ctx = NULL};
    struct gguf_context *g = gguf_init_from_file(gguf, gp);
    if (!g) return NULL;
    int64_t t = gguf_find_tensor(g, "output.weight");
    if (t < 0) t = gguf_find_tensor(g, "token_embd.weight");
    const struct lj_block *w = NULL;
    if (t >= 0 && gguf_get_tensor_type(g, t) == GGML_TYPE_Q8_0) {
        size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, t);
        int fd = open(gguf, O_RDONLY);
        if (fd >= 0) {
            off_t size = lseek(fd, 0, SEEK_END);
            void *m = mmap(NULL, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (m != MAP_FAILED) {
                j->map = m;
                j->map_size = (size_t)size;
                w = (const struct lj_block *)((const char *)m + off);
            }
        }
    }
    gguf_free(g);
    return w;
}

static void quiet(enum ggml_log_level level, const char *text, void *user) {
    (void)user;
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

llama_judge *lj_open(const char *gguf, int n_ctx, int n_seq, int n_batch, int kv_q8, int threads) {
    return lj_open2(gguf, n_ctx, n_seq, n_batch, kv_q8, threads, 1);
}

llama_judge *lj_open2(const char *gguf, int n_ctx, int n_seq, int n_batch, int kv_q8, int threads, int states) {
    llama_log_set(quiet, NULL);
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_OFF;
    mp.use_extra_bufts = false;  // no repacking: it would copy the weights into the footprint
    struct llama_model *model = llama_model_load_from_file(gguf, mp);
    if (!model) return NULL;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = n_batch;
    cp.n_seq_max = n_seq;
    // A logits row of the whole vocabulary for each output of a call. scripts/build_llama.sh removes llama.cpp's
    // extra row per sequence.
    cp.n_outputs_max = n_batch;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;  // an 8-bit V cache needs it
    cp.kv_unified = true;  // one pool of cells: a row shares its parent's cells
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.no_perf = true;
    // The last hidden state comes out with the logits: a judge row keeps it, not a row of the whole vocabulary.
    // llama.cpp then gives an output for every token of a call.
    cp.embeddings = states != 0;
    cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        llama_model_free(model);
        return NULL;
    }
    llama_judge *j = calloc(1, sizeof *j);
    j->model = model;
    j->ctx = ctx;
    j->batch = llama_batch_ext_init(ctx);
    j->n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    j->n_batch = n_batch;
    j->n_embd = llama_model_n_embd(model);
    j->tmp = malloc(sizeof(float) * (size_t)j->n_vocab);
    j->out_w = states && j->n_embd % 32 == 0 ? map_output(j, gguf) : NULL;
    return j;
}

int lj_set_lora(llama_judge *j, const char *path, float scale) {
    struct llama_adapter_lora *a = llama_adapter_lora_init(j->model, path);
    if (!a) return -1;
    return llama_set_adapters_lora(j->ctx, &a, 1, &scale) ? -2 : 0;
}

void lj_close(llama_judge *j) {
    if (!j) return;
    llama_batch_ext_free(j->batch);
    llama_free(j->ctx);
    if (j->pool) ggml_threadpool_free(j->pool);
    free(j->tmp);
    if (j->map) munmap((void *)j->map, j->map_size);
    llama_model_free(j->model);
    free(j);
}

int lj_n_vocab(const llama_judge *j) { return j->n_vocab; }

const char *lj_weights(const llama_judge *j) { return llama_ftype_name(llama_model_ftype(j->model)); }

int lj_decode(llama_judge *j, int n, const int32_t *tok, const int32_t *seq, const int32_t *pos, const int8_t *want,
              float *out) {
    size_t row = (size_t)j->n_vocab;
    for (int s = 0; s < n; s += j->n_batch) {
        int e = s + j->n_batch < n ? s + j->n_batch : n;
        llama_batch_ext_clear(j->batch);
        for (int i = s; i < e; i++) {
            int idx = llama_batch_ext_add_token(j->batch, seq[i], tok[i]);
            if (idx < 0) return -100 + idx;
            llama_pos p = pos[i];
            llama_batch_ext_set_pos(j->batch, idx, &p);
            llama_batch_ext_set_output_logits(j->batch, idx, want[i] != 0);
        }
        int rc = llama_process(j->ctx, LLAMA_PROCESS_TYPE_DECODE, j->batch);
        if (rc != 0) return rc;
        for (int i = s; i < e; i++) {
            if (!want[i]) continue;
            memcpy(out, llama_get_logits_ith(j->ctx, i - s), row * sizeof(float));
            out += row;
        }
    }
    return 0;
}

void lj_seq_cp(llama_judge *j, int src, int dst) { llama_memory_seq_cp(llama_get_memory(j->ctx), src, dst, -1, -1); }

void lj_seq_rm(llama_judge *j, int seq) { llama_memory_seq_rm(llama_get_memory(j->ctx), seq, -1, -1); }

void lj_clear(llama_judge *j) { llama_memory_clear(llama_get_memory(j->ctx), false); }

int lj_tokenize(const llama_judge *j, const char *text, int n_bytes, int32_t *out, int max) {
    return llama_tokenize(llama_model_get_vocab(j->model), text, n_bytes, out, max, false, false);
}

extern int kb_barrier_spins;  // the patched ggml-cpu.c (scripts/build_llama.sh)
void lj_set_barrier_spins(int n) { kb_barrier_spins = n; }
int lj_barrier_spins(void) { return kb_barrier_spins; }

int lj_keep_pool(llama_judge *j, int threads, int poll) {
    if (j->pool) return 0;
    struct ggml_threadpool_params tpp = ggml_threadpool_params_default(threads);
    tpp.poll = (uint32_t)poll;
    j->pool = ggml_threadpool_new(&tpp);
    if (!j->pool) return 1;
    llama_attach_threadpool(j->ctx, j->pool, j->pool);
    return 0;
}

// A row's state: the log-sum-exp of its logits, then the last hidden state as ggml quantizes it for the output
// layer (Q8_0: a scale per 32 values). llama.cpp's own logits come back exactly from it.
int lj_state_bytes(const llama_judge *j) { return j->out_w ? 4 + j->n_embd / 32 * 2 + j->n_embd : 0; }

// log(sum(exp(lg))) over the vocabulary, with Accelerate: it runs once for each token fed.
static float log_sum_exp(const float *lg, int n, float *tmp) {
    float top;
    vDSP_maxv(lg, 1, &top, (vDSP_Length)n);
    float neg = -top, sum;
    vDSP_vsadd(lg, 1, &neg, tmp, 1, (vDSP_Length)n);
    vvexpf(tmp, tmp, &n);
    vDSP_sve(tmp, 1, &sum, (vDSP_Length)n);
    return top + logf(sum);
}

static void pack_state(const llama_judge *j, const float *h, float lse, unsigned char *out) {
    int nb = j->n_embd / 32;
    _Float16 *d = (_Float16 *)(out + 4);
    int8_t *q = (int8_t *)(out + 4 + 2 * nb);
    memcpy(out, &lse, 4);
    for (int k = 0; k < nb; k++) {  // ggml's quantize_row_q8_0
        float amax = 0;
        for (int i = 0; i < 32; i++) {
            float v = fabsf(h[k * 32 + i]);
            if (v > amax) amax = v;
        }
        float scale = amax / 127, inv = scale ? 1.0f / scale : 0;
        d[k] = (_Float16)scale;
        for (int i = 0; i < 32; i++) q[k * 32 + i] = (int8_t)roundf(h[k * 32 + i] * inv);
    }
}

float lj_state_logp(const llama_judge *j, const unsigned char *state, int tok) {
    int nb = j->n_embd / 32;
    float lse;
    memcpy(&lse, state, 4);
    const _Float16 *d = (const _Float16 *)(state + 4);
    const int8_t *q = (const int8_t *)(state + 4 + 2 * nb);
    const struct lj_block *r = j->out_w + (size_t)tok * nb;
    float logit = 0;
    for (int k = 0; k < nb; k++) {
        int si = 0;
        for (int i = 0; i < 32; i++) si += q[k * 32 + i] * r[k].qs[i];
        logit += (float)r[k].d * (float)d[k] * (float)si;
    }
    return logit - lse;
}

int lj_feed(llama_judge *j, int n, const int32_t *tok, const int32_t *seq, const int32_t *pos, const int32_t *ask,
            float *logp, const int8_t *keep, unsigned char *states) {
    int sb = lj_state_bytes(j);
    if (!sb) return -200;
    for (int s = 0; s < n; s += j->n_batch) {
        int e = s + j->n_batch < n ? s + j->n_batch : n;
        llama_batch_ext_clear(j->batch);
        for (int i = s; i < e; i++) {
            int idx = llama_batch_ext_add_token(j->batch, seq[i], tok[i]);
            if (idx < 0) return -100 + idx;
            llama_pos p = pos[i];
            llama_batch_ext_set_pos(j->batch, idx, &p);
            llama_batch_ext_set_output_logits(j->batch, idx, true);
        }
        int rc = llama_process(j->ctx, LLAMA_PROCESS_TYPE_DECODE, j->batch);
        if (rc != 0) return rc;
        for (int i = s; i < e; i++) {
            if (ask[i] < 0 && !keep[i]) continue;
            const float *lg = llama_get_logits_ith(j->ctx, i - s);
            float lse = log_sum_exp(lg, j->n_vocab, j->tmp);
            if (ask[i] >= 0) logp[i] = lg[ask[i]] - lse;
            if (keep[i]) {
                pack_state(j, llama_get_embeddings_ith(j->ctx, i - s), lse, states);
                states += sb;
            }
        }
    }
    return 0;
}
