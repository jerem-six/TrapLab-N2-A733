/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Neutrino-2 native engine: shared interfaces.
 * All vectors are f32, row-major [n tokens][width]. All matrices are row-major [rows = outputs][cols = inputs].
 * C11 with ARM NEON (kern.h); needs AArch64 with the dot-product extension. */
#ifndef N2E_H
#define N2E_H
#include <stddef.h>
#include <stdint.h>

enum {
    N2_D = 2304, N2_LAYERS = 24, N2_VISITS = 48, N2_HEADS = 24, N2_KVH = 8, N2_HD = 128, N2_DREL = 16,
    N2_RELX = 1024, N2_WINDOW = 1024, N2_QD = 3072, N2_KD = 1024, N2_NE = 128, N2_TOPK = 8, N2_INNER = 1152,
    N2_VOCAB = 200058, N2_CONV = 4, N2_GATE_RANK = 64
};

/* ---- ckpt.c ---- */
typedef struct {
    char name[96];               /* "layer|key" exactly as in assets/manifest.txt, e.g. "L00|dn::alpha" */
    char kind[12];               /* array, native, q8_g64, vocab */
    char dtype[8];               /* u1 i1 f2 f4 bf16 (bf16 only for kind native; q8_g64 has dtype q8) */
    int ndim;
    int64_t shape[3];
    size_t bytes;
    const uint8_t *data;         /* read-only, inside the memory map; may be unaligned */
} N2Tensor;
typedef struct N2 N2;
N2 *n2_open(const char *checkpoint, const char *asset_dir);     /* exits with a message on failure */
void n2_close(N2 *m);
const N2Tensor *n2_find(const N2 *m, const char *name);         /* NULL if absent */
const N2Tensor *n2_get(const N2 *m, const char *fmt, ...);      /* printf-style name; exits if absent */
void n2_to_f32(const N2Tensor *t, float *out);                  /* native, q8_g64, f2 and f4 tensors to dense f32 */
float *n2_load_f32(const N2 *m, const char *fmt, ...);          /* n2_alloc + n2_to_f32; caller frees */
void *n2_asset(const N2 *m, const char *file, size_t bytes);    /* whole asset file; checks size; caller frees */
const float (*n2_codebook(const N2 *m, int vocab))[4];          /* 65536 states; 0 = expert LUT, 1 = vocab LUT */
void n2_die(const char *fmt, ...);
void *n2_alloc(size_t bytes);                                   /* zeroed; exits on failure */
float n2_half(uint16_t h);
float n2_bf16(uint16_t b);
double n2_now(void);                                            /* seconds */

/* ---- ops.c ---- */
void n2_matmul(const float *w, int rows, int cols, const float *x, int n, float *y);        /* y[n][rows] = W x */
void n2_rms_norm(const float *x, const float *weight, int n, int dim, float *y);            /* weight NULL = none; y may be x */
/* Block-residual mix: blocks is [nb][n][D], cur is [n][D]; out[n][D] */
void n2_mix(const float *const *blocks, int nb, const float *cur, const float *query, int n, float *out);
typedef struct { float *down, *forget, *message; } N2Gate;      /* [64][4608], [2304][64], [2304][64] */
void n2_gate(const N2Gate *g, const float *h, const float *msg, int n, float *out);
/* Convolutions keep the last 3 inputs in tail [3][dim] (zeros at sequence start) and update it. y may be x. */
void n2_static_conv(const float *w /* [dim][4] */, float *tail, const float *x, int n, int dim, float *y);
void n2_dynamic_conv(const float *stat /* [4][1024] */, const float *proj /* [32][D] */, float *tail,
                     const float *x, const float *in /* [n][D] */, int n, float *y);

/* ---- expert.c ---- */
void n2_moe(const N2 *m, int layer, const float *x, int n, float *y);                       /* router + 8 experts */

/* ---- embed.c ---- */
void n2_embed(const N2 *m, const uint32_t *ids, int n, float *out);                         /* before embed_norm */

/* ---- head.c ---- */
void n2_head(const N2 *m, const float *h, int n, float *logits);                            /* [n][VOCAB], softcap applied */

/* ---- attn_weights.c ---- */
typedef struct {                 /* packed linear map: y = scale*NF[codes] (R x) + A (B x) */
    const uint8_t *codes;
    int bits, rows, cols, groups, rank;
    uint8_t *pack;               /* 4-bit codes copied to a kernel-friendly order, or NULL */
    float *sc, *a, *b, rot[81];
    int8_t sign[3072];
} N2Lin;
void n2_lin_share(int mode);
void n2_lin(const N2Lin *l, const float *x, int n, float *y);
typedef struct {
    int layer, global;           /* global = layer 5, 11, 17, 23 */
    N2Lin q, k, v, o, gate, rel;     /* [3072][D] [1024][D] [1024][D] [D][3072] [3072][D] [384][D]; eora merged */
    float *q_scale;              /* [24][128] */
    float *rel_scale;            /* [24][16] */
    float *rel_proj;             /* [16][1024] */
    float *sink;                 /* [24][D] */
    float *k_conv, *v_conv;      /* [1024][4], local layers only */
    float *k_stat, *v_stat;      /* [4][1024], global layers only */
    float *k_dyn, *v_dyn;        /* [32][D], global layers only */
} N2Attn;
N2Attn *n2_attn_load(const N2 *m, int layer);
void n2_attn_free(N2Attn *a);

/* ---- attention.c ---- */
typedef struct {                 /* one per visit */
    int len, cap;                /* tokens stored, capacity */
    float *k, *v;                /* [cap][1024] after conv, clip and norm */
    float k_tail[3 * N2_KD], v_tail[3 * N2_KD];
    float *hk, *hv;                 /* the same rows, head-major [N2_KVH][cap][N2_HD] */
} N2KV;
void n2_kv_init(N2KV *kv, int cap);
void n2_kv_free(N2KV *kv);
/* xq, xk, xv are the normalized inputs [n][D] (same pointer on local layers). out[n][D] is after the output gate and o_proj,
 * BEFORE post_attention_convolution. Positions run from kv->len. */
void n2_attention(const N2Attn *a, N2KV *kv, const float *xq, const float *xk, const float *xv, int n, float *out);

/* ---- forward.c ---- */
typedef struct N2State N2State;
N2State *n2_state_new(const N2 *m, int cap);
void n2_state_free(N2State *s);
/* Called with tag = "layer_in", "layer_out", "mlp_in", "mlp_out", "q_msg" ... so the caller can compare with references. */
typedef void (*N2Trace)(void *user, int visit, int layer, const char *tag, const float *x, int n, int dim);
/* Appends n tokens; writes the last position's logits [VOCAB] if logits is not NULL. */
void n2_forward(N2State *s, const uint32_t *ids, int n, float *logits, N2Trace trace, void *user);
#endif
