/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Neutrino-2 forward pass: embedding, 48 layer visits (0-5, 3 x 6-17, 18-23), final mix, norm and head. */
#include "n2e.h"
#include "crew.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Options shared with main.c only. */
int n2_opt_keep_attn = 1;                       /* 1 = keep every layer's f32 attention weights in memory */
int n2_opt_max_visits = N2_VISITS;              /* stop early for partial bring-up (no logits then) */
void (*n2_opt_visit_done)(int visit, int layer, double load_s, double attn_s, double moe_s, double total_s) = NULL;

enum { LOOP0 = 6, LOOP1 = 18, LOOPN = LOOP1 - LOOP0, BLOCK = 6, MAX_BLOCKS = N2_LAYERS / BLOCK };

typedef struct {
    float *attn_query, *attn_norm[3], *attn_conv;
    float *mlp_query, *mlp_norm, *mlp_conv;
    N2Gate gate[4];                             /* q, k, v, mlp; layers 6-17 only */
} Layer;

typedef struct { N2KV kv; float *attn_tail, *mlp_tail; } Visit;

struct N2State {
    const N2 *m;
    Layer layer[N2_LAYERS];
    Visit visit[N2_VISITS];
    N2Attn *attn[N2_LAYERS];
    float *embed_norm, *final_query, *final_norm, *msg_query;   /* msg_query [12][4][D] */
    int len, cap;
};

extern double n3_t[8];                        /* step profile, see head.c */
static int is_global(int l) { return l % 6 == 5; }

static int visit_layer(int v, int *pass) {
    *pass = 0;
    if (v < LOOP0) return v;
    v -= LOOP0;
    if (v < 3 * LOOPN) { *pass = v / LOOPN; return LOOP0 + v % LOOPN; }
    return LOOP1 + v - 3 * LOOPN;
}

static void *copy_of(const float *x, size_t count) {
    float *y = n2_alloc(count * sizeof *y);
    memcpy(y, x, count * sizeof *y);
    return y;
}

N2State *n2_state_new(const N2 *m, int cap) {
    static const char *const ctl[4] = { "q", "k", "v", "mlp" };
    N2State *s = n2_alloc(sizeof *s);
    s->m = m;
    s->cap = cap;
    s->embed_norm  = n2_load_f32(m, "side|embed_tokens.embed_norm.weight");
    s->final_query = n2_load_f32(m, "side|final_input.query");
    s->final_norm  = n2_load_f32(m, "side|norm.weight");
    s->msg_query   = n2_load_f32(m, "side|message_input.query");
    for (int l = 0; l < N2_LAYERS; l++) {
        Layer *L = &s->layer[l];
        if (l > 0) L->attn_query = n2_load_f32(m, "side|layers.%d.attention_input.query", l);
        if (is_global(l)) {
            for (int j = 0; j < 3; j++)
                L->attn_norm[j] = n2_load_f32(m, "side|layers.%d.%s_input_layernorm.weight", l, ctl[j]);
        } else {
            L->attn_norm[0] = n2_load_f32(m, "side|layers.%d.input_layernorm.weight", l);
        }
        L->attn_conv = n2_load_f32(m, "side|layers.%d.post_attention_convolution.conv1d.weight", l);
        L->mlp_query = n2_load_f32(m, "side|layers.%d.mlp_input.query", l);
        L->mlp_norm  = n2_load_f32(m, "side|layers.%d.post_attention_layernorm.weight", l);
        L->mlp_conv  = n2_load_f32(m, "side|layers.%d.post_mlp_convolution.conv1d.weight", l);
        if (l >= LOOP0 && l < LOOP1)
            for (int c = 0; c < 4; c++) {
                L->gate[c].down    = n2_load_f32(m, "side|layers.%d.%s_message_gate.down_proj.weight", l, ctl[c]);
                L->gate[c].forget  = n2_load_f32(m, "side|layers.%d.%s_message_gate.forget_gate_proj.weight", l, ctl[c]);
                L->gate[c].message = n2_load_f32(m, "side|layers.%d.%s_message_gate.message_gate_proj.weight", l, ctl[c]);
            }
    }
    for (int v = 0; v < N2_VISITS; v++) {
        n2_kv_init(&s->visit[v].kv, cap);
        s->visit[v].attn_tail = n2_alloc(3 * N2_D * sizeof(float));
        s->visit[v].mlp_tail  = n2_alloc(3 * N2_D * sizeof(float));
    }
    return s;
}

void n2_state_free(N2State *s) {
    if (!s) return;
    free(s->embed_norm); free(s->final_query); free(s->final_norm); free(s->msg_query);
    for (int l = 0; l < N2_LAYERS; l++) {
        Layer *L = &s->layer[l];
        free(L->attn_query); free(L->attn_conv); free(L->mlp_query); free(L->mlp_norm); free(L->mlp_conv);
        for (int j = 0; j < 3; j++) free(L->attn_norm[j]);
        for (int c = 0; c < 4; c++) { free(L->gate[c].down); free(L->gate[c].forget); free(L->gate[c].message); }
        if (s->attn[l]) n2_attn_free(s->attn[l]);
    }
    for (int v = 0; v < N2_VISITS; v++) {
        n2_kv_free(&s->visit[v].kv);
        free(s->visit[v].attn_tail); free(s->visit[v].mlp_tail);
    }
    free(s);
}

/* Bookmark: cached rows are append-only, so a position is its length plus the short-convolution tails. */
enum { MARK_VISIT = 6 * N2_KD + 6 * N2_D };
int n2_len(const N2State *s) { return s->len; }
float *n2_mark(const N2State *s) {
    float *b = n2_alloc((size_t)N2_VISITS * MARK_VISIT * sizeof *b), *p = b;
    for (int v = 0; v < N2_VISITS; v++) {
        const Visit *V = &s->visit[v];
        memcpy(p, V->kv.k_tail, 3 * N2_KD * sizeof *p); p += 3 * N2_KD;
        memcpy(p, V->kv.v_tail, 3 * N2_KD * sizeof *p); p += 3 * N2_KD;
        memcpy(p, V->attn_tail, 3 * N2_D * sizeof *p); p += 3 * N2_D;
        memcpy(p, V->mlp_tail, 3 * N2_D * sizeof *p); p += 3 * N2_D;
    }
    return b;
}
void n2_rewind(N2State *s, const float *p, int len) {
    s->len = len;
    for (int v = 0; v < N2_VISITS; v++) {
        Visit *V = &s->visit[v];
        V->kv.len = len;
        memcpy(V->kv.k_tail, p, 3 * N2_KD * sizeof *p); p += 3 * N2_KD;
        memcpy(V->kv.v_tail, p, 3 * N2_KD * sizeof *p); p += 3 * N2_KD;
        memcpy(V->attn_tail, p, 3 * N2_D * sizeof *p); p += 3 * N2_D;
        memcpy(V->mlp_tail, p, 3 * N2_D * sizeof *p); p += 3 * N2_D;
    }
}

extern int n2_spec_on;
void n2_undo(int m);
/* Keep only the first m of the n tokens of the last pass (made with n2_spec_on); later rows are overwritten. */
void n2_keep(N2State *s, int n, int m) {
    n2_undo(m);
    s->len -= n - m;
    for (int v = 0; v < N2_VISITS; v++) s->visit[v].kv.len -= n - m;
}

void n2_forward(N2State *s, const uint32_t *ids, int n, float *logits, N2Trace trace, void *user) {
#define TR(tag, p) do { if (trace) trace(user, v, l, (tag), (p), n, N2_D); } while (0)
    static const char *const tag_h[4] = { "q_h", "k_h", "v_h", "mlp_h" }, *const tag_msg[4] = { "q_msg", "k_msg", "v_msg", "mlp_msg" },
                      *const tag_out[4] = { "q_mg", "k_mg", "v_mg", "mlp_mg" };
    if (n < 1 || s->len + n > s->cap) n2_die("n2_forward: %d + %d tokens exceed capacity %d", s->len, n, s->cap);
    const size_t N = (size_t)n * N2_D, NB = N * sizeof(float);
    float *x = n2_alloc(NB), *out = n2_alloc(NB), *h = n2_alloc(NB), *msg = n2_alloc(NB);
    float *in[3];
    for (int j = 0; j < 3; j++) in[j] = n2_alloc(NB);
    float *blk[MAX_BLOCKS] = { 0 };             /* saved streams, owned; the first `saved` survive a pass restart */
    int nb = 0, saved_nb = 0, nbank = 0;
    float *saved_x = NULL, *bank[MAX_BLOCKS] = { 0 }, *bank_out = NULL;

    if (n > 1) crew_hold(1);
    n2_embed(s->m, ids, n, x);
    n2_rms_norm(x, s->embed_norm, n, N2_D, x);

    int v = 0;
    for (; v < N2_VISITS && v < n2_opt_max_visits; v++) {
        int pass;
        const int l = visit_layer(v, &pass);
        const Layer *L = &s->layer[l];
        Visit *V = &s->visit[v];
        const double t0 = n2_now();

        if (l == LOOP0 && pass == 0) {
            saved_x = copy_of(x, N);
            saved_nb = nb;
        } else if (l == LOOP0) {                /* bank = previous pass: blocks after its first one, then its output */
            for (int i = 0; i < nbank; i++) free(bank[i]);
            free(bank_out);
            free(blk[saved_nb]);                /* the copy of the prelude output */
            nbank = 0;
            for (int i = saved_nb + 1; i < nb; i++) bank[nbank++] = blk[i];
            nb = saved_nb;
            bank_out = copy_of(x, N);
            memcpy(x, saved_x, NB);
        }
        TR("layer_in", x);

        /* attention inputs: one mix on local layers, three on global ones; gates make q, k and v differ in every looped layer */
        const int global = is_global(l), three = global || pass > 0;
        for (int j = 0; j < (three ? 3 : 1); j++) {
            if (!L->attn_query) memcpy(in[j], x, NB);
            else if (j > 0 && !global) memcpy(in[j], in[0], NB);
            else n2_mix((const float *const *)blk, nb, x, L->attn_query + (size_t)j * N2_D, n, in[j]);
        }
        for (int j = 0; pass > 0 && j < 3; j++) {
            n2_mix((const float *const *)bank, nbank, bank_out, s->msg_query + ((size_t)(l - LOOP0) * 4 + j) * N2_D, n, msg);
            TR(tag_h[j], in[j]); TR(tag_msg[j], msg);
            n2_gate(&L->gate[j], in[j], msg, n, h);
            memcpy(in[j], h, NB);
            TR(tag_out[j], in[j]);
        }
        for (int j = 0; j < (three ? 3 : 1); j++)
            n2_rms_norm(in[j], L->attn_norm[global ? j : 0], n, N2_D, in[j]);

        const double t1 = n2_now();
        N2Attn *a = s->attn[l] ? s->attn[l] : n2_attn_load(s->m, l);
        const double t2 = n2_now();
        n2_attention(a, &V->kv, in[0], in[three ? 1 : 0], in[three ? 2 : 0], n, out);
        if (n2_opt_keep_attn) s->attn[l] = a; else n2_attn_free(a);
        TR("attn_out", out);
        n2_static_conv(L->attn_conv, V->attn_tail, out, n, N2_D, out);

        if (l % BLOCK == 0) {
            blk[nb++] = copy_of(x, N);
            memcpy(x, out, NB);
        } else {
            for (size_t i = 0; i < N; i++) x[i] += out[i];
        }
        TR("mid", x);
        const double t3 = n2_now();

        n2_mix((const float *const *)blk, nb, x, L->mlp_query, n, in[0]);
        if (pass > 0) {
            n2_mix((const float *const *)bank, nbank, bank_out, s->msg_query + ((size_t)(l - LOOP0) * 4 + 3) * N2_D, n, msg);
            TR(tag_h[3], in[0]); TR(tag_msg[3], msg);
            n2_gate(&L->gate[3], in[0], msg, n, h);
            memcpy(in[0], h, NB);
            TR(tag_out[3], in[0]);
        }
        n2_rms_norm(in[0], L->mlp_norm, n, N2_D, in[0]);
        TR("mlp_in", in[0]);
        n2_moe(s->m, l, in[0], n, out);
        TR("mlp_out", out);
        n2_static_conv(L->mlp_conv, V->mlp_tail, out, n, N2_D, out);
        for (size_t i = 0; i < N; i++) x[i] += out[i];
        TR("layer_out", x);
        const double t4 = n2_now();
        n3_t[6] += t3 - t2;
        n3_t[7] += t1 - t0;
        if (n2_opt_visit_done) n2_opt_visit_done(v, l, t2 - t1, t3 - t2, t4 - t3, t4 - t0);
    }
    s->len += n;

    if (v == N2_VISITS && logits) {
        const int rows = n2_spec_on ? n : 1;
        const size_t off = N - (size_t)rows * N2_D;            /* only the last token needs the output layers */
        const float *last[MAX_BLOCKS];
        for (int i = 0; i < nb; i++) last[i] = blk[i] + off;
        n2_mix(last, nb, x + off, s->final_query, rows, h);
        n2_rms_norm(h, s->final_norm, rows, N2_D, h);
        n2_head(s->m, h, rows, logits);
    }
    if (n > 1) crew_hold(0);
    for (int i = 0; i < nb; i++) free(blk[i]);
    for (int i = 0; i < nbank; i++) free(bank[i]);
    for (int j = 0; j < 3; j++) free(in[j]);
    free(bank_out); free(saved_x); free(x); free(out); free(h); free(msg);
#undef TR
}
