/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Neutrino-2 native engine: shared dense operations, norms, block-residual mix, message gate, convolutions. */
#include "n2e.h"
#include "crew.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static float dot(const float *a, const float *b, int n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* 1 / sqrt(mean(x^2) + 1e-6) */
static float inv_rms(const float *x, int dim) {
    return 1.0f / sqrtf(dot(x, x, dim) / (float)dim + 1e-6f);
}

typedef struct { const float *w, *x; int rows, cols, n; float *y; } MatJob;
static void mat_part(void *arg, int from, int to) {
    const MatJob *j = arg;
    for (int r = from; r < to; r++)
        for (int t = 0; t < j->n; t++)
            j->y[(size_t)t * j->rows + r] = dot(j->w + (size_t)r * j->cols, j->x + (size_t)t * j->cols, j->cols);
}
void n2_matmul(const float *w, int rows, int cols, const float *x, int n, float *y) {
    if (n > 1) { MatJob j = { w, x, rows, cols, n, y }; crew(mat_part, &j, rows, cols * n > 20000 ? 8 : 64); return; }
#pragma omp parallel for schedule(dynamic, 32)
    for (int r = 0; r < rows; r++)
        for (int t = 0; t < n; t++)
            y[(size_t)t * rows + r] = dot(w + (size_t)r * cols, x + (size_t)t * cols, cols);
}

void n2_rms_norm(const float *x, const float *weight, int n, int dim, float *y) {
    for (int t = 0; t < n; t++) {
        const float *a = x + (size_t)t * dim;
        float *b = y + (size_t)t * dim, s = inv_rms(a, dim);
        for (int i = 0; i < dim; i++) b[i] = a[i] * s * (weight ? weight[i] : 1.0f);
    }
}

static void mix(const float *const *blocks, int nb, const float *cur, const float *query, int from, int to, float *out) {
    float *tmp = n2_alloc(sizeof(float) * N2_D);
    float *score = n2_alloc(sizeof(float) * (size_t)(nb + 1));
    float *scale = n2_alloc(sizeof(float) * (size_t)(nb + 1));
    for (int t = from; t < to; t++) {
        float top = -INFINITY, sum = 0;
        for (int b = 0; b <= nb; b++) {
            const float *s = (b < nb ? blocks[b] : cur) + (size_t)t * N2_D;
            scale[b] = inv_rms(s, N2_D);
            score[b] = dot(s, query, N2_D) * scale[b] / 48.0f; /* sqrt(2304) */
            if (score[b] > top) top = score[b];
        }
        for (int b = 0; b <= nb; b++) sum += score[b] = expf(score[b] - top);
        memset(tmp, 0, sizeof(float) * N2_D);
        for (int b = 0; b <= nb; b++) {
            const float *s = (b < nb ? blocks[b] : cur) + (size_t)t * N2_D;
            float a = score[b] / sum * scale[b];
            for (int i = 0; i < N2_D; i++) tmp[i] += a * s[i];
        }
        memcpy(out + (size_t)t * N2_D, tmp, sizeof(float) * N2_D); /* out may be cur */
    }
    free(tmp); free(score); free(scale);
}

typedef struct { const float *const *blocks, *cur, *query; int nb; float *out; } MixJob;
static void mix_part(void *arg, int from, int to) {
    const MixJob *j = arg;
    mix(j->blocks, j->nb, j->cur, j->query, from, to, j->out);
}
void n2_mix(const float *const *blocks, int nb, const float *cur, const float *query, int n, float *out) {
    MixJob j = { blocks, cur, query, nb, out };
    if (n > 1) crew(mix_part, &j, n, 1); else mix_part(&j, 0, n);
}

typedef struct { const float *h, *msg; float *in, *f, *a, *out; } GateJob;
static void gate_in(void *arg, int from, int to) {
    const GateJob *j = arg;
    const size_t D = N2_D;
    for (int t = from; t < to; t++) {
        n2_rms_norm(j->h + t * D, NULL, 1, N2_D, j->in + t * 2 * D);
        n2_rms_norm(j->msg + t * D, NULL, 1, N2_D, j->in + t * 2 * D + D);
    }
}
static void gate_out(void *arg, int from, int to) {
    const GateJob *j = arg;
    for (size_t i = (size_t)from * 64; i < (size_t)to * 64; i++)       /* blocks of 64 values */
        j->out[i] = j->h[i] - tanhf(j->f[i]) * j->h[i] + tanhf(j->a[i]) * j->msg[i];
}
void n2_gate(const N2Gate *g, const float *h, const float *msg, int n, float *out) {
    const size_t D = N2_D, R = N2_GATE_RANK;
    float *in = n2_alloc(sizeof(float) * 2 * D * n), *z = n2_alloc(sizeof(float) * R * n);
    float *f = n2_alloc(sizeof(float) * D * n), *a = n2_alloc(sizeof(float) * D * n);
    GateJob j = { h, msg, in, f, a, out };
    if (n > 1) crew(gate_in, &j, n, 1); else gate_in(&j, 0, n);
    n2_matmul(g->down, N2_GATE_RANK, 2 * N2_D, in, n, z);
    n2_matmul(g->forget, N2_D, N2_GATE_RANK, z, n, f);
    n2_matmul(g->message, N2_D, N2_GATE_RANK, z, n, a);
    if (n > 1) crew(gate_out, &j, n * (N2_D / 64), 2); else gate_out(&j, 0, N2_D / 64);
    free(in); free(z); free(f); free(a);
}

/* Rollback log: while n2_spec_on, every convolution keeps its input window so a pass can be cut back to its first m tokens. */
int n2_spec_on;
static struct { float *tail, *b; int dim; } undo[1024];
static int undos;
void n2_undo(int m) {
    for (int i = 0; i < undos; i++) {
        memcpy(undo[i].tail, undo[i].b + (size_t)m * undo[i].dim, sizeof(float) * 3 * undo[i].dim);
        free(undo[i].b);
    }
    undos = 0;
}

/* tail followed by x, so row t + 3 is x_t; then the tail is advanced */
static float *with_tail(float *tail, const float *x, int n, int dim) {
    size_t row = sizeof(float) * dim;
    float *b = n2_alloc(row * (n + 3));
    memcpy(b, tail, 3 * row);
    memcpy(b + 3 * (size_t)dim, x, row * n);
    memcpy(tail, b + (size_t)n * dim, 3 * row);
    if (n2_spec_on) {
        if (undos == 1024) n2_die("undo log full");
        undo[undos].tail = tail; undo[undos].dim = dim;
        undo[undos].b = n2_alloc(row * (n + 3));
        memcpy(undo[undos++].b, b, row * (n + 3));
    }
    return b;
}

typedef struct { const float *w, *b; int dim; float *y; } ConvJob;
static void conv_part(void *arg, int from, int to) {
    const ConvJob *j = arg;
    const float s = 1.0f / sqrtf(5.0f), *w = j->w, *b = j->b;
    const int dim = j->dim;
    float *y = j->y;
    for (int t = from; t < to; t++) {
        const float *p = b + (size_t)t * dim; /* x_(t-3) */
        for (int i = 0; i < dim; i++) {
            const float *c = w + (size_t)i * 4;
            float v = p[i + 3 * (size_t)dim];
            for (int k = 0; k < 4; k++) v += c[k] * p[i + (size_t)k * dim];
            y[(size_t)t * dim + i] = v * s;
        }
    }
}
void n2_static_conv(const float *w, float *tail, const float *x, int n, int dim, float *y) {
    float *b = with_tail(tail, x, n, dim);
    ConvJob j = { w, b, dim, y };
    if (n > 1) crew(conv_part, &j, n, 1); else conv_part(&j, 0, n);
    free(b);
}

void n2_dynamic_conv(const float *stat, const float *proj, float *tail, const float *x, const float *in, int n, float *y) {
    float *dyn = n2_alloc(sizeof(float) * 32 * n);
    n2_matmul(proj, 32, N2_D, in, n, dyn);
    float *b = with_tail(tail, x, n, N2_KD);
    for (int t = 0; t < n; t++) {
        const float *now = b + (size_t)(t + 3) * N2_KD;
        for (int i = 0; i < N2_KD; i++) {
            const float *d = dyn + (size_t)t * 32 + (i / 128) * 4;
            float v = now[i];
            for (int lag = 0; lag < 4; lag++) v += (stat[lag * N2_KD + i] + d[lag]) * now[i - lag * N2_KD];
            y[(size_t)t * N2_KD + i] = v / 3.0f;
        }
    }
    free(dyn); free(b);
}
