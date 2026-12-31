/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Neutrino-2 native engine: shared dense operations, norms, block-residual mix, message gate, convolutions. */
#include "n2e.h"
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

void n2_matmul(const float *w, int rows, int cols, const float *x, int n, float *y) {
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

void n2_mix(const float *const *blocks, int nb, const float *cur, const float *query, int n, float *out) {
    float *tmp = n2_alloc(sizeof(float) * N2_D);
    float *score = n2_alloc(sizeof(float) * (size_t)(nb + 1));
    float *scale = n2_alloc(sizeof(float) * (size_t)(nb + 1));
    for (int t = 0; t < n; t++) {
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

void n2_gate(const N2Gate *g, const float *h, const float *msg, int n, float *out) {
    const size_t D = N2_D, R = N2_GATE_RANK;
    float *in = n2_alloc(sizeof(float) * 2 * D * n), *z = n2_alloc(sizeof(float) * R * n);
    float *f = n2_alloc(sizeof(float) * D * n), *a = n2_alloc(sizeof(float) * D * n);
    for (int t = 0; t < n; t++) {
        n2_rms_norm(h + t * D, NULL, 1, N2_D, in + t * 2 * D);
        n2_rms_norm(msg + t * D, NULL, 1, N2_D, in + t * 2 * D + D);
    }
    n2_matmul(g->down, N2_GATE_RANK, 2 * N2_D, in, n, z);
    n2_matmul(g->forget, N2_D, N2_GATE_RANK, z, n, f);
    n2_matmul(g->message, N2_D, N2_GATE_RANK, z, n, a);
    for (size_t i = 0; i < D * n; i++) out[i] = h[i] - tanhf(f[i]) * h[i] + tanhf(a[i]) * msg[i];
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

void n2_static_conv(const float *w, float *tail, const float *x, int n, int dim, float *y) {
    const float s = 1.0f / sqrtf(5.0f);
    float *b = with_tail(tail, x, n, dim);
    for (int t = 0; t < n; t++) {
        const float *p = b + (size_t)t * dim; /* x_(t-3) */
        for (int i = 0; i < dim; i++) {
            const float *c = w + (size_t)i * 4;
            float v = p[i + 3 * (size_t)dim];
            for (int j = 0; j < 4; j++) v += c[j] * p[i + (size_t)j * dim];
            y[(size_t)t * dim + i] = v * s;
        }
    }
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
