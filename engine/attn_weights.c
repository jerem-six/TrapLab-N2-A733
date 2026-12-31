/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Attention weights: packed normal-float codes -> dense f32 (see n2e.h, N2Attn).
 * weight[r][c] = NF[code] * sc[r][c / group], plus eora_A @ eora_B where stored.
 * Codes hold W in a rotated basis: rows are un-rotated before eora is added (assets/attn_rotations.bin).
 * Codes are one LSB-first bit stream in row-major order (4-bit: low nibble first). */
#include "n2e.h"
#include "kern.h"
#include "crew.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Positive halves of the symmetric level tables; level[half - 1 - i] = -level[half + i].
 * NF4 is the 16-level Lloyd-Max quantizer of a normal distribution; NF5 is close to the 32-level one. See docs/METHOD.md. */
static const float NF4[8] = {
    0.12839500606060028f, 0.38804829120635986f, 0.6567590832710266f, 0.9423404932022095f,
    1.2562311887741089f, 1.6180464029312134f, 2.069017171859741f, 2.7325894832611084f};
static const float NF5[16] = {
    0.06598050147294998f, 0.19832269847393036f, 0.33182400465011597f, 0.4673115015029907f,
    0.6057003140449524f, 0.7480425238609314f, 0.8955947756767273f, 1.049916386604309f,
    1.2130192518234253f, 1.3876136541366577f, 1.5775353908538818f, 1.7885485887527466f,
    2.030024528503418f, 2.318986654281616f, 2.6922829151153564f, 3.261758327484131f};

static float *half_matrix(const N2Tensor *t, int64_t rows, int64_t cols)
{
    if (strcmp(t->dtype, "f2") || t->ndim != 2 || t->shape[0] != rows || t->shape[1] != cols)
        n2_die("%s: expected f2 [%lld,%lld]", t->name, (long long)rows, (long long)cols);
    float *out = n2_alloc((size_t)(rows * cols) * sizeof *out);
    n2_to_f32(t, out);
    return out;
}

/* Per layer in attn_rotations.bin: Q[9][9] f32, signs[2304] i8 (inputs of width D), Q[3][3] f32, signs[3072] i8 (o_proj). */
enum { ROT_IN = 81 * 4 + N2_D, ROT_O = 9 * 4 + N2_QD, ROT_LAYER = ROT_IN + ROT_O };

/* The stored rows are rotated; rotating the input instead keeps the 4/5-bit codes packed.
 * z[j] = Hadamard(sum_i Q[j][i] (sign x)[i]) / sqrt(size) */
static void rotate_in(const N2Lin *l, const float *x, float *z)
{
    const int cols = l->cols, k = cols == N2_D ? 9 : 3, size = cols / k;
    const float norm = 1.0f / sqrtf((float)size);
    float t[N2_QD];
    for (int i = 0; i < cols; i++) t[i] = x[i] * l->sign[i] * norm;
    memset(z, 0, (size_t)cols * sizeof *z);
    for (int j = 0; j < k; j++) {
        float *y = z + j * size;
        for (int i = 0; i < k; i++) {
            const float f = l->rot[j * k + i], *u = t + i * size;
            for (int b = 0; b < size; b++) y[b] += f * u[b];
        }
        for (int step = 1; step < size; step *= 2)
            for (int i = 0; i < size; i += 2 * step)
                for (int c = i; c < i + step; c++) {
                    const float a = y[c], b = y[c + step];
                    y[c] = a + b;
                    y[c + step] = a - b;
                }
    }
}

/* All input-side matrices of a layer store the same rotation, so q, gate and rel (one input) share its planes. */
static Planes shared;
static int share;                       /* 0 off, 1 make and keep, 2 reuse */
double n2_at[6];
void n2_lin_share(int mode) { if (!mode && share) planes_free(&shared); share = mode; }

/* packed 4-bit row times nv input vectors: weights decoded in registers once; same integers as the one-vector path */
static inline __attribute__((always_inline)) void pack_rows(const N2Lin *l, const NF *f, const Planes *q, int r, int v0, const int nv, float *y)
{
    const size_t cols = (size_t)l->cols;
    const int group = l->cols / l->groups;
    const uint8_t *p = l->pack + (size_t)r * cols / 2;
    const float *sc = l->sc + (size_t)r * l->groups;
    const int8x16_t H = f->hi.val[0], L = f->lo.val[0];
    const uint8x16_t mask = vdupq_n_u8(15);
    const int8_t *hi = q->hi + (size_t)v0 * cols, *lo = q->lo + (size_t)v0 * cols;
    float sum[4] = {0};
    for (int g = 0; g < l->groups; g++) {
        int32x4_t h[4], m[4], k[4];
        for (int i = 0; i < nv; i++) h[i] = m[i] = k[i] = vdupq_n_s32(0);
        for (int c = 0; c < group; c += 32, p += 16, hi += 32, lo += 32) {
            const uint8x16_t v = vld1q_u8(p), k0 = vandq_u8(v, mask), k1 = vshrq_n_u8(v, 4);
            const int8x16_t w0 = vqtbl1q_s8(H, k0), w1 = vqtbl1q_s8(H, k1), u0 = vqtbl1q_s8(L, k0), u1 = vqtbl1q_s8(L, k1);
            __builtin_prefetch(p + 1024);
#pragma GCC unroll 4
            for (int i = 0; i < nv; i++) {
                const int8x16_t x0 = vld1q_s8(hi + i * cols), x1 = vld1q_s8(hi + i * cols + 16);
                h[i] = vdotq_s32(vdotq_s32(h[i], w0, x0), w1, x1);
                m[i] = vdotq_s32(vdotq_s32(m[i], w0, vld1q_s8(lo + i * cols)), w1, vld1q_s8(lo + i * cols + 16));
                k[i] = vdotq_s32(vdotq_s32(k[i], u0, x0), u1, x1);
            }
        }
        for (int i = 0; i < nv; i++)
            sum[i] += sc[g] * (float)((int64_t)vaddvq_s32(h[i]) * 65536 + (int64_t)vaddvq_s32(vaddq_s32(m[i], k[i])) * 256);
    }
    for (int i = 0; i < nv; i++) y[(size_t)(v0 + i) * l->rows + r] = sum[i] * q->s[v0 + i] * f->scale;
}

typedef struct { const N2Lin *l; const NF *f; const float *x; Planes q; int n; float *y; } LinJob;
static void lin_rot(void *arg, int from, int to)
{
    const LinJob *j = arg;
    float z[N2_QD];
    for (int v = from; v < to; v++) { rotate_in(j->l, j->x + (size_t)v * j->l->cols, z); planes_set(j->q, z, v); }
}
static void lin_rows(void *arg, int from, int to)       /* the row loop of n2_lin, for several tokens */
{
    const LinJob *j = arg;
    const N2Lin *l = j->l;
    const int cols = l->cols, group = cols / l->groups, n = j->n;
    if (l->pack && j->f->bits == 4) {           /* few vectors, few rows: both stay in the first-level cache */
        for (int v = 0; v < n;) {
            const int nv = n - v >= 4 ? 4 : n - v >= 2 ? 2 : 1;
            for (int r = from; r < to; r++)
                if (nv == 4) pack_rows(l, j->f, &j->q, r, v, 4, j->y);
                else if (nv == 2) pack_rows(l, j->f, &j->q, r, v, 2, j->y);
                else pack_rows(l, j->f, &j->q, r, v, 1, j->y);
            v += nv;
        }
        return;
    }
    enum { ROWS = 4 };
    int8_t wh[ROWS][N2_QD], wl[ROWS][N2_QD];
    for (; from < to; from += ROWS) {
        const int rows = to - from < ROWS ? to - from : ROWS;
        for (int i = 0; i < rows; i++) nf_decode(j->f, l->codes + (size_t)(from + i) * cols * l->bits / 8, cols, wh[i], wl[i]);
        for (int v = 0; v < n; v++) {
            const int8_t *hi = j->q.hi + (size_t)v * cols, *lo = j->q.lo + (size_t)v * cols;
            for (int i = 0; i < rows; i++) {
                const float *sc = l->sc + (size_t)(from + i) * l->groups;
                float sum = 0;
                for (int g = 0; g < l->groups; g++)
                    sum += sc[g] * dot2(wh[i] + g * group, wl[i] + g * group, hi + g * group, lo + g * group, group);
                j->y[(size_t)v * l->rows + from + i] = sum * j->q.s[v] * j->f->scale;
            }
        }
    }
}

void n2_lin(const N2Lin *l, const float *x, int n, float *y)
{
    const int cols = l->cols, group = cols / l->groups, half = 1 << (l->bits - 1);
    float level[32];
    for (int i = 0; i < half; i++) {
        const float v = l->bits == 4 ? NF4[i] : NF5[i];
        level[half + i] = v;
        level[half - 1 - i] = -v;
    }
    const NF f = nf_new(level, l->bits);
    double t0 = n2_now();
    Planes q = shared;
    if (share != 2) {
        if (n > 1) {
            LinJob j = { l, &f, x, planes_room(n, cols), n, y };
            crew(lin_rot, &j, n, 1);
            q = j.q;
        } else {
        float *z = n2_alloc((size_t)n * cols * sizeof *z);
#pragma omp parallel for schedule(dynamic, 1) if (n > 1)
        for (int v = 0; v < n; v++) rotate_in(l, x + (size_t)v * cols, z + (size_t)v * cols);
        q = planes_new(z, n, cols);
        free(z);
        }
        if (share == 1) { shared = q; share = 2; }
    }
    double t1 = n2_now(); n2_at[0] += t1 - t0;
    if (n > 1) { LinJob j = { l, &f, x, q, n, y }; crew(lin_rows, &j, l->rows, 8); }
    else
#pragma omp parallel for schedule(dynamic, 32)
    for (int r = 0; r < l->rows; r++) {
        int8_t wh[N2_QD], wl[N2_QD];
        const float *sc = l->sc + (size_t)r * l->groups;
        if (n > 1 && l->pack && f.bits == 4) {
            int v = 0;
            for (; v + 2 <= n; v += 2) pack_rows(l, &f, &q, r, v, 2, y);
            if (v < n) pack_rows(l, &f, &q, r, v, 1, y);
            continue;
        }
        if (n == 1 && r < l->rows - 1) {        /* decode in registers, same integers as nf_decode + dot2 */
            const uint8_t *p = l->codes + (size_t)r * cols * l->bits / 8;
            const uint8x16_t mask = vdupq_n_u8((uint8_t)((1 << f.bits) - 1));
            const int8_t *hi = q.hi, *lo = q.lo;
            const int step = 2 * f.bits;
            float sum = 0;
            if (f.bits == 4) {                  /* nibbles: zip instead of shuffles; 16 levels fit one table register */
                if (l->pack) {                  /* own copy, byte i = code i | code i+16 << 4: no zips, no page-cache reads */
                    p = l->pack + (size_t)r * cols / 2;
                    const int8x16_t H = f.hi.val[0], L = f.lo.val[0];
                    for (int g = 0; g < l->groups; g++) {
                        int32x4_t h0 = vdupq_n_s32(0), h1 = h0, m0 = h0, m1 = h0, m2 = h0, m3 = h0;
                        for (int c = 0; c < group; c += 32, p += 16, hi += 32, lo += 32) {
                            const uint8x16_t v = vld1q_u8(p), k0 = vandq_u8(v, mask), k1 = vshrq_n_u8(v, 4);
                            const int8x16_t w0 = vqtbl1q_s8(H, k0), w1 = vqtbl1q_s8(H, k1);
                            const int8x16_t x0 = vld1q_s8(hi), x1 = vld1q_s8(hi + 16);
                            __builtin_prefetch(p + 1024);
                            h0 = vdotq_s32(h0, w0, x0); h1 = vdotq_s32(h1, w1, x1);
                            m0 = vdotq_s32(m0, w0, vld1q_s8(lo)); m1 = vdotq_s32(m1, w1, vld1q_s8(lo + 16));
                            m2 = vdotq_s32(m2, vqtbl1q_s8(L, k0), x0); m3 = vdotq_s32(m3, vqtbl1q_s8(L, k1), x1);
                        }
                        sum += sc[g] * (float)((int64_t)vaddvq_s32(vaddq_s32(h0, h1)) * 65536 +
                                               (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), vaddq_s32(m2, m3))) * 256);
                    }
                    y[r] = sum * q.s[0] * f.scale;
                    continue;
                }
                for (int g = 0; g < l->groups; g++) {
                    int32x4_t h0 = vdupq_n_s32(0), h1 = h0, m0 = h0, m1 = h0, m2 = h0, m3 = h0;
                    for (int c = 0; c < group; c += 32, p += 16, hi += 32, lo += 32) {
                        const uint8x16_t v = vld1q_u8(p), a = vandq_u8(v, mask), b = vshrq_n_u8(v, 4);
                        const uint8x16_t k0 = vzip1q_u8(a, b), k1 = vzip2q_u8(a, b);
                        const int8x16_t w0 = vqtbl1q_s8(f.hi.val[0], k0), w1 = vqtbl1q_s8(f.hi.val[0], k1);
                        const int8x16_t x0 = vld1q_s8(hi), x1 = vld1q_s8(hi + 16);
                        h0 = vdotq_s32(h0, w0, x0); h1 = vdotq_s32(h1, w1, x1);
                        m0 = vdotq_s32(m0, w0, vld1q_s8(lo)); m1 = vdotq_s32(m1, w1, vld1q_s8(lo + 16));
                        m2 = vdotq_s32(m2, vqtbl1q_s8(f.lo.val[0], k0), x0); m3 = vdotq_s32(m3, vqtbl1q_s8(f.lo.val[0], k1), x1);
                    }
                    sum += sc[g] * (float)((int64_t)vaddvq_s32(vaddq_s32(h0, h1)) * 65536 +
                                           (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), vaddq_s32(m2, m3))) * 256);
                }
                y[r] = sum * q.s[0] * f.scale;
                continue;
            }
            if (l->pack) {                      /* 5-bit codes held one per byte */
                const uint8_t *k = l->pack + (size_t)r * cols;
                for (int g = 0; g < l->groups; g++) {
                    int32x4_t h0 = vdupq_n_s32(0), m0 = h0, m1 = h0, m2 = h0;
                    for (int c = 0; c < group; c += 16, k += 16, hi += 16, lo += 16) {
                        const uint8x16_t v = vld1q_u8(k);
                        const int8x16_t w = vqtbl2q_s8(f.hi, v), x = vld1q_s8(hi);
                        __builtin_prefetch(k + 1024);
                        h0 = vdotq_s32(h0, w, x);
                        m0 = vdotq_s32(m0, w, vld1q_s8(lo));
                        m1 = vdotq_s32(m1, vqtbl2q_s8(f.lo, v), x);
                    }
                    sum += sc[g] * (float)((int64_t)vaddvq_s32(h0) * 65536 + (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), m2)) * 256);
                }
                y[r] = sum * q.s[0] * f.scale;
                continue;
            }
            for (int g = 0; g < l->groups; g++) {
                int32x4_t h = vdupq_n_s32(0), m = h;
                for (int c = 0; c < group; c += 16, p += step, hi += 16, lo += 16) {
                    const uint8x16_t v = vld1q_u8(p);
                    const uint16x8_t a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f.t0)), f.sh);
                    const uint16x8_t b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f.t1)), f.sh);
                    const uint8x16_t k = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), mask);
                    const int8x16_t w = vqtbl2q_s8(f.hi, k), x = vld1q_s8(hi);
                    h = vdotq_s32(h, w, x);
                    m = vdotq_s32(vdotq_s32(m, w, vld1q_s8(lo)), vqtbl2q_s8(f.lo, k), x);
                }
                sum += sc[g] * (float)((int64_t)vaddvq_s32(h) * 65536 + (int64_t)vaddvq_s32(m) * 256);
            }
            y[r] = sum * q.s[0] * f.scale;
            continue;
        }
        nf_decode(&f, l->codes + (size_t)r * cols * l->bits / 8, cols, wh, wl);
        for (int v = 0; v < n; v++) {
            const int8_t *hi = q.hi + (size_t)v * cols, *lo = q.lo + (size_t)v * cols;
            float sum = 0;
            for (int g = 0; g < l->groups; g++)
                sum += sc[g] * dot2(wh + g * group, wl + g * group, hi + g * group, lo + g * group, group);
            y[(size_t)v * l->rows + r] = sum * q.s[v] * f.scale;
        }
    }
    double t2 = n2_now(); n2_at[l->bits == 4 ? 1 : 2] += t2 - t1; n2_at[4] += (double)l->rows * cols;
    if (l->rank) {
        float *t = n2_alloc((size_t)n * l->rank * sizeof *t), *u = n2_alloc((size_t)n * l->rows * sizeof *u);
        n2_matmul(l->b, l->rank, cols, x, n, t);
        n2_matmul(l->a, l->rows, l->rank, t, n, u);
        for (size_t i = 0; i < (size_t)n * l->rows; i++) y[i] += u[i];
        free(t); free(u);
    }
    n2_at[3] += n2_now() - t2;
    if (!share) planes_free(&q);
}

static N2Lin load_linear(const N2 *m, int layer, const char *part, int rows, int cols)
{
    N2Lin l = {0};
    const N2Tensor *q = n2_get(m, "L%d.self_attn.%s|q", layer, part);
    const N2Tensor *s = n2_get(m, "L%d.self_attn.%s|sc", layer, part);
    const size_t count = (size_t)rows * (size_t)cols;
    l.bits = (int)(q->bytes * 8 / count);
    if ((l.bits != 4 && l.bits != 5) || q->bytes * 8 != count * (size_t)l.bits)
        n2_die("%s: %zu bytes do not fit %d x %d", q->name, q->bytes, rows, cols);
    if (s->ndim != 2 || s->shape[1] <= 0 || cols % s->shape[1]) n2_die("%s: bad scale shape", s->name);
    l.codes = q->data; l.rows = rows; l.cols = cols; l.groups = (int)s->shape[1];
    if (cols / l.groups % (l.bits == 4 ? 32 : 16)) n2_die("%s: bad group size", s->name);
    l.sc = half_matrix(s, rows, l.groups);

    const int k = cols == N2_D ? 9 : 3;
    uint8_t *all = n2_asset(m, "attn_rotations.bin", (size_t)ROT_LAYER * N2_LAYERS);
    const uint8_t *p = all + (size_t)layer * ROT_LAYER + (cols == N2_D ? 0 : ROT_IN);
    memcpy(l.rot, p, (size_t)(k * k) * sizeof(float));
    memcpy(l.sign, p + k * k * 4, (size_t)cols);
    free(all);

    char name[96];
    snprintf(name, sizeof name, "L%d.self_attn.%s|eora_A", layer, part);
    const N2Tensor *ta = n2_find(m, name);
    snprintf(name, sizeof name, "L%d.self_attn.%s|eora_B", layer, part);
    const N2Tensor *tb = n2_find(m, name);
    if (!ta != !tb) n2_die("L%d %s: only one eora factor", layer, part);
    static int own = -1;
    if (own < 0) own = getenv("N2_ATTN") ? atoi(getenv("N2_ATTN")) : 0;
    if (own && l.bits == 4) {
        l.pack = n2_alloc(count / 2);
        for (size_t b = 0; b < count / 2; b += 16)
            for (int i = 0; i < 16; i++) {
                const uint8_t *c = l.codes + b;
                const int lo = c[i / 2] >> (i & 1) * 4 & 15, hi = c[8 + i / 2] >> (i & 1) * 4 & 15;
                l.pack[b + i] = (uint8_t)(lo | hi << 4);
            }
    }
    if (own > 1 && l.bits == 5) {
        l.pack = n2_alloc(count);
        for (size_t i = 0; i < count; i++) {
            const size_t b = i * 5; const unsigned at = l.codes[b >> 3] | (b % 8 > 3 ? l.codes[(b >> 3) + 1] << 8 : 0);
            l.pack[i] = at >> (b & 7) & 31;
        }
    }
    if (ta) {
        l.rank = (int)ta->shape[1];
        l.a = half_matrix(ta, rows, l.rank);
        l.b = half_matrix(tb, l.rank, cols);
    }
    return l;
}

static void lin_free(N2Lin *l) { free(l->sc); free(l->a); free(l->b); free(l->pack); }

static float *load_side(const N2 *m, int layer, const char *part, int64_t count)
{
    const N2Tensor *t = n2_get(m, "side|layers.%d.self_attn.%s", layer, part);
    int64_t have = 1;
    for (int i = 0; i < t->ndim; i++) have *= t->shape[i];
    if (have != count) n2_die("%s: %lld values, expected %lld", t->name, (long long)have, (long long)count);
    float *out = n2_alloc((size_t)count * sizeof *out);
    n2_to_f32(t, out);
    return out;
}

N2Attn *n2_attn_load(const N2 *m, int layer)
{
    if (layer < 0 || layer >= N2_LAYERS) n2_die("n2_attn_load: layer %d", layer);
    N2Attn *a = n2_alloc(sizeof *a);
    a->layer = layer;
    a->global = layer % 6 == 5;
    a->q = load_linear(m, layer, "q_proj.linear", N2_QD, N2_D);
    a->k = load_linear(m, layer, "k_proj.linear", N2_KD, N2_D);
    a->v = load_linear(m, layer, "v_proj.linear", N2_KD, N2_D);
    a->o = load_linear(m, layer, "o_proj.linear", N2_D, N2_QD);
    a->gate = load_linear(m, layer, "o_proj.gate_proj", N2_QD, N2_D);
    a->rel = load_linear(m, layer, "relative_position_bias.linear", N2_HEADS * N2_DREL, N2_D);
    a->q_scale = load_side(m, layer, "q_proj.norm.scale", N2_HEADS * N2_HD);
    a->rel_scale = load_side(m, layer, "relative_position_bias.norm.scale", N2_HEADS * N2_DREL);
    a->rel_proj = load_side(m, layer, "relative_position_bias.proj", N2_DREL * N2_RELX);
    a->sink = load_side(m, layer, "sink_proj.weight", N2_HEADS * N2_D);
    if (a->global) {
        a->k_stat = load_side(m, layer, "k_proj.sconv.static_weight", N2_CONV * N2_KD);
        a->v_stat = load_side(m, layer, "v_proj.sconv.static_weight", N2_CONV * N2_KD);
        a->k_dyn = load_side(m, layer, "k_proj.sconv.weight_proj.weight", 32 * N2_D);
        a->v_dyn = load_side(m, layer, "v_proj.sconv.weight_proj.weight", 32 * N2_D);
    } else {
        a->k_conv = load_side(m, layer, "k_proj.sconv.conv1d.weight", N2_KD * N2_CONV);
        a->v_conv = load_side(m, layer, "v_proj.sconv.conv1d.weight", N2_KD * N2_CONV);
    }
    return a;
}

void n2_attn_free(N2Attn *a)
{
    if (!a) return;
    lin_free(&a->q); lin_free(&a->k); lin_free(&a->v); lin_free(&a->o); lin_free(&a->gate); lin_free(&a->rel);
    free(a->q_scale); free(a->rel_scale); free(a->rel_proj); free(a->sink);
    free(a->k_conv); free(a->v_conv); free(a->k_stat); free(a->v_stat); free(a->k_dyn); free(a->v_dyn);
    free(a);
}

/* A55 workers compute disjoint gate rows. The main thread applies the low-rank correction after joining. */
#include <sched.h>
#include <pthread.h>
enum { NGATE=6 };
static pthread_barrier_t gate_start, gate_done;
static struct {const N2Lin *l; float *y; Planes q;} work_gate;
static void gate_part(const N2Lin *l,Planes q,float *y,int tid){
    const int n=1,lo_row=tid*l->rows/NGATE,hi_row=(tid+1)*l->rows/NGATE;
    const int cols = l->cols, group = cols / l->groups, half = 1 << (l->bits - 1);
    float level[32];
    for (int i = 0; i < half; i++) {
        const float v = l->bits == 4 ? NF4[i] : NF5[i];
        level[half + i] = v;
        level[half - 1 - i] = -v;
    }
    const NF f = nf_new(level, l->bits);
    for (int r = lo_row; r < hi_row; r++) {
        int8_t wh[N2_QD], wl[N2_QD];
        const float *sc = l->sc + (size_t)r * l->groups;
        if (n > 1 && l->pack && f.bits == 4) {
            int v = 0;
            for (; v + 2 <= n; v += 2) pack_rows(l, &f, &q, r, v, 2, y);
            if (v < n) pack_rows(l, &f, &q, r, v, 1, y);
            continue;
        }
        if (n == 1 && r < l->rows - 1) {        /* decode in registers, same integers as nf_decode + dot2 */
            const uint8_t *p = l->codes + (size_t)r * cols * l->bits / 8;
            const uint8x16_t mask = vdupq_n_u8((uint8_t)((1 << f.bits) - 1));
            const int8_t *hi = q.hi, *lo = q.lo;
            const int step = 2 * f.bits;
            float sum = 0;
            if (f.bits == 4) {                  /* nibbles: zip instead of shuffles; 16 levels fit one table register */
                if (l->pack) {                  /* own copy, byte i = code i | code i+16 << 4: no zips, no page-cache reads */
                    p = l->pack + (size_t)r * cols / 2;
                    const int8x16_t H = f.hi.val[0], L = f.lo.val[0];
                    for (int g = 0; g < l->groups; g++) {
                        int32x4_t h0 = vdupq_n_s32(0), h1 = h0, m0 = h0, m1 = h0, m2 = h0, m3 = h0;
                        for (int c = 0; c < group; c += 32, p += 16, hi += 32, lo += 32) {
                            const uint8x16_t v = vld1q_u8(p), k0 = vandq_u8(v, mask), k1 = vshrq_n_u8(v, 4);
                            const int8x16_t w0 = vqtbl1q_s8(H, k0), w1 = vqtbl1q_s8(H, k1);
                            const int8x16_t x0 = vld1q_s8(hi), x1 = vld1q_s8(hi + 16);
                            __builtin_prefetch(p + 1024);
                            h0 = vdotq_s32(h0, w0, x0); h1 = vdotq_s32(h1, w1, x1);
                            m0 = vdotq_s32(m0, w0, vld1q_s8(lo)); m1 = vdotq_s32(m1, w1, vld1q_s8(lo + 16));
                            m2 = vdotq_s32(m2, vqtbl1q_s8(L, k0), x0); m3 = vdotq_s32(m3, vqtbl1q_s8(L, k1), x1);
                        }
                        sum += sc[g] * (float)((int64_t)vaddvq_s32(vaddq_s32(h0, h1)) * 65536 +
                                               (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), vaddq_s32(m2, m3))) * 256);
                    }
                    y[r] = sum * q.s[0] * f.scale;
                    continue;
                }
                for (int g = 0; g < l->groups; g++) {
                    int32x4_t h0 = vdupq_n_s32(0), h1 = h0, m0 = h0, m1 = h0, m2 = h0, m3 = h0;
                    for (int c = 0; c < group; c += 32, p += 16, hi += 32, lo += 32) {
                        const uint8x16_t v = vld1q_u8(p), a = vandq_u8(v, mask), b = vshrq_n_u8(v, 4);
                        const uint8x16_t k0 = vzip1q_u8(a, b), k1 = vzip2q_u8(a, b);
                        const int8x16_t w0 = vqtbl1q_s8(f.hi.val[0], k0), w1 = vqtbl1q_s8(f.hi.val[0], k1);
                        const int8x16_t x0 = vld1q_s8(hi), x1 = vld1q_s8(hi + 16);
                        h0 = vdotq_s32(h0, w0, x0); h1 = vdotq_s32(h1, w1, x1);
                        m0 = vdotq_s32(m0, w0, vld1q_s8(lo)); m1 = vdotq_s32(m1, w1, vld1q_s8(lo + 16));
                        m2 = vdotq_s32(m2, vqtbl1q_s8(f.lo.val[0], k0), x0); m3 = vdotq_s32(m3, vqtbl1q_s8(f.lo.val[0], k1), x1);
                    }
                    sum += sc[g] * (float)((int64_t)vaddvq_s32(vaddq_s32(h0, h1)) * 65536 +
                                           (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), vaddq_s32(m2, m3))) * 256);
                }
                y[r] = sum * q.s[0] * f.scale;
                continue;
            }
            if (l->pack) {                      /* 5-bit codes held one per byte */
                const uint8_t *k = l->pack + (size_t)r * cols;
                for (int g = 0; g < l->groups; g++) {
                    int32x4_t h0 = vdupq_n_s32(0), m0 = h0, m1 = h0, m2 = h0;
                    for (int c = 0; c < group; c += 16, k += 16, hi += 16, lo += 16) {
                        const uint8x16_t v = vld1q_u8(k);
                        const int8x16_t w = vqtbl2q_s8(f.hi, v), x = vld1q_s8(hi);
                        __builtin_prefetch(k + 1024);
                        h0 = vdotq_s32(h0, w, x);
                        m0 = vdotq_s32(m0, w, vld1q_s8(lo));
                        m1 = vdotq_s32(m1, vqtbl2q_s8(f.lo, v), x);
                    }
                    sum += sc[g] * (float)((int64_t)vaddvq_s32(h0) * 65536 + (int64_t)vaddvq_s32(vaddq_s32(vaddq_s32(m0, m1), m2)) * 256);
                }
                y[r] = sum * q.s[0] * f.scale;
                continue;
            }
            for (int g = 0; g < l->groups; g++) {
                int32x4_t h = vdupq_n_s32(0), m = h;
                for (int c = 0; c < group; c += 16, p += step, hi += 16, lo += 16) {
                    const uint8x16_t v = vld1q_u8(p);
                    const uint16x8_t a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f.t0)), f.sh);
                    const uint16x8_t b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f.t1)), f.sh);
                    const uint8x16_t k = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), mask);
                    const int8x16_t w = vqtbl2q_s8(f.hi, k), x = vld1q_s8(hi);
                    h = vdotq_s32(h, w, x);
                    m = vdotq_s32(vdotq_s32(m, w, vld1q_s8(lo)), vqtbl2q_s8(f.lo, k), x);
                }
                sum += sc[g] * (float)((int64_t)vaddvq_s32(h) * 65536 + (int64_t)vaddvq_s32(m) * 256);
            }
            y[r] = sum * q.s[0] * f.scale;
            continue;
        }
        nf_decode(&f, l->codes + (size_t)r * cols * l->bits / 8, cols, wh, wl);
        for (int v = 0; v < n; v++) {
            const int8_t *hi = q.hi + (size_t)v * cols, *lo = q.lo + (size_t)v * cols;
            float sum = 0;
            for (int g = 0; g < l->groups; g++)
                sum += sc[g] * dot2(wh + g * group, wl + g * group, hi + g * group, lo + g * group, group);
            y[(size_t)v * l->rows + r] = sum * q.s[v] * f.scale;
        }
    }

}
static void *gate_thread(void *v){
    int tid=(int)(intptr_t)v;
    cpu_set_t cpus;CPU_ZERO(&cpus);CPU_SET(tid,&cpus);
    if(sched_setaffinity(0,sizeof cpus,&cpus))n2_die("gate affinity");
    for(;;){
        pthread_barrier_wait(&gate_start);
        gate_part(work_gate.l,work_gate.q,work_gate.y,tid);
        pthread_barrier_wait(&gate_done);
    }
    return NULL;
}
void gate_begin(const N2Lin *l,const N2Lin *qmat,const float *x,float *y){
    static int init;
    if(!init){
        if(pthread_barrier_init(&gate_start,NULL,NGATE+1)||pthread_barrier_init(&gate_done,NULL,NGATE+1))n2_die("gate barriers");
        for(int i=0;i<NGATE;i++){
            pthread_t t;
            if(pthread_create(&t,NULL,gate_thread,(void*)(intptr_t)i))n2_die("gate thread");
            pthread_detach(t);
        }
        init=1;
    }
    float z[N2_D];
    if(l->cols!=N2_D||qmat->cols!=N2_D)n2_die("gate shape");
    rotate_in(qmat,x,z);
    work_gate.q=planes_new(z,1,N2_D);
    work_gate.l=l;work_gate.y=y;
    pthread_barrier_wait(&gate_start);
}
void gate_end(const N2Lin *l,const float *x,float *y){
    const int cols=l->cols,n=1;
    pthread_barrier_wait(&gate_done);
    planes_free(&work_gate.q);
    if (l->rank) {
        float *t = n2_alloc((size_t)n * l->rank * sizeof *t), *u = n2_alloc((size_t)n * l->rows * sizeof *u);
        n2_matmul(l->b, l->rank, cols, x, n, t);
        n2_matmul(l->a, l->rows, l->rank, t, n, u);
        for (size_t i = 0; i < (size_t)n * l->rows; i++) y[i] += u[i];
        free(t); free(u);
    }

}
