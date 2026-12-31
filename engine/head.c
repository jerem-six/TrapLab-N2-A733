/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Output head: logits straight from the packed vocabulary section, without expanding the matrix.
 * Section order: 2-bit tier codes | 4-bit codes, scales | 3-bit codes, scales | trellis tail, alphas | raw bf16 rows.
 * Rows of a tier are stored in ascending token order. All tiers but the raw one are in the rotated basis. */
#include "n2e.h"
#include "kern.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { D = N2_D, NB = 200000, RAW = N2_VOCAB - NB, N4 = 32768, N3 = 65536, NT = 101696, G = 128, NG = D / G,
       B4 = D / 2, B3 = D * 3 / 8, TILE = 144, BT = 4 * TILE };

/* Normal-float levels of the packed format (Lloyd-Max levels, see docs/METHOD.md). */
static const float nf4[16] = {
    -2.73258948f, -2.06901717f, -1.6180464f, -1.25623119f,
    -0.942340493f, -0.656759083f, -0.388048291f, -0.128395006f,
    0.128395006f, 0.388048291f, 0.656759083f, 0.942340493f,
    1.25623119f, 1.6180464f, 2.06901717f, 2.73258948f,
};
static const float nf3[8] = {
    -2.15194559f, -1.34390926f, -0.756005287f, -0.245094195f,
    0.245094195f, 0.756005287f, 1.34390926f, 2.15194559f,
};

typedef struct {
    const uint8_t *tier, *q4, *s4, *q3, *s3, *tail, *alpha, *raw;
    const float (*cb)[4];
    int *rank;                      /* [NB]: row index inside the token's tier */
} Head;

static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static int tier_of(const Head *t, int id) { return t->tier[id >> 2] >> (2 * (id & 3)) & 3; }

static void head_open(const N2 *m, Head *t)
{
    const N2Tensor *v = n2_get(m, "head|vocab_v51");
    int count[4] = {0};
    t->tier = v->data;
    t->q4 = t->tier + NB / 4;
    t->s4 = t->q4 + (size_t)N4 * B4;
    t->q3 = t->s4 + (size_t)N4 * NG * 2;
    t->s3 = t->q3 + (size_t)N3 * B3;
    t->tail = t->s3 + (size_t)N3 * NG * 2;
    t->alpha = t->tail + (size_t)NT * BT;
    t->raw = t->alpha + (size_t)NT * 2;
    if (v->bytes != (size_t)(t->raw - v->data) + (size_t)RAW * D * 2) n2_die("head: unexpected section size");
    t->cb = n2_codebook(m, 1);
    t->rank = n2_alloc(NB * sizeof *t->rank);
    for (int i = 0; i < NB; ++i) t->rank[i] = count[tier_of(t, i)]++;
    if (count[0] != N4 || count[1] != N3 || count[2] != NT) n2_die("head: unexpected tier counts");
}

/* z = (Q9 kron H256 / 16) (signs * x) */
static void head_rotate(const float *q9, const int8_t *signs, const float *x, float *z)
{
    enum { H = D / 9 };
    float t[D];
    for (int i = 0; i < D; ++i) t[i] = x[i] * signs[i] / 16.0f;
    for (int b = 0; b < D; b += H)
        for (int step = 1; step < H; step *= 2)
            for (int i = b; i < b + H; i += 2 * step)
                for (int j = i; j < i + step; ++j) {
                    float a = t[j], c = t[j + step];
                    t[j] = a + c;
                    t[j + step] = a - c;
                }
    for (int a = 0; a < 9; ++a)
        for (int i = 0; i < H; ++i) {
            float sum = 0;
            for (int b = 0; b < 9; ++b) sum += q9[a * 9 + b] * t[b * H + i];
            z[a * H + i] = sum;
        }
}

/* packed normal-float row times planes, decoded in registers: same integers as nf_decode + dot2 */
static inline __attribute__((always_inline)) float nf_dot(const NF *f, int bits, const uint8_t *p, const uint8_t *sc, const int8_t *hi, const int8_t *lo)
{
    const uint8x16_t mask = vdupq_n_u8((uint8_t)((1 << bits) - 1));
    float sum = 0;
    for (int g = 0; g < NG; ++g) {
        int32x4_t h = vdupq_n_s32(0), m0 = h, m1 = h;
        for (int c = 0; c < G; c += 16, p += 2 * bits, hi += 16, lo += 16) {
            uint8x16_t k;
            if (bits == 4) {
                const uint8x8_t v = vld1_u8(p);
                k = vandq_u8(vcombine_u8(vzip1_u8(v, vshr_n_u8(v, 4)), vzip2_u8(v, vshr_n_u8(v, 4))), mask);
            } else {
                uint8_t b[16] = {0};
                memcpy(b, p, 6);
                const uint8x16_t v = vld1q_u8(b);
                const uint16x8_t a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f->t0)), f->sh);
                const uint16x8_t d = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f->t1)), f->sh);
                k = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(d)), mask);
            }
            const int8x16_t w = vqtbl1q_s8(f->hi.val[0], k), x = vld1q_s8(hi);
            h = vdotq_s32(h, w, x);
            m0 = vdotq_s32(m0, w, vld1q_s8(lo));
            m1 = vdotq_s32(m1, vqtbl1q_s8(f->lo.val[0], k), x);
        }
        sum += f->scale * n2_half(u16(sc + 2 * g)) * (float)((int64_t)vaddvq_s32(h) * 65536 + (int64_t)vaddvq_s32(vaddq_s32(m0, m1)) * 256);
    }
    return sum;
}
static float bf16_dot(const uint8_t *p, const float *x)
{
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (int i = 0; i < D; i += 16) {
        const uint16x8_t u = vreinterpretq_u16_u8(vld1q_u8(p + 2 * i)), v = vreinterpretq_u16_u8(vld1q_u8(p + 2 * i + 16));
        a = vfmaq_f32(a, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vld1q_f32(x + i));
        b = vfmaq_f32(b, vreinterpretq_f32_u32(vshll_high_n_u16(u, 16)), vld1q_f32(x + i + 4));
        c = vfmaq_f32(c, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v), 16)), vld1q_f32(x + i + 8));
        d = vfmaq_f32(d, vreinterpretq_f32_u32(vshll_high_n_u16(v, 16)), vld1q_f32(x + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}
/* N2_HEAD=1, single-token steps only: certified winner. NF rows are scored with one SDOT per 16 weights (high planes only).
 * True sum = scale*(65536 wh.xh + 256 (wh.xl + wl.xh)); the rest is at most scale*256*(|wh||xl| + |wl||xh|) (Cauchy-Schwarz),
 * with the scaled norms |wh|, |wl| of each row computed once from the weights. Every row whose upper limit reaches the best exact
 * score is rescored by the original kernel. Losing rows keep the approximate value; the winner and its logit are exact. */
static struct { int *id[4], n[4]; uint8_t *nib; float *a[2], *b[2]; } fast;
static inline float nib_dot(const NF *f, const uint8_t *p, const uint8_t *sc, const int8_t *xe)
{
    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t lv = f->hi.val[0];
    float s[NG + 2]; int32_t hs[NG + 2];
    for (int g = 0; g < NG; ++g) {
        int32x4_t h0 = vdupq_n_s32(0), h1 = h0;
        for (int c = 0; c < G; c += 32, p += 16, xe += 32) {
            const uint8x16_t v = vld1q_u8(p);
            h0 = vdotq_s32(h0, vqtbl1q_s8(lv, vandq_u8(v, mask)), vld1q_s8(xe));
            h1 = vdotq_s32(h1, vqtbl1q_s8(lv, vshrq_n_u8(v, 4)), vld1q_s8(xe + 16));
        }
        hs[g] = vaddvq_s32(vaddq_s32(h0, h1));
        s[g] = n2_half(u16(sc + 2 * g));
    }
    float sum = 0;
    for (int g = 0; g < NG; ++g) sum += s[g] * (float)hs[g];
    return f->scale * 65536.0f * sum;
}
static void fast_open(const Head *t, const NF *f4, const NF *f3)
{
    for (int k = 0; k < 4; ++k) fast.id[k] = n2_alloc(NT * sizeof(int));
    for (int i = 0; i < NB; ++i) { const int k = tier_of(t, i); fast.id[k][fast.n[k]++] = i; }
    fast.nib = n2_alloc((size_t)N3 * B4);
    for (int k = 0; k < 2; ++k) {
        const int rows = k ? N3 : N4; const NF *f = k ? f3 : f4;
        int8_t h[16], l[16];
        vst1q_s8(h, f->hi.val[0]); vst1q_s8(l, f->lo.val[0]);
        fast.a[k] = n2_alloc((size_t)rows * 4); fast.b[k] = n2_alloc((size_t)rows * 4);
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            const uint8_t *p = k ? fast.nib + (size_t)r * B4 : t->q4 + (size_t)r * B4, *sc = (k ? t->s3 : t->s4) + (size_t)r * NG * 2;
            if (k) {
                const uint8_t *q = t->q3 + (size_t)r * B3; uint8_t *o = fast.nib + (size_t)r * B4;
                for (int c = 0; c < D; c += 8, q += 3, o += 4) {
                    const uint32_t v = q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16;
                    for (int j = 0; j < 4; ++j) o[j] = (uint8_t)((v >> 6 * j & 7) | (v >> (6 * j + 3) & 7) << 4);
                }
            }
            double A = 0, B = 0;
            for (int g = 0; g < NG; ++g) {
                long a = 0, b = 0;
                for (int j = g * G / 2; j < (g + 1) * G / 2; ++j) {
                    const int u = p[j] & 15, w = p[j] >> 4;
                    a += h[u] * h[u] + h[w] * h[w]; b += l[u] * l[u] + l[w] * l[w];
                }
                const double s = n2_half(u16(sc + 2 * g));
                A += s * s * a; B += s * s * b;
            }
            fast.a[k][r] = (float)(f->scale * 256 * sqrt(A)); fast.b[k][r] = (float)(f->scale * 256 * sqrt(B));
        }
    }
}
static void fast_head(const Head *t, const NF *f4, const NF *f3, const Planes *q, const int8_t *tail, const float *hx, float *y)
{
    static float *est;
    static int8_t xe[D] __attribute__((aligned(16)));
    if (!est) { est = n2_alloc((size_t)N2_VOCAB * 4); fast_open(t, f4, f3); }
    const float S = q->s[0];
    double nh = 0, nl = 0;
    for (int i = 0; i < D; ++i) { nh += q->hi[i] * q->hi[i]; nl += q->lo[i] * q->lo[i]; }
    nh = sqrt(nh); nl = sqrt(nl);
    for (int i = 0; i < D; i += 32) vst1q_s8(xe + i, vuzp1q_s8(vld1q_s8(q->hi + i), vld1q_s8(q->hi + i + 16))),
                                    vst1q_s8(xe + i + 16, vuzp2q_s8(vld1q_s8(q->hi + i), vld1q_s8(q->hi + i + 16)));
    float best = -1e30f;
#pragma omp parallel reduction(max:best)
    {
#pragma omp for schedule(dynamic, 256) nowait
        for (int r = 0; r < NT; ++r) {
            const float v = n2_half(u16(t->alpha + 2 * (size_t)r)) / 36.0f * S * dot1(tail + (size_t)r * D, q->hi, q->lo, D);
            est[fast.id[2][r]] = v; if (v > best) best = v;
        }
#pragma omp for schedule(dynamic, 16) nowait
        for (int i = NB; i < N2_VOCAB; ++i) { est[i] = bf16_dot(t->raw + (size_t)(i - NB) * D * 2, hx); if (est[i] > best) best = est[i]; }
#pragma omp for schedule(dynamic, 256) nowait
        for (int r = 0; r < N3; ++r) est[fast.id[1][r]] = S * nib_dot(f3, fast.nib + (size_t)r * B4, t->s3 + (size_t)r * NG * 2, xe);
#pragma omp for schedule(dynamic, 256)
        for (int r = 0; r < N4; ++r) est[fast.id[0][r]] = S * nib_dot(f4, t->q4 + (size_t)r * B4, t->s4 + (size_t)r * NG * 2, xe);
    }
    int redo = 0, bad = 0;
    double widest = 0;
    for (int pass = 0; pass < 2; ++pass)        /* pass 0: exact score of the best estimates raises the bar; pass 1: everything that can reach it */
        for (int k = 0; k < 2; ++k) {
            const int rows = k ? N3 : N4;
            int top = 0;
            for (int r = 0; r < rows; ++r) {
                const int id = fast.id[k][r];
                const double lim = S * (fast.a[k][r] * nl + fast.b[k][r] * nh) * 1.0001 + 0.002;
                if (!pass) { if (est[id] > est[fast.id[k][top]]) top = r; if (r < rows - 1) continue; }
                else if (est[id] + lim < best) continue;
                const int w = pass ? r : top, wid = fast.id[k][w];
                const float v = S * (k ? nf_dot(f3, 3, t->q3 + (size_t)w * B3, t->s3 + (size_t)w * NG * 2, q->hi, q->lo)
                                       : nf_dot(f4, 4, t->q4 + (size_t)w * B4, t->s4 + (size_t)w * NG * 2, q->hi, q->lo));
                if (pass) { redo++; bad += fabs(v - est[wid]) > lim; if (lim > widest) widest = lim; est[wid] = v; }
                if (v > best) best = v;
            }
        }
    fprintf(stderr, "HEAD fast: rescored %d of %d rows, widest limit %.4f, limit violations %d\n", redo, N3 + N4, widest, bad);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N2_VOCAB; ++i) y[i] = 30.0f * tanhf(est[i] / 30.0f);
}
extern double n3_t[8];
int n2_npu_head(const float *z, float *y, double *ms);

void n2_head(const N2 *m, const float *h, int n, float *logits)
{
    enum { ROT_LAST = 81 * 4 + D, ROT_BYTES = N2_LAYERS * (2 * 81 * 4 + N2_INNER + D) + 2 * ROT_LAST };
    const double t0 = n2_now();
    static Head t;
    static int8_t *tail;            /* the trellis tail decoded once: 234 MB of int8 WEIGHTS, never results */
    static uint8_t *rot;
    static uint32_t *cb;
    const int fresh = !tail;
    float q9[81], *z = n2_alloc((size_t)n * D * sizeof *z);
    if (!rot) rot = n2_asset(m, "rotations.bin", ROT_BYTES);
    uint8_t *mine = rot + ROT_BYTES - ROT_LAST;
    memcpy(q9, mine, sizeof q9);
    if (fresh) { head_open(m, &t); cb = cb_bytes(m, 1); tail = n2_alloc((size_t)NT * D); }
    for (int v = 0; v < n; ++v)
        head_rotate(q9, (const int8_t *)(mine + sizeof q9), h + (size_t)v * D, z + (size_t)v * D);
    const NF f4 = nf_new(nf4, 4), f3 = nf_new(nf3, 3);
    Planes q = planes_new(z, n, D);
    static int use = -1;
    if (use < 0) use = getenv("N2_HEAD") ? atoi(getenv("N2_HEAD")) : 0;
    const int quick = use && n == 1 && !fresh;      /* N2_HEAD=2: also run the full layer and compare */
    float *full = logits;
    if (quick) {
        fast_head(&t, &f4, &f3, &q, tail, h, logits);
        if (use == 2) full = n2_alloc((size_t)N2_VOCAB * 4);
    }
    if (!quick || use == 2)
#pragma omp parallel for schedule(dynamic, 512)
    for (int id = 0; id < N2_VOCAB; ++id) {
        const int tier = id < NB ? tier_of(&t, id) : 3;
        const size_t k = id < NB ? (size_t)t.rank[id] : 0;
        float a = 0;
        const int8_t *wt = tail + k * D;
        if (tier == 2) {
            if (fresh) for (int i = 0; i < 4; ++i) tile_decode(t.tail + k * BT + i * TILE, 8, cb, (uint32_t *)(void *)(tail + k * D) + i * TILE);
            a = n2_half(u16(t.alpha + 2 * k)) / 36.0f;
        }
        for (int v = 0; v < n; ++v) {
            const int8_t *hi = q.hi + (size_t)v * D, *lo = q.lo + (size_t)v * D;
            float sum;
            if (tier == 3) sum = bf16_dot(t.raw + (size_t)(id - NB) * D * 2, h + (size_t)v * D);
            else if (tier == 2) sum = a * q.s[v] * dot1(wt, hi, lo, D);
            else if (tier) sum = q.s[v] * nf_dot(&f3, 3, t.q3 + k * B3, t.s3 + k * NG * 2, hi, lo);
            else sum = q.s[v] * nf_dot(&f4, 4, t.q4 + k * B4, t.s4 + k * NG * 2, hi, lo);
            full[(size_t)v * N2_VOCAB + id] = 30.0f * tanhf(sum / 30.0f);
        }
    }
    if (full != logits) {
        int a = 0, b = 0; double far = 0;
        for (int i = 0; i < N2_VOCAB; ++i) { if (full[i] > full[a]) a = i; if (logits[i] > logits[b]) b = i; if (fabsf(full[i] - logits[i]) > far) far = fabsf(full[i] - logits[i]); }
        fprintf(stderr, "HEAD check: winner full %d fast %d %s, logit equal %d, largest difference of a losing row %.4f\n", a, b, a == b ? "SAME" : "DIFFERENT", full[a] == logits[b], far);
        free(full);
    }
    /* N2_NPU=1: the NPU proposes the winner of rows 0..9727; every CPU score above stays exact and judges it. */
    if (getenv("N2_NPU") && atoi(getenv("N2_NPU"))) {
        enum { NR = 9728 };
        static float y[NR];
        static int runs;
        double ms = 0;
        if (n2_npu_head(z + (size_t)(n - 1) * D, y, &ms)) {
            const float *e = logits + (size_t)(n - 1) * N2_VOCAB;
            int best = 0, rank = 1;
            double d2 = 0, e2 = 0;
            for (int i = 0; i < NR; ++i) {
                const double d = 30.0f * tanhf(y[i] / 30.0f) - e[i];
                d2 += d * d; e2 += (double)e[i] * e[i];
                if (e[i] > e[best]) best = i;
            }
            for (int i = 0; i < NR; ++i) rank += y[i] > y[best];
            fprintf(stderr, "NPU head run %d: %d rows, %.2f ms, relL2 %.4f against CPU, exact winner %d has NPU rank %d\n", ++runs, NR, ms, sqrt(d2 / e2), best, rank);
        }
    }
    planes_free(&q);
    free(z);
    n3_t[5] += n2_now() - t0;
    fprintf(stderr, "N3 rot %.3f hit %.3f miss %.3f act %.3f router %.3f head %.3f attention %.3f mix+gates %.3f\n", n3_t[0], n3_t[1], n3_t[2], n3_t[3], n3_t[4], n3_t[5], n3_t[6], n3_t[7]);
    memset(n3_t, 0, sizeof n3_t);
}
