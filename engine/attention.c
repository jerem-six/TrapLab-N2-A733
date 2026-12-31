/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Self-attention for local and global layers, with KV cache and short-convolution state.
 * Order: project -> k,v short conv -> q: scale, clip; k: clip; v: rms norm; rel: scale, clip -> log-position factor on
 * q and rel (global) -> q.k/sqrt(128) + rel bias - sink -> softmax with one extra zero logit -> output gate -> o_proj. */
#include "n2e.h"
#include "crew.h"
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

void n2_kv_init(N2KV *kv, int cap) {
    memset(kv, 0, sizeof *kv);
    kv->cap = cap;
    kv->hk = n2_alloc((size_t)cap * N2_KD * sizeof(float));
    kv->hv = n2_alloc((size_t)cap * N2_KD * sizeof(float));
}

void n2_kv_free(N2KV *kv) {
    free(kv->hk);
    free(kv->hv);
    memset(kv, 0, sizeof *kv);
}

static float dot(const float *a, const float *b, int n) {
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* Optional per-channel scale, then limit the L2 norm to `limit`, then multiply by tau. */
static void clip(float *x, const float *scale, int n, float limit, float tau) {
    if (scale)
        for (int i = 0; i < n; i++) x[i] *= scale[i];
    float norm = sqrtf(dot(x, x, n));
    float f = tau * (norm > limit ? limit / norm : 1.0f);
    for (int i = 0; i < n; i++) x[i] *= f;
}

enum { S = N2_HEADS / N2_KVH };
typedef struct { const N2Attn *a; const N2KV *kv; const float *q, *rel, *sink, *gate; int start, n; float score_scale, *y; } HeadJob;
/* One token and one key/value head. Both callers below use this same compiled code. */
static __attribute__((noinline)) void head_one(const HeadJob *j_, int t, int k0, float *s, float (*bias)[N2_RELX])
{
    const N2Attn *a = j_->a; const N2KV *kv = j_->kv;
    const float *q = j_->q, *rel = j_->rel, *sink = j_->sink, score_scale = j_->score_scale;
    const int start = j_->start, n = j_->n;
    float *y = j_->y;
    const size_t f = sizeof(float);
                const int pos = start + t, len = start + n;
                const int lo = !a->global && pos >= N2_WINDOW ? pos - N2_WINDOW + 1 : 0;
                const int nb = pos + 1 < N2_RELX ? pos + 1 : N2_RELX;
                const float *qq = q + (size_t)t * N2_QD + k0 * S * N2_HD, *sk = sink + (size_t)t * N2_HEADS + k0 * S;
                const float *kk = kv->hk + (size_t)k0 * kv->cap * N2_HD, *vv = kv->hv + (size_t)k0 * kv->cap * N2_HD;
                float top[S] = {0}, sum[S];
                for (int c = 0; c < S; c++) {
                    const float *rh = rel + ((size_t)t * N2_HEADS + k0 * S + c) * N2_DREL;
                    memset(bias[c], 0, (size_t)nb * f);
                    for (int r = 0; r < N2_DREL; r++)
                        for (int d = 0; d < nb; d++) bias[c][d] += rh[r] * a->rel_proj[r * N2_RELX + d];
                }
                for (int j = lo; j <= pos; j++) {
                    const float *x = kk + (size_t)j * N2_HD;
                    float32x4_t u[S];                     /* one running sum per head, multiply then add: same order and rounding as dot() */
                    for (int c = 0; c < S; c++) u[c] = vdupq_n_f32(0);
                    for (int i = 0; i < N2_HD; i += 4) {
                        const float32x4_t e = vld1q_f32(x + i);
                        for (int c = 0; c < S; c++) u[c] = vaddq_f32(u[c], vmulq_f32(vld1q_f32(qq + c * N2_HD + i), e));
                    }
                    for (int c = 0; c < S; c++) {
                        float z = score_scale * (((vgetq_lane_f32(u[c], 0) + vgetq_lane_f32(u[c], 1)) + vgetq_lane_f32(u[c], 2)) + vgetq_lane_f32(u[c], 3)) - sk[c];
                        if (pos - j < N2_RELX) z += bias[c][pos - j];
                        if (z > top[c]) top[c] = z;
                        s[c * len + j] = z;
                    }
                }
                for (int c = 0; c < S; c++) {
                    sum[c] = expf(-top[c]);
                    for (int j = lo; j <= pos; j++) sum[c] += s[c * len + j] = expf(s[c * len + j] - top[c]);
                }
                for (int j = lo; j <= pos; j++)
                    for (int c = 0; c < S; c++) {
                        const float w = s[c * len + j] / sum[c], *x = vv + (size_t)j * N2_HD;
                        float *restrict yh = y + (size_t)t * N2_QD + (k0 * S + c) * N2_HD;
                        for (int i = 0; i < N2_HD; i++) yh[i] += w * x[i];
                    }
}
static void head_part(void *arg, int from, int to)
{
    const HeadJob *j = arg;
    float *s = n2_alloc(S * (size_t)(j->start + j->n) * sizeof(float)), bias[S][N2_RELX];
    for (int i = from; i < to; i++) head_one(j, i / N2_KVH, i % N2_KVH, s, bias);
    free(s);
}
static void open_part(void *arg, int from, int to)       /* output gate */
{
    const HeadJob *j = arg;
    for (size_t i = (size_t)from * N2_QD; i < (size_t)to * N2_QD; i++) j->y[i] /= 1.0f + expf(-j->gate[i]);
}

void n2_attention(const N2Attn *a, N2KV *kv, const float *xq, const float *xk, const float *xv, int n, float *out) {
    const float qk_limit = 22.627416997969522f, rel_limit = 8.0f, score_scale = 1.0f / sqrtf((float)N2_HD);
    const int start = kv->len;
    if (n <= 0) return;
    if (n > kv->cap - start) n2_die("n2_attention: KV cache full (%d + %d > %d)", start, n, kv->cap);

    const size_t f = sizeof(float), nn = (size_t)n;
    float *q = n2_alloc(nn * N2_QD * f), *gate = n2_alloc(nn * N2_QD * f), *y = n2_alloc(nn * N2_QD * f);
    float *rel = n2_alloc(nn * N2_HEADS * N2_DREL * f), *sink = n2_alloc(nn * N2_HEADS * f);
    float *k = n2_alloc(nn * N2_KD * f), *v = n2_alloc(nn * N2_KD * f);   /* new rows only */

    extern void gate_begin(const N2Lin*,const N2Lin*,const float*,float*);
    extern void gate_end(const N2Lin*,const float*,float*);
    if(n==1) gate_begin(&a->gate,&a->q,xq,gate);
    n2_lin_share(1);
    n2_lin(&a->q, xq, n, q);
    if(n!=1) n2_lin(&a->gate, xq, n, gate);
    n2_lin(&a->rel, xq, n, rel);
    if (xk != xq) n2_lin_share(0);
    n2_matmul(a->sink, N2_HEADS, N2_D, xq, n, sink);
    n2_lin(&a->k, xk, n, k);
    n2_lin(&a->v, xv, n, v);
    n2_lin_share(0);
    if (a->global) {
        n2_dynamic_conv(a->k_stat, a->k_dyn, kv->k_tail, k, xk, n, k);
        n2_dynamic_conv(a->v_stat, a->v_dyn, kv->v_tail, v, xv, n, v);
    } else {
        n2_static_conv(a->k_conv, kv->k_tail, k, n, N2_KD, k);
        n2_static_conv(a->v_conv, kv->v_tail, v, n, N2_KD, v);
    }

    for (int t = 0; t < n; t++) {
        float tau = 1.0f;
        if (a->global) tau += 0.1f * logf(fmaxf(1.0f, (float)(start + t + 1) / 8192.0f));
        for (int h = 0; h < N2_KVH; h++) clip(k + (size_t)t * N2_KD + h * N2_HD, NULL, N2_HD, qk_limit, 1.0f);
        for (int h = 0; h < N2_HEADS; h++) {
            clip(q + (size_t)t * N2_QD + h * N2_HD, a->q_scale + h * N2_HD, N2_HD, qk_limit, tau);
            clip(rel + ((size_t)t * N2_HEADS + h) * N2_DREL, a->rel_scale + h * N2_DREL, N2_DREL, rel_limit, tau);
        }
    }
    n2_rms_norm(v, NULL, n * N2_KVH, N2_HD, v);

    /* head-major copy [kvh][position][128]: contiguous scans instead of one 4096-byte step per position */
    for (int t = start; t < start + n; t++)
        for (int h = 0; h < N2_KVH; h++) {
            const size_t to = ((size_t)h * kv->cap + t) * N2_HD, from = (size_t)(t - start) * N2_KD + h * N2_HD;
            memcpy(kv->hk + to, k + from, N2_HD * f);
            memcpy(kv->hv + to, v + from, N2_HD * f);
        }
    extern double n2_at[6];
    const double th = n2_now();
    HeadJob job = { a, kv, q, rel, sink, gate, start, n, score_scale, y };
    if (n > 1) crew(head_part, &job, n * N2_KVH, 2);
    else
#pragma omp parallel
    {
        float *s = n2_alloc(S * (size_t)(start + n) * f), bias[S][N2_RELX];
#pragma omp for schedule(dynamic, 1)
        for (int k0 = 0; k0 < N2_KVH; k0++) head_one(&job, 0, k0, s, bias);
        free(s);
    }

    n2_at[5] += n2_now() - th;
    if(n==1) gate_end(&a->gate,xq,gate);
    if (n > 1) crew(open_part, &job, n, 1); else open_part(&job, 0, 1);
    n2_lin(&a->o, y, n, out);
    kv->len += n;
    free(q); free(gate); free(y); free(rel); free(sink); free(k); free(v);
}
