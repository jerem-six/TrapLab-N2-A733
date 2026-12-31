/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Expert block of any layer: router, top 8, experts (rates 4-8, decoded on use), weighted sum. No global state.
 * -DN2_EXPERT_BF16 rounds the decoded rotated weights to bf16; for comparison only. */
#include <sched.h>
#include <pthread.h>
#include "n2e.h"
#include "kern.h"
#include "crew.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

enum { STEPS = 144, TILE_W = 576, SIDE_ROT_DN = 81 * 4 + N2_INNER, LAYER_ROT = 2 * 81 * 4 + N2_INNER + N2_D,
       ROT_BYTES = N2_LAYERS * LAYER_ROT + 2 * (81 * 4 + N2_D) };

typedef struct {
    int layer, cols, had;               /* input width; Hadamard size = cols / 9 */
    const uint8_t *packed[9];    /* by rate, 4..8; NULL if the layer has no expert at that rate */
    const uint8_t *alpha;        /* f16 LE [NE][D], maybe unaligned */
    const float (*cb)[4];
    float q9[81];
    int8_t signs[N2_D];
    int rate[N2_NE], slot[N2_NE];   /* slot = position inside the rate group (ascending expert ID) */
} Side;

static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

static const N2Tensor *sized(const N2 *m, int layer, const char *side, const char *what, size_t bytes)
{
    const N2Tensor *t = n2_get(m, "L%02d|%s::%s", layer, side, what);
    if (t->bytes != bytes) n2_die("L%02d %s %s: %zu bytes, expected %zu", layer, side, what, t->bytes, bytes);
    return t;
}

static void load_side(const N2 *m, int layer, const char *name, int cols, const uint8_t *rot, Side *s)
{
    int count[9] = {0};
    char key[16];
    s->layer = layer;
    s->cols = cols;
    s->had = cols / 9;
    s->cb = n2_codebook(m, 0);
    memcpy(s->q9, rot, sizeof s->q9);
    memcpy(s->signs, rot + sizeof s->q9, (size_t)cols);
    s->alpha = sized(m, layer, name, "alpha", (size_t)N2_NE * N2_D * 2)->data;
    const uint8_t *rates = sized(m, layer, name, "rates", N2_NE)->data;
    for (int e = 0; e < N2_NE; ++e) {
        int r = rates[e];
        if (r < 4 || r > 8) n2_die("L%02d %s: expert %d has unsupported rate %d", layer, name, e, r);
        s->rate[e] = r;
        s->slot[e] = count[r]++;
    }
    for (int r = 4; r <= 8; ++r) {
        s->packed[r] = NULL;
        if (!count[r]) continue;
        snprintf(key, sizeof key, "p_r%d", r);
        s->packed[r] = sized(m, layer, name, key, (size_t)count[r] * N2_D * (cols / TILE_W) * r * 18)->data;
    }
}

static const uint32_t *expert_cb;   /* byte codebook, built once */

static float decode_row(const Side *s, int e, int row, uint32_t *w)
{
    int r = s->rate[e], tiles = s->cols / TILE_W, bytes = r * 18;
    const uint8_t *p = s->packed[r] + ((size_t)s->slot[e] * N2_D + row) * tiles * bytes;
    for (int t = 0; t < tiles; ++t, p += bytes) tile_decode(p, r, expert_cb, w + t * STEPS);
    return n2_half(u16(s->alpha + 2 * ((size_t)e * N2_D + row))) / 36.0f;
}

/* z = (Q9 kron H / sqrt(had)) (signs * x) */
static void rotate(const Side *s, const float *x, float *z)
{
    int h = s->had;
    float t[N2_D], norm = 1.0f / sqrtf((float)h);
    for (int i = 0; i < s->cols; ++i) t[i] = x[i] * s->signs[i] * norm;
    for (int b = 0; b < 9; ++b)
        for (int step = 1; step < h; step *= 2)
            for (int i = 0; i < h; i += 2 * step)
                for (int j = i; j < i + step; ++j) {
                    float *v = t + b * h, a = v[j], c = v[j + step];
                    v[j] = a + c;
                    v[j + step] = a - c;
                }
    memset(z, 0, (size_t)s->cols * sizeof *z);
    for (int a = 0; a < 9; ++a)                 /* same order of additions, loops exchanged so they vectorize */
        for (int b = 0; b < 9; ++b) {
            const float f = s->q9[a * 9 + b], *restrict u = t + b * h;
            float *restrict o = z + a * h;
            for (int i = 0; i < h; ++i) o[i] += f * u[i];
        }
}

/* Bounded cache of decoded expert WEIGHTS (int8, bit-identical to decode-on-use; never activations or answers).
 * Looped layers 6-17 fill it during prompts; in single-token steps every layer competes by use count. A block is one expert side in units of UNIT bytes.
 * Slot replacement: free slot first, then the least used slot if it was used less often than the newcomer. */
enum { UNIT = N2_D * N2_INNER };
typedef struct { int owner; } Slot;
static struct { int ready, slots; int8_t *mem; Slot *slot; int where[N2_LAYERS * N2_NE]; unsigned uses[N2_LAYERS * N2_NE]; } cache;

static int one_token;

/* N2_POLICY=1: score = tokens served, newer tokens weighing more (GROW per token); 0 = plain use count.
 * Passes 1-2 of a prompt never evict (the held expert is needed again); later only what the prompt has finished with. */
#define GROW 1.035
static int policy = 1, pass_no;
static double score[N2_LAYERS * N2_NE], now_w = 1, touch_w;
static long n_hit, n_miss;
static FILE *trace_f;
static int policy_slot(int id)      /* slot to (re)use for expert id, or -1 */
{
    int best = -1;
    if (!one_token && id < 6 * N2_NE) return -1;
    for (int i = 0; i < cache.slots; ++i) {
        const int o = cache.slot[i].owner;
        if (o < 0) return i;
        if (!one_token && (pass_no < 3 || o >= id)) continue;
        if (best < 0 || score[o] < score[cache.slot[best].owner]) best = i;
    }
    return best >= 0 && score[cache.slot[best].owner] * 3.0 < score[id] ? best : -1;
}

/* Idle A55 cores touch the arena in slot order ahead of the decoder (no decoding): saves the zeroing page faults. */
static struct { uint8_t *p; size_t bytes, next; } pre;
static void *prefault(void *arg)
{
    enum { CHUNK = 8 << 20 };
    cpu_set_t set;
    (void)arg;
    CPU_ZERO(&set);
    for (int i = 0; i < 6; ++i) CPU_SET(i, &set);
    if (sched_setaffinity(0, sizeof set, &set)) return NULL;
    for (;;) {
        size_t at = __atomic_fetch_add(&pre.next, CHUNK, __ATOMIC_RELAXED);
        if (at >= pre.bytes) return NULL;
        size_t n = pre.bytes - at < CHUNK ? pre.bytes - at : CHUNK;
        if (madvise(pre.p + at, n, 23 /* MADV_POPULATE_WRITE: never alters contents */)) return NULL;
    }
}

static void cache_init(void)
{
    const char *mb = getenv("N2_CACHE_MB");
    size_t bytes = (size_t)(mb ? atol(mb) : 5000) << 20;
    cache.ready = 1;
    cache.slots = (int)(bytes / (3 * (size_t)UNIT));
    for (int i = 0; i < N2_LAYERS * N2_NE; ++i) cache.where[i] = -1;
    if (!cache.slots) return;
    void *p = mmap(NULL, cache.slots * 3 * (size_t)UNIT, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) { cache.slots = 0; return; }
    madvise(p, cache.slots * 3 * (size_t)UNIT, MADV_HUGEPAGE);
    cache.mem = p;
    pre.p = p;
    pre.bytes = cache.slots * 3 * (size_t)UNIT;
    const char *pt = getenv("N2_PREFAULT");
    for (int i = 0; i < (pt ? atoi(pt) : 4); ++i) {
        pthread_t th;
        if (!pthread_create(&th, NULL, prefault, NULL)) pthread_detach(th);
    }
    cache.slot = n2_alloc((size_t)cache.slots * sizeof *cache.slot);
    for (int i = 0; i < cache.slots; ++i) cache.slot[i].owner = -1;
}

/* gu (2 units) is always projected first and picks the slot; dn (1 unit) follows in the same slot. */
static int8_t *cache_get(const Side *s, int e, int *fill)
{
    static int fresh;
    if (!cache.ready) cache_init();
    if (!cache.slots) return NULL;
    const int id = s->layer * N2_NE + e, gu = s->cols == N2_D;
    if (gu) {
        fresh = 0;
        cache.uses[id]++;
        score[id] += touch_w;
        if (cache.where[id] >= 0) n_hit++; else n_miss++;
        if (policy && cache.where[id] < 0) {
            const int b = policy_slot(id);
            if (b < 0) return NULL;
            if (cache.slot[b].owner >= 0) cache.where[cache.slot[b].owner] = -1;
            cache.slot[b].owner = id;
            cache.where[id] = b;
            fresh = 1;
        }
        /* multi-token passes admit only the looped layers; single-token steps admit every layer by use count */
        if (cache.where[id] < 0 && !one_token && (s->layer < 6 || s->layer >= 18)) return NULL;
        if (cache.where[id] < 0) {
            int best = 0;
            for (int i = 0; i < cache.slots; ++i) {
                if (cache.slot[i].owner < 0) { best = i; break; }
                if (cache.uses[cache.slot[i].owner] < cache.uses[cache.slot[best].owner]) best = i;
            }
            const int old = cache.slot[best].owner;
            if (old >= 0 && cache.uses[old] >= cache.uses[id]) return NULL;
            if (old >= 0) cache.where[old] = -1;
            cache.slot[best].owner = id;
            cache.where[id] = best;
            fresh = 1;
        }
    }
    if (cache.where[id] < 0) return NULL;
    *fill = fresh;
    return cache.mem + (size_t)cache.where[id] * 3 * UNIT + (gu ? 0 : 2 * (size_t)UNIT);
}

/* y[n][D] = W x[n][cols]; each row is decoded once for all n vectors, and rows are independent */
double n3_t[8];
typedef struct { const Side *s; const float *x; Planes q; } RotJob;
static void rot_part(void *arg, int from, int to)
{
    const RotJob *j = arg;
    float z[N2_D];
    for (int v = from; v < to; ++v) { rotate(j->s, j->x + (size_t)v * j->s->cols, z); planes_set(j->q, z, v); }
}
static Planes rotated(const Side *s, const float *x, int n)
{
    if (n > 1) { RotJob j = { s, x, planes_room(n, s->cols) }; crew(rot_part, &j, n, 1); return j.q; }
    float *z = n2_alloc((size_t)n * s->cols * sizeof *z);
#pragma omp parallel for schedule(dynamic, 1) if (n > 2)
    for (int v = 0; v < n; ++v) rotate(s, x + (size_t)v * s->cols, z + (size_t)v * s->cols);
    Planes q = planes_new(z, n, s->cols);
    free(z);
    return q;
}

/* pre: planes of ALL tokens' inputs, rotated once per visit; who: the tokens this expert serves */
int gpu_start(const uint32_t *tab, const uint8_t *p, int r, int rows, int tiles);
const uint8_t *gpu_wait(int rows, int cols);
void gpu_done(void);

typedef struct { const Side *s; int e, fill, n; int8_t *c; Planes q; const int *who; float *y; } RowJob;
enum { ROWS = 8 };
static void row_part(void *arg, int from, int to)       /* the loop in project(), for several tokens */
{
    const RowJob *j = arg;
    const size_t cols = (size_t)j->s->cols;
    uint32_t tmp[ROWS][N2_D / 4];
    const int8_t *w[ROWS];
    float scale[ROWS];
    for (; from < to; from += ROWS) {                   /* decode a few rows, then take a few tokens at a time: both stay in L1 */
        const int rows = to - from < ROWS ? to - from : ROWS;
        for (int r = 0; r < rows; ++r) {
            const int row = from + r;
            uint32_t *d = j->c ? (uint32_t *)(void *)(j->c + row * cols) : tmp[r];
            scale[r] = !j->c || j->fill ? decode_row(j->s, j->e, row, d)
                                        : n2_half(u16(j->s->alpha + 2 * ((size_t)j->e * N2_D + row))) / 36.0f;
            w[r] = (const int8_t *)d;
        }
        int v = 0;
        for (; v + 4 <= j->n; v += 4) {
            const int8_t *hi[4], *lo[4];
            float d[4], unit[4];
            for (int k = 0; k < 4; ++k) {
                const size_t i = j->who ? (size_t)j->who[v + k] : (size_t)(v + k);
                hi[k] = j->q.hi + i * cols; lo[k] = j->q.lo + i * cols; unit[k] = j->q.s[i];
            }
            for (int r = 0; r < rows; ++r) {
                dot1x4(w[r], hi, lo, j->s->cols, d);
                for (int k = 0; k < 4; ++k) j->y[(size_t)(v + k) * N2_D + from + r] = scale[r] * unit[k] * d[k];
            }
        }
        for (; v < j->n; ++v) {
            const size_t i = j->who ? (size_t)j->who[v] : (size_t)v;
            for (int r = 0; r < rows; ++r)
                j->y[(size_t)v * N2_D + from + r] = scale[r] * j->q.s[i] * dot1(w[r], j->q.hi + i * cols, j->q.lo + i * cols, j->s->cols);
        }
    }
}

static int many;                /* tokens in this pass; helpers join when it is more than one */
static void project(const Side *s, int e, const float *x, const Planes *pre, const int *who, int n, float *y)
{
    const double t0 = n2_now();
    Planes q = pre ? *pre : rotated(s, x, n);
    const double t1 = n2_now();
    n3_t[0] += t1 - t0;
    int fill = 0;
    int8_t *c = cache_get(s, e, &fill);
    const size_t cols = (size_t)s->cols;
    /* N2_GPU=1: on a miss the GPU decodes the last rows while the CPU decodes the others; same bits either way */
    static int share = -1;
    if (share < 0) { const char *v = getenv("N2_GPU_ROWS"); share = v ? atoi(v) : 448; if (share < 0 || share > N2_D) share = 448; }
    int split = N2_D;
    if (share && (!c || fill)) {
        const int r = s->rate[e], tiles = s->cols / TILE_W;
        if (gpu_start(expert_cb, s->packed[r] + ((size_t)s->slot[e] * N2_D + N2_D - share) * tiles * r * 18, r, share, tiles)) split = N2_D - share;
    }
    const uint8_t *gd = NULL;
    if (many > 1 && split == N2_D) {
        RowJob j = { s, e, fill, n, c, q, pre ? who : NULL, y };
        crew(row_part, &j, N2_D, n < 4 ? 2 * ROWS : ROWS);
    } else for (int part = 0; part < 2; ++part) {
    const int from = part ? split : 0, to = part ? N2_D : split;
    if (from == to) continue;
    if (part) gd = gpu_wait(share, s->cols);
#pragma omp parallel for schedule(dynamic, 32)
    for (int row = from; row < to; ++row) {
        uint32_t tmp[N2_D / 4], *w = c ? (uint32_t *)(void *)(c + row * cols) : tmp;
        const float scale = !gd && (!c || fill) ? decode_row(s, e, row, w)
                                       : n2_half(u16(s->alpha + 2 * ((size_t)e * N2_D + row))) / 36.0f;
        if (gd) memcpy(w, gd + (size_t)(row - split) * cols, cols);
        for (int v = 0; v < n; ++v) {
            const size_t i = pre ? (size_t)who[v] : (size_t)v;
            y[(size_t)v * N2_D + row] = scale * q.s[i] * dot1((const int8_t *)w, q.hi + i * cols, q.lo + i * cols, s->cols);
        }
    }
    }
    if (gd) gpu_done();
    if (!pre) planes_free(&q);
    n3_t[c && !fill ? 1 : 2] += n2_now() - t1;
}

/* out = dn(4 tanh(g/4) sigmoid(g) * 25 tanh(u/25)), with [g, u] = gu(x) */
typedef struct { const float *g; float *h; } ActJob;
static void act_part(void *arg, int from, int to)
{
    const ActJob *j = arg;
    for (int k = from; k < to; ++k) {           /* k counts blocks of 64 values */
        const int v = k / (N2_INNER / 64), at = k % (N2_INNER / 64) * 64;
        for (int i = at; i < at + 64; ++i) {
            float a = j->g[(size_t)v * N2_D + i], u = j->g[(size_t)v * N2_D + N2_INNER + i];
            j->h[(size_t)v * N2_INNER + i] = 4.0f * tanhf(a / 4.0f) / (1.0f + expf(-a)) * 25.0f * tanhf(u / 25.0f);
        }
    }
}
static void expert(const Side *gu, const Side *dn, int e, const Planes *pre, const int *who, int n, float *out)
{
    float *g = n2_alloc((size_t)n * N2_D * sizeof *g), *h = n2_alloc((size_t)n * N2_INNER * sizeof *h);
    project(gu, e, NULL, pre, who, n, g);
    const double t0 = n2_now();
    if (n > 1) { ActJob j = { g, h }; crew(act_part, &j, n * (N2_INNER / 64), 1); }
    else
#pragma omp parallel for collapse(2) schedule(static)
    for (int v = 0; v < n; ++v)
        for (int i = 0; i < N2_INNER; ++i) {
            float a = g[(size_t)v * N2_D + i], u = g[(size_t)v * N2_D + N2_INNER + i];
            h[(size_t)v * N2_INNER + i] = 4.0f * tanhf(a / 4.0f) / (1.0f + expf(-a)) * 25.0f * tanhf(u / 25.0f);
        }
    n3_t[3] += n2_now() - t0;
    project(dn, e, h, NULL, NULL, n, out);
    free(g);
    free(h);
}

/* Top 8 by sigmoid + bias; weights use the unbiased sigmoid and sum to 8. */
static inline float route_score(const uint8_t *gate, const float *x, int e)
{
    const uint8_t *scale = gate + N2_NE * N2_D;
    float sum = 0;
    for (int g = 0; g < N2_D / 64; ++g) {
        float part = 0;
#pragma omp simd reduction(+:part)
        for (int i = g * 64; i < g * 64 + 64; ++i) part += (float)(gate[e * N2_D + i] - 127) * x[i];
        sum += part * n2_half(u16(scale + 2 * (e * (N2_D / 64) + g)));
    }
    return 1.0f / (1.0f + expf(-sum));
}
static void route_pick(const float *p, const float *bias, int *id, float *wt)
{
    float total = 0;
    int used[N2_NE] = {0};
    for (int k = 0; k < N2_TOPK; ++k) {
        int best = -1;
        for (int e = 0; e < N2_NE; ++e)
            if (!used[e] && (best < 0 || p[e] + bias[e] > p[best] + bias[best])) best = e;
        used[best] = 1;
        id[k] = best;
        total += p[best];
    }
    for (int k = 0; k < N2_TOPK; ++k) wt[k] = 8.0f * p[id[k]] / total;
}

static void route(const uint8_t *gate, const float *bias, const float *x, int *id, float *wt)
{
    float p[N2_NE];
#pragma omp parallel for schedule(dynamic, 8)
    for (int e = 0; e < N2_NE; ++e) p[e] = route_score(gate, x, e);
    route_pick(p, bias, id, wt);
}
typedef struct { const uint8_t *gate; const float *bias, *x; int *id; float *wt; } RouteJob;
static void route_part(void *arg, int from, int to)
{
    const RouteJob *j = arg;
    for (int t = from; t < to; ++t) {
        float p[N2_NE];
        for (int e = 0; e < N2_NE; ++e) p[e] = route_score(j->gate, j->x + (size_t)t * N2_D, e);
        route_pick(p, j->bias, j->id + t * N2_TOPK, j->wt + t * N2_TOPK);
    }
}

/* Up to two bypassed experts per visit runs on the A55 team. No cache or score writes from helper threads. */
enum { HELPERS=6 };
static pthread_barrier_t launch_bar, phase_bar, finish_bar;
static struct {
    const Side *gu,*dn;
    int e,second;
    Planes pre, inner;
    float g[N2_D],h[N2_INNER],out[N2_D],out2[N2_D];
} job;
static void part_rows(const Side *s, const Planes *q, float *dest, int tid) {
    const int start=N2_D*tid/HELPERS, end=N2_D*(tid+1)/HELPERS;
    uint32_t tmp[N2_D/4];
    for (int r=start;r<end;r++){
        float scale=decode_row(s,job.e,r,tmp);
        dest[r]=scale*q->s[0]*dot1((const int8_t*)tmp,q->hi,q->lo,s->cols);
    }
}
static void *helper(void *arg) {
    int tid=(int)(intptr_t)arg;
    cpu_set_t set; CPU_ZERO(&set);CPU_SET(tid,&set);
    if(sched_setaffinity(0,sizeof set,&set))n2_die("helper affinity");
    for(;;) {
        pthread_barrier_wait(&launch_bar);
        int passes=job.second>=0?2:1;
        for(int pass=0;pass<passes;pass++){
        part_rows(job.gu,&job.pre,job.g,tid);
        pthread_barrier_wait(&phase_bar);
        if(!tid) {
            for(int i=0;i<N2_INNER;i++){
                float a=job.g[i],u=job.g[i+N2_INNER];
                job.h[i]=4.0f*tanhf(a/4.0f)/(1.0f+expf(-a))*25.0f*tanhf(u/25.0f);
            }
            float z[N2_INNER];
            rotate(job.dn,job.h,z);
            job.inner=planes_new(z,1,N2_INNER);
        }
        pthread_barrier_wait(&phase_bar);
        part_rows(job.dn,&job.inner,pass?job.out2:job.out,tid);
        if(pass+1<passes){
            pthread_barrier_wait(&phase_bar);
            if(!tid){planes_free(&job.inner);job.e=job.second;}
            pthread_barrier_wait(&phase_bar);
        }
        }
        pthread_barrier_wait(&finish_bar);
    }
    return NULL;
}
static int dispatch(const Side *gu,const Side *dn,const Planes *q,int *ids){
    if(!cache.ready||!cache.slots||!policy)return -1;
    int pick=-1;job.second=-1;
    for(int k=0;k<N2_TOPK;k++){
        int e=ids[k], ix=gu->layer*N2_NE+e;
        if(cache.where[ix]>=0)continue;
        double old=score[ix];score[ix]=old+now_w;
        int slot=policy_slot(ix);score[ix]=old;
        if(slot<0){if(pick<0) pick=e; else {job.second=e;break;}}
    }
    if(pick<0)return -1;
    static int init;
    if(!init){
        init=1;
        if(pthread_barrier_init(&launch_bar,NULL,HELPERS+1)||pthread_barrier_init(&phase_bar,NULL,HELPERS)||pthread_barrier_init(&finish_bar,NULL,HELPERS+1))n2_die("barrier");
        for(int i=0;i<HELPERS;i++){
            pthread_t th;
            if(pthread_create(&th,NULL,helper,(void*)(intptr_t)i))n2_die("helper");
            pthread_detach(th);
        }
    }
    int fill=0;touch_w=now_w;
    if(cache_get(gu,pick,&fill))n2_die("cache bypass");
    if(job.second>=0 && cache_get(gu,job.second,&fill)) n2_die("second cache bypass");
    job.gu=gu;job.dn=dn;job.e=pick;job.pre=*q;
    pthread_barrier_wait(&launch_bar);
    return pick;
}


void n2_moe(const N2 *m, int layer, const float *x, int n, float *y)
{
    if (layer < 0 || layer >= N2_LAYERS) n2_die("n2_moe: bad layer %d", layer);
    if (n <= 0) return;
    one_token = n <= 8;
    if (layer == 0) {
        static int seen;
        if (!seen++) {
            const char *e = getenv("N2_POLICY"), *f = getenv("N2_TRACE");
            if (e) policy = atoi(e);
            if (f) trace_f = fopen(f, "w");
        } else printf("cache policy %d: hits %ld misses %ld\n", policy, n_hit, n_miss);
        n_hit = n_miss = 0;
        pass_no = 0;
        for (int t = 0; t < n; ++t) now_w *= GROW;
    }
    if (layer == 6) pass_no++;
    if (trace_f) fprintf(trace_f, "%d %d %d", layer, pass_no, n);
    if (!expert_cb) expert_cb = cb_bytes(m, 0);
    static Side sides[N2_LAYERS][2];            /* pointers and rotations only; loaded once per layer */
    static uint8_t *rot;
    const double t0 = n2_now();
    Side *dn = &sides[layer][0], *gu = &sides[layer][1];
    if (!gu->cols) {
        if (!rot) rot = n2_asset(m, "rotations.bin", ROT_BYTES);
        load_side(m, layer, "dn", N2_INNER, rot + layer * LAYER_ROT, dn);
        load_side(m, layer, "gu", N2_D, rot + layer * LAYER_ROT + SIDE_ROT_DN, gu);
    }

    const N2Tensor *gate = n2_get(m, "side|layers.%d.mlp.gate.weight", layer);
    const N2Tensor *all = n2_get(m, "bias|e_score_correction_bias");
    if (gate->bytes != (size_t)N2_NE * (N2_D + N2_D / 64 * 2) || all->bytes != (size_t)N2_LAYERS * N2_NE * 4)
        n2_die("unexpected router tensor size, layer %d", layer);
    float bias[N2_NE];
    memcpy(bias, all->data + (size_t)layer * sizeof bias, sizeof bias);

    size_t D = N2_D, N = (size_t)n;
    int *id = n2_alloc(N * N2_TOPK * sizeof *id), *who = n2_alloc(N * sizeof *who);
    float *wt = n2_alloc(N * N2_TOPK * sizeof *wt), *w = n2_alloc(N * sizeof *w);
    float *out = n2_alloc(N * D * sizeof *out), *acc = n2_alloc(N * D * sizeof *acc);
    many = n;
    if (n > 1) { RouteJob j = { gate->data, bias, x, id, wt }; crew(route_part, &j, n, 1); }
    else route(gate->data, bias, x, id, wt);
    n3_t[4] += n2_now() - t0;
    const double tr = n2_now();
    Planes pre = rotated(gu, x, n);
    n3_t[0] += n2_now() - tr;
    int pick=n==1&&!trace_f?dispatch(gu,dn,&pre,id):-1;
    float rest[N2_TOPK][N2_D],coeff[N2_TOPK];
    int count=0,index=-1,index2=-1;
    for (int e = 0; e < N2_NE; ++e) {
        int c = 0;
        for (int t = 0; t < n; ++t)
            for (int k = 0; k < N2_TOPK; ++k)
                if (id[t * N2_TOPK + k] == e) {
                    w[c] = wt[t * N2_TOPK + k];
                    who[c++] = t;
                }
        if (!c) continue;
        touch_w = 0;
        for (int v = 0; v < c; ++v) touch_w += now_w * pow(GROW, who[v] - n + 1);
        if (trace_f) { fprintf(trace_f, " %d:", e); for (int v = 0; v < c; ++v) fprintf(trace_f, v ? ",%d" : "%d", who[v]); }
        if(pick>=0){
            coeff[count]=w[0];
            if(e==pick)index=count;
            else if(e==job.second)index2=count;
            else expert(gu,dn,e,&pre,who,c,rest[count]);
            count++;continue;
        }
        expert(gu, dn, e, &pre, who, c, out);
        for (int v = 0; v < c; ++v)
            for (size_t i = 0; i < D; ++i) acc[who[v] * D + i] += w[v] * out[v * D + i];
    }
    if (trace_f) { fputc('\n', trace_f); fflush(trace_f); }
    if(pick>=0){
        pthread_barrier_wait(&finish_bar);
        planes_free(&job.inner);
        if(index<0||(job.second>=0&&index2<0)||count!=N2_TOPK)n2_die("dispatch count");
        for(int k=0;k<count;k++){
            float *v=k==index?job.out:k==index2?job.out2:rest[k];
            for(size_t i=0;i<D;i++)acc[i]+=coeff[k]*v[i];
        }
    }
    memcpy(y, acc, N * D * sizeof *y);      /* y may be x */
    free(id); free(who); free(wt); free(w); planes_free(&pre); free(out); free(acc);
}
