/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Checkpoint runtime: read-only memory map, tensor directory, dense f32 conversion, codebooks, small helpers.
 * Nothing is copied at open except the directory and the two 1 MB codebooks. Assumes a little-endian host. */
#include "n2e.h"
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct N2 {
    uint8_t *map;
    size_t size;
    int count;
    N2Tensor *t;                 /* sorted by name */
    float (*cb[2])[4];
    char assets[1024];
};

void n2_die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fputs("n2: ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(1);
}

void *n2_alloc(size_t bytes) {
    void *p = calloc(1, bytes ? bytes : 1);
    if (!p) n2_die("out of memory allocating %zu bytes", bytes);
    return p;
}

double n2_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static inline float from_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float half_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) return from_bits(sign | 0x3f800000u) * ((float)m * 0x1p-24f);
    if (e == 31) return from_bits(sign | 0x7f800000u | m << 13);
    return from_bits(sign | (e + 112) << 23 | m << 13);
}

float n2_half(uint16_t h) { return half_to_f32(h); }
float n2_bf16(uint16_t b) { return from_bits((uint32_t)b << 16); }

static int by_name(const void *a, const void *b) {
    return strcmp(((const N2Tensor *)a)->name, ((const N2Tensor *)b)->name);
}

const N2Tensor *n2_find(const N2 *m, const char *name) {
    int lo = 0, hi = m->count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2, c = strcmp(name, m->t[mid].name);
        if (!c) return &m->t[mid];
        if (c < 0) hi = mid - 1; else lo = mid + 1;
    }
    return NULL;
}

static const N2Tensor *get_v(const N2 *m, const char *fmt, va_list ap) {
    char name[256];
    int n = vsnprintf(name, sizeof name, fmt, ap);
    if (n < 0 || n >= (int)sizeof name) n2_die("tensor name too long: %s", fmt);
    const N2Tensor *t = n2_find(m, name);
    if (!t) n2_die("tensor not in checkpoint: %s", name);
    return t;
}

const N2Tensor *n2_get(const N2 *m, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const N2Tensor *t = get_v(m, fmt, ap);
    va_end(ap);
    return t;
}

static size_t elements(const N2Tensor *t) {
    return (size_t)t->shape[0] * (size_t)t->shape[1] * (size_t)t->shape[2];
}

void n2_to_f32(const N2Tensor *t, float *out) {
    const uint8_t *p = t->data;
    size_t n = elements(t);
    uint16_t h;
    if (!strcmp(t->kind, "q8_g64")) {
        size_t rows = (size_t)t->shape[0], cols = (size_t)t->shape[1], g = cols / 64;
        const uint8_t *sc = p + rows * cols;
        for (size_t r = 0; r < rows; r++)
            for (size_t b = 0; b < g; b++) {
                memcpy(&h, sc + 2 * (r * g + b), 2);
                float s = half_to_f32(h);
                const uint8_t *q = p + r * cols + b * 64;
                float *o = out + r * cols + b * 64;
                for (int i = 0; i < 64; i++) o[i] = (float)((int)q[i] - 127) * s;
            }
    } else if (!strcmp(t->dtype, "f4")) {
        memcpy(out, p, n * 4);
    } else if (!strcmp(t->dtype, "f2")) {
        for (size_t i = 0; i < n; i++) { memcpy(&h, p + 2 * i, 2); out[i] = half_to_f32(h); }
    } else if (!strcmp(t->dtype, "bf16")) {
        for (size_t i = 0; i < n; i++) { memcpy(&h, p + 2 * i, 2); out[i] = n2_bf16(h); }
    } else {
        n2_die("%s: cannot convert kind %s dtype %s to f32", t->name, t->kind, t->dtype);
    }
}

float *n2_load_f32(const N2 *m, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const N2Tensor *t = get_v(m, fmt, ap);
    va_end(ap);
    float *p = n2_alloc(elements(t) * sizeof *p);
    n2_to_f32(t, p);
    return p;
}

void *n2_asset(const N2 *m, const char *file, size_t bytes) {
    char path[1400];
    if (snprintf(path, sizeof path, "%s/%s", m->assets, file) >= (int)sizeof path) n2_die("asset path too long: %s", file);
    FILE *f = fopen(path, "rb");
    if (!f) n2_die("cannot open asset %s", path);
    void *p = n2_alloc(bytes);
    if (fread(p, 1, bytes, f) != bytes || fgetc(f) != EOF) n2_die("asset %s is not %zu bytes", path, bytes);
    fclose(f);
    return p;
}

const float (*n2_codebook(const N2 *m, int vocab))[4] {
    return (const float (*)[4])m->cb[vocab ? 1 : 0];
}

static float (*make_codebook(const N2Tensor *t, const uint16_t *mix))[4] {
    if (strcmp(t->dtype, "i1") || t->bytes != 4096) n2_die("%s: expected i1 [1024][4]", t->name);
    const int8_t *lut = (const int8_t *)t->data;
    float (*cb)[4] = n2_alloc(65536 * sizeof *cb);
    for (int s = 0; s < 65536; s++) {
        unsigned v = mix[s];
        for (unsigned k = 0; k < 4; k++) {
            float a = (float)lut[4 * (v & 1023) + ((k + (v >> 14)) & 3)] / 36.0f;
            cb[s][k] = (v >> (10 + k)) & 1 ? -a : a;
        }
    }
    return cb;
}

static size_t expected_bytes(const N2Tensor *t) {
    size_t n = elements(t);
    if (!strcmp(t->kind, "q8_g64")) return n + n / 64 * 2;
    if (!strcmp(t->dtype, "u1") || !strcmp(t->dtype, "i1")) return n;
    if (!strcmp(t->dtype, "f4")) return n * 4;
    if (!strcmp(t->dtype, "f2") || !strcmp(t->dtype, "bf16")) return n * 2;
    n2_die("%s: unknown dtype %s", t->name, t->dtype);
    return 0;
}

N2 *n2_open(const char *checkpoint, const char *asset_dir) {
    N2 *m = n2_alloc(sizeof *m);
    if (snprintf(m->assets, sizeof m->assets, "%s", asset_dir) >= (int)sizeof m->assets) n2_die("asset path too long");

    char path[1400];
    snprintf(path, sizeof path, "%s/manifest.txt", asset_dir);
    FILE *f = fopen(path, "r");
    if (!f) n2_die("cannot open %s", path);
    unsigned long long total;
    if (fscanf(f, "%d %llu", &m->count, &total) != 2 || m->count <= 0) n2_die("bad header in %s", path);

    int fd = open(checkpoint, O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st)) n2_die("cannot open checkpoint %s", checkpoint);
    if ((unsigned long long)st.st_size != total)
        n2_die("checkpoint is %lld bytes, manifest expects %llu", (long long)st.st_size, total);
    m->size = (size_t)st.st_size;
    m->map = mmap(NULL, m->size, PROT_READ, MAP_SHARED, fd, 0);
    if (m->map == MAP_FAILED) n2_die("cannot memory-map %s", checkpoint);
    close(fd);
    if (memcmp(m->map, "FERMV510", 8)) n2_die("%s: missing FERMV510 magic", checkpoint);

    m->t = n2_alloc((size_t)m->count * sizeof *m->t);
    for (int i = 0; i < m->count; i++) {
        N2Tensor *t = &m->t[i];
        long long s0, s1, s2;
        unsigned long long off, bytes;
        if (fscanf(f, "%95s %11s %7s %d %lld %lld %lld %llu %llu", t->name, t->kind, t->dtype, &t->ndim,
                   &s0, &s1, &s2, &off, &bytes) != 9) n2_die("bad entry %d in %s", i, path);
        if (off > m->size || bytes > m->size - off) n2_die("%s: outside the checkpoint", t->name);
        t->shape[0] = s0; t->shape[1] = s1; t->shape[2] = s2;
        t->bytes = (size_t)bytes;
        t->data = m->map + off;
        if (s0 < 1 || s1 < 1 || s2 < 1 || expected_bytes(t) != t->bytes) n2_die("%s: shape does not match its byte count", t->name);
        if (!strcmp(t->kind, "q8_g64") && s1 % 64) n2_die("%s: q8_g64 width is not a multiple of 64", t->name);
    }
    fclose(f);
    qsort(m->t, (size_t)m->count, sizeof *m->t, by_name);

    uint16_t *mix = n2_asset(m, "mix16.bin", 65536 * sizeof *mix);
    m->cb[0] = make_codebook(n2_get(m, "lut|exp_lut_i8"), mix);
    m->cb[1] = make_codebook(n2_get(m, "lut|vocab_lut_i8"), mix);
    free(mix);
    return m;
}

void n2_close(N2 *m) {
    if (!m) return;
    munmap(m->map, m->size);
    free(m->cb[0]);
    free(m->cb[1]);
    free(m->t);
    free(m);
}
