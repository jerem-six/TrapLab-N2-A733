/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Integer kernels on the PACKED weights. Activations are 16-bit fixed point split in two signed byte planes
 * (x = s (256 hi + lo)), so SDOT does 16 weights per instruction at 16-bit activation precision. */
#ifndef KERN_H
#define KERN_H
#include "n2e.h"
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int8_t *hi, *lo; float *s; int cols; } Planes;      /* [n][cols], one scale per vector */
static inline Planes planes_room(int n, int cols) {
    Planes p = { n2_alloc((size_t)n * cols + 16), n2_alloc((size_t)n * cols + 16), n2_alloc((size_t)n * 4), cols };
    return p;
}
static inline void planes_set(Planes p, const float *a, int v) {
    const int cols = p.cols;
    {
        int8_t *hi = p.hi + (size_t)v * cols, *lo = p.lo + (size_t)v * cols;
        float top = 0;
        for (int i = 0; i < cols; i++) { float f = fabsf(a[i]); if (f > top) top = f; }
        const float inv = top > 0 ? 32500.0f / top : 0;
        p.s[v] = top / 32500.0f;
        for (int i = 0; i < cols; i++) {
            int q = (int)lrintf(a[i] * inv), l = (int8_t)(q & 255);
            lo[i] = (int8_t)l; hi[i] = (int8_t)((q - l) >> 8);
        }
    }
}
static inline Planes planes_new(const float *x, int n, int cols) {
    Planes p = planes_room(n, cols);
    for (int v = 0; v < n; v++) planes_set(p, x + (size_t)v * cols, v);
    return p;
}
static inline void planes_free(Planes *p) { free(p->hi); free(p->lo); free(p->s); }

/* sum w x for one-plane weights, exact in integers; n multiple of 32 */
static inline float dot1(const int8_t *w, const int8_t *hi, const int8_t *lo, int n) {
    int32x4_t h0 = vdupq_n_s32(0), h1 = h0, l0 = h0, l1 = h0;
    for (int i = 0; i < n; i += 32) {
        int8x16_t a = vld1q_s8(w + i), b = vld1q_s8(w + i + 16);
        h0 = vdotq_s32(h0, a, vld1q_s8(hi + i)); h1 = vdotq_s32(h1, b, vld1q_s8(hi + i + 16));
        l0 = vdotq_s32(l0, a, vld1q_s8(lo + i)); l1 = vdotq_s32(l1, b, vld1q_s8(lo + i + 16));
    }
    return (float)((int64_t)vaddvq_s32(vaddq_s32(h0, h1)) * 256 + vaddvq_s32(vaddq_s32(l0, l1)));
}
/* dot1 for four vectors at once: the same integers with the weights loaded once */
static inline void dot1x4(const int8_t *w, const int8_t *const hi[4], const int8_t *const lo[4], int n, float out[4]) {
    int32x4_t h[4], l[4];
    for (int v = 0; v < 4; v++) h[v] = l[v] = vdupq_n_s32(0);
    for (int i = 0; i < n; i += 32) {
        const int8x16_t a = vld1q_s8(w + i), b = vld1q_s8(w + i + 16);
#pragma GCC unroll 4
        for (int v = 0; v < 4; v++) {
            h[v] = vdotq_s32(vdotq_s32(h[v], a, vld1q_s8(hi[v] + i)), b, vld1q_s8(hi[v] + i + 16));
            l[v] = vdotq_s32(vdotq_s32(l[v], a, vld1q_s8(lo[v] + i)), b, vld1q_s8(lo[v] + i + 16));
        }
    }
    for (int v = 0; v < 4; v++) out[v] = (float)((int64_t)vaddvq_s32(h[v]) * 256 + vaddvq_s32(l[v]));
}
/* two-plane weights; the lo x lo term (below 2^-16 of full scale) is dropped */
static inline float dot2(const int8_t *wh, const int8_t *wl, const int8_t *hi, const int8_t *lo, int n) {
    int32x4_t h = vdupq_n_s32(0), l0 = h, l1 = h;
    for (int i = 0; i < n; i += 16) {
        int8x16_t a = vld1q_s8(wh + i), x = vld1q_s8(hi + i);
        h = vdotq_s32(h, a, x);
        l0 = vdotq_s32(l0, a, vld1q_s8(lo + i)); l1 = vdotq_s32(l1, vld1q_s8(wl + i), x);
    }
    return (float)((int64_t)vaddvq_s32(h) * 65536 + (int64_t)vaddvq_s32(vaddq_s32(l0, l1)) * 256);
}

/* The 65536-entry codebook permutation (mix16.bin) is exactly this 16-bit hash, so states are mixed in SIMD, not looked up:
 *   x ^= x>>8; x *= 0x88B5; x ^= x>>7; x *= 0xDB2D; x ^= x>>9
 * Mixed bits: 0-9 LUT row, 10-13 signs, 14-15 rotation. The table below is row + rotation: 4096 x 4 bytes = 16 KB (L1). */
static inline uint16x8_t mix8(uint16x8_t x) {
    x = veorq_u16(x, vshrq_n_u16(x, 8)); x = vmulq_n_u16(x, 0x88B5);
    x = veorq_u16(x, vshrq_n_u16(x, 7)); x = vmulq_n_u16(x, 0xDB2D);
    return veorq_u16(x, vshrq_n_u16(x, 9));
}
static inline uint32_t *cb_bytes(const N2 *m, int vocab) {
    const int8_t *lut = (const int8_t *)n2_get(m, vocab ? "lut|vocab_lut_i8" : "lut|exp_lut_i8")->data;
    const float (*ref)[4] = n2_codebook(m, vocab);
    uint32_t *out = n2_alloc(4096 * 4);
    for (int i = 0; i < 4096; i++)
        for (int k = 0; k < 4; k++) ((int8_t *)&out[i])[k] = lut[4 * (i & 1023) + ((k + (i >> 10)) & 3)];
    for (int s = 0; s < 65536; s++) {           /* prove the hash against the loaded codebook */
        const unsigned v = vgetq_lane_u16(mix8(vdupq_n_u16((uint16_t)s)), 0);
        const int8_t *e = (const int8_t *)&out[(v & 1023) | (v >> 14) << 10];
        for (int k = 0; k < 4; k++)
            if (e[k] == -128 || (v >> (10 + k) & 1 ? -e[k] : e[k]) != (int)lrintf(ref[s][k] * 36.0f)) n2_die("codebook hash mismatch");
    }
    return out;
}
/* One tile: 144 states of 16 bits, r new bits each, tail-biting. 8 states use exactly r bytes. */
static inline __attribute__((always_inline)) void tile_r(const uint8_t *p, int r, const uint32_t *cb, uint32_t *w) {
    uint8_t b[2 + 144 + 16], t0[16], t1[16];
    uint16_t mixed[144], idx[144];
    int16_t s0[8], s1[8];
    const int bytes = r * 18;
    memcpy(b, p + bytes - 2, 2);
    memcpy(b + 2, p, (size_t)bytes);
    memset(b + 2 + bytes, 0, 16);
    for (int i = 0; i < 8; i++) {
        const int o = (i + 1) * r, k = o >> 3;
        t0[2 * i] = (uint8_t)(k + 1); t0[2 * i + 1] = (uint8_t)k; t1[2 * i] = (uint8_t)(k + 2); t1[2 * i + 1] = 255;
        s0[i] = (int16_t)(o & 7); s1[i] = (int16_t)((o & 7) - 8);
    }
    const uint8x16_t T0 = vld1q_u8(t0), T1 = vld1q_u8(t1);
    const int16x8_t S0 = vld1q_s16(s0), S1 = vld1q_s16(s1);
    const uint8_t *c = b;
    for (int i = 0; i < 144; i += 8, c += r) {
        const uint8x16_t u = vld1q_u8(c);
        uint16x8_t x = vorrq_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(u, T0)), S0),
                                 vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(u, T1)), S1));
        x = mix8(x);
        vst1q_u16(mixed + i, x);
        vst1q_u16(idx + i, vsliq_n_u16(x, vshrq_n_u16(x, 14), 10));
    }
    for (int i = 0; i < 144; i += 4) {
        uint64_t q;
        memcpy(&q, idx + i, 8);
        const uint32_t a0 = cb[q & 0xffff], a1 = cb[q >> 16 & 0xffff], a2 = cb[q >> 32 & 0xffff], a3 = cb[q >> 48];
        w[i] = a0; w[i + 1] = a1; w[i + 2] = a2; w[i + 3] = a3;
    }
    static const uint8_t dl[16] = {1,1,1,1,3,3,3,3,5,5,5,5,7,7,7,7}, dh[16] = {9,9,9,9,11,11,11,11,13,13,13,13,15,15,15,15};
    const uint8x16_t DL = vld1q_u8(dl), DH = vld1q_u8(dh), bit = vreinterpretq_u8_u32(vdupq_n_u32(0x20100804));
    for (int i = 0; i < 144; i += 8) {
        const uint8x16_t v = vreinterpretq_u8_u16(vld1q_u16(mixed + i));
        const int8x16_t m0 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(v, DL), bit)), m1 = vreinterpretq_s8_u8(vtstq_u8(vqtbl1q_u8(v, DH), bit));
        int8_t *o = (int8_t *)(w + i);
        vst1q_s8(o, vsubq_s8(veorq_s8(vld1q_s8(o), m0), m0)); vst1q_s8(o + 16, vsubq_s8(veorq_s8(vld1q_s8(o + 16), m1), m1));
    }
}
static inline void tile_decode(const uint8_t *p, int r, const uint32_t *cb, uint32_t *w) {
    switch (r) {
    case 4: tile_r(p, 4, cb, w); break; case 5: tile_r(p, 5, cb, w); break; case 6: tile_r(p, 6, cb, w); break;
    case 7: tile_r(p, 7, cb, w); break; default: tile_r(p, 8, cb, w);
    }
}

/* Normal-float codes of 3, 4 or 5 bits, LSB first -> two byte planes; value = scale (256 hi + lo) */
typedef struct { int bits; float scale; int8x16x2_t hi, lo; uint8x16_t t0, t1; int16x8_t sh; } NF;
static inline NF nf_new(const float *level, int bits) {
    NF f; int8_t h[32] = {0}, l[32] = {0}; uint8_t a[16], b[16]; int16_t s[8];
    const int n = 1 << bits;
    f.bits = bits; f.scale = level[n - 1] / 32500.0f;
    for (int i = 0; i < n; i++) { int q = (int)lrintf(level[i] / f.scale), lo = (int8_t)(q & 255); l[i] = (int8_t)lo; h[i] = (int8_t)((q - lo) >> 8); }
    for (int j = 0; j < 8; j++) {
        int k = j * bits >> 3;
        a[2 * j] = (uint8_t)k; a[2 * j + 1] = (uint8_t)(k + 1); b[2 * j] = (uint8_t)(k + bits); b[2 * j + 1] = (uint8_t)(k + bits + 1);
        s[j] = (int16_t)-(j * bits & 7);
    }
    f.hi.val[0] = vld1q_s8(h); f.hi.val[1] = vld1q_s8(h + 16); f.lo.val[0] = vld1q_s8(l); f.lo.val[1] = vld1q_s8(l + 16);
    f.t0 = vld1q_u8(a); f.t1 = vld1q_u8(b); f.sh = vld1q_s16(s);
    return f;
}
static inline void nf_decode(const NF *f, const uint8_t *p, int cols, int8_t *wh, int8_t *wl) {
    uint8_t buf[N2_QD + 32];
    memcpy(buf, p, (size_t)cols * f->bits / 8);
    const uint8x16_t mask = vdupq_n_u8((uint8_t)((1 << f->bits) - 1));
    const uint8_t *q = buf;
    for (int c = 0; c < cols; c += 16, q += 2 * f->bits) {
        uint8x16_t v = vld1q_u8(q);
        uint16x8_t a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f->t0)), f->sh);
        uint16x8_t b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, f->t1)), f->sh);
        uint8x16_t code = vandq_u8(vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b)), mask);
        vst1q_s8(wh + c, vqtbl2q_s8(f->hi, code)); vst1q_s8(wl + c, vqtbl2q_s8(f->lo, code));
    }
}
#endif
