/* SPDX-License-Identifier: Apache-2.0 | Copyright 2026 TrapLab | TrapLab-N2-A733 */
/* Token embedding rows from the packed section "embed|vocab_v51" (layout measured against reference rows). */
#include "n2e.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { VB = 200000, NQ4 = 16384, NQ3 = 32768, NTAIL = 150848, RATE = 7, HAD = 256,
       GROUP = 128, NSC = N2_D / GROUP, TILES = 4, TILE_BYTES = 18 * RATE,
       ROT_LAYER = 2 * 81 * 4 + N2_INNER + N2_D, ROT_VOCAB = 81 * 4 + N2_D };

/* Sections, back to back. Scales and alphas are f16, raw rows bf16. */
#define O_Q4 ((size_t)VB / 4)
#define O_S4 (O_Q4 + (size_t)NQ4 * (N2_D / 2))
#define O_Q3 (O_S4 + (size_t)NQ4 * NSC * 2)
#define O_S3 (O_Q3 + (size_t)NQ3 * (N2_D * 3 / 8))
#define O_TAIL (O_S3 + (size_t)NQ3 * NSC * 2)
#define O_ALPHA (O_TAIL + (size_t)NTAIL * TILES * TILE_BYTES)
#define O_RAW (O_ALPHA + (size_t)NTAIL * 2)
#define BLOB (O_RAW + (size_t)(N2_VOCAB - VB) * N2_D * 2)

static const float NF3[8] = {
    -0x1.1372f4p+1f, -0x1.580a70p+0f, -0x1.831320p-1f, -0x1.f5f3f2p-3f,
     0x1.f5f3f2p-3f,  0x1.831320p-1f,  0x1.580a70p+0f,  0x1.1372f4p+1f };
static const float NF4[16] = {
    -0x1.5dc57ep+1f, -0x1.08d58ep+1f, -0x1.9e384ap+0f, -0x1.41985ep+0f,
    -0x1.e27a74p-1f, -0x1.5042bap-1f, -0x1.8d5c88p-2f, -0x1.06f3f6p-3f,
     0x1.06f3f6p-3f,  0x1.8d5c88p-2f,  0x1.5042bap-1f,  0x1.e27a74p-1f,
     0x1.41985ep+0f,  0x1.9e384ap+0f,  0x1.08d58ep+1f,  0x1.5dc57ep+1f };

static unsigned u16le(const uint8_t *p) { return p[0] | (unsigned)p[1] << 8; }

static int tier(const uint8_t *map, uint32_t id) { return (map[id >> 2] >> (2 * (id & 3))) & 3; }

/* Normal-float levels, LSB-first indices, one scale per 128 columns */
static void nf_row(const uint8_t *q, const uint8_t *scale, int bits, float *w)
{
    const float *level = bits == 4 ? NF4 : NF3;
    for (int c = 0; c < N2_D; ++c) {
        int bit = c * bits, sh = bit & 7;
        unsigned v = q[bit >> 3];
        if (sh + bits > 8) v |= (unsigned)q[(bit >> 3) + 1] << 8;
        w[c] = level[(v >> sh) & ((1u << bits) - 1)] * n2_half((uint16_t)u16le(scale + 2 * (c / GROUP)));
    }
}

/* Tail-biting trellis: the state is the last 16 bits read, starting from the tile's own final 16 bits. */
static void trellis_row(const uint8_t *p, float alpha, const float (*cb)[4], float *w)
{
    uint8_t b[2 + TILE_BYTES + 1];
    for (int t = 0; t < TILES; ++t, p += TILE_BYTES) {
        memcpy(b, p + TILE_BYTES - 2, 2);
        memcpy(b + 2, p, TILE_BYTES);
        b[2 + TILE_BYTES] = 0;
        for (int i = 0, bit = RATE; i < N2_D / TILES / 4; ++i, bit += RATE) {
            const uint8_t *c = b + (bit >> 3);
            uint32_t v = (uint32_t)c[0] << 16 | (uint32_t)c[1] << 8 | c[2];
            const float *q = cb[(v >> (8 - (bit & 7))) & 0xffff];
            for (int k = 0; k < 4; ++k) *w++ = q[k] * alpha;
        }
    }
}

/* out = signs * ((Q9^T kron H256 / 16) w); w is overwritten */
static void unrotate(const float *q9, const int8_t *signs, float *w, float *out)
{
    for (int b = 0; b < 9; ++b)
        for (int step = 1; step < HAD; step *= 2)
            for (int i = 0; i < HAD; i += 2 * step)
                for (int j = i; j < i + step; ++j) {
                    float *v = w + b * HAD, x = v[j], y = v[j + step];
                    v[j] = x + y;
                    v[j + step] = x - y;
                }
    for (int a = 0; a < 9; ++a)
        for (int i = 0; i < HAD; ++i) {
            float sum = 0;
            for (int b = 0; b < 9; ++b) sum += q9[b * 9 + a] * w[b * HAD + i];
            out[a * HAD + i] = sum * 0.0625f * (float)signs[a * HAD + i];
        }
}

void n2_embed(const N2 *m, const uint32_t *ids, int n, float *out)
{
    const N2Tensor *t = n2_get(m, "embed|vocab_v51");
    if (t->bytes != BLOB) n2_die("embed|vocab_v51: %zu bytes, expected %zu", t->bytes, (size_t)BLOB);
    const uint8_t *p = t->data;
    const float (*cb)[4] = n2_codebook(m, 1);
    uint8_t *rot = n2_asset(m, "rotations.bin", (size_t)N2_LAYERS * ROT_LAYER + 2 * ROT_VOCAB);
    const uint8_t *r = rot + (size_t)N2_LAYERS * ROT_LAYER;     /* "embed" follows the layers */
    float q9[81];
    int8_t signs[N2_D];
    memcpy(q9, r, sizeof q9);
    memcpy(signs, r + sizeof q9, sizeof signs);
    free(rot);

    for (int i = 0; i < n; ++i) {
        uint32_t id = ids[i];
        float w[N2_D], *y = out + (size_t)i * N2_D;
        if (id >= N2_VOCAB) n2_die("token id %u out of range", (unsigned)id);
        if (id >= VB) {                                         /* raw rows, not rotated */
            const uint8_t *s = p + O_RAW + (size_t)(id - VB) * N2_D * 2;
            for (int c = 0; c < N2_D; ++c) y[c] = n2_bf16((uint16_t)u16le(s + 2 * c));
            continue;
        }
        int code = tier(p, id);
        size_t k = 0;                                           /* rank of the id within its tier */
        for (uint32_t j = 0; j < id; ++j) k += tier(p, j) == code;
        if (code == 0) nf_row(p + O_Q4 + k * (N2_D / 2), p + O_S4 + k * NSC * 2, 4, w);
        else if (code == 1) nf_row(p + O_Q3 + k * (N2_D * 3 / 8), p + O_S3 + k * NSC * 2, 3, w);
        else if (code == 2)
            trellis_row(p + O_TAIL + k * TILES * TILE_BYTES, n2_half((uint16_t)u16le(p + O_ALPHA + 2 * k)), cb, w);
        else n2_die("token id %u has invalid tier code 3", (unsigned)id);
        unrotate(q9, signs, w, y);
    }
}
