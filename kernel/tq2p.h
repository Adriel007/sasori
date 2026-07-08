/* TQ2P — dual-trit-plane CPU dequant, byte-compatible with sasori/pack.py. Two trit planes
 * {-1,0,+1} plus two per-block scales; the matmul is add/subtract only (no per-weight multiply).
 * Reference CPU path, mirrors pack.py's block layout bit-for-bit.
 *
 * Block layout (row-major, blocks of `g` along the in-dim), per (row, block):
 *     uint8 qs1[g/4]    // plane 1, 4 trits/byte, trit = (2-bit value) - 1  in {-1,0,+1}
 *     uint8 qs2[g/4]    // plane 2
 *     fp16  d1, d2      // the two per-(row,block) scales
 *   bytes/block = g/2 + 4
 */
#ifndef SASORI_TQ2P_H
#define SASORI_TQ2P_H

#include <stdint.h>
#include <stddef.h>

/* IEEE binary16 -> float32 (portable, no _Float16 ABI dependency). */
static inline float tq2p_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  =  h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {                      /* +/- zero */
            bits = sign;
        } else {                             /* subnormal -> normalize */
            int e = -1;
            uint32_t m = man;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {                 /* inf / nan */
        bits = sign | 0x7F800000u | (man << 13);
    } else {                                  /* normal */
        bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline size_t tq2p_bytes_per_block(int g) { return (size_t)(g / 2) + 4; }

/* Dequantize a [out, in] TQ2P weight (row-major blocks of `g`) into W (out*in floats). */
static inline void tq2p_dequantize(const uint8_t *data, int out, int in, int g, float *W) {
    const int qb = g / 4;                       /* bytes per plane per block */
    const int nb = in / g;                      /* blocks per row */
    const size_t bpb = tq2p_bytes_per_block(g);
    for (int r = 0; r < out; r++) {
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = data + ((size_t)r * nb + b) * bpb;
            const uint8_t *qs1 = blk;
            const uint8_t *qs2 = blk + qb;
            uint16_t d1h, d2h;
            __builtin_memcpy(&d1h, blk + 2 * qb,     2);
            __builtin_memcpy(&d2h, blk + 2 * qb + 2, 2);
            const float d1 = tq2p_fp16_to_fp32(d1h);
            const float d2 = tq2p_fp16_to_fp32(d2h);
            float *row = W + (size_t)r * in + (size_t)b * g;
            for (int k = 0; k < g; k++) {
                const int t1 = ((qs1[k >> 2] >> ((k & 3) * 2)) & 3) - 1;   /* {-1,0,+1} */
                const int t2 = ((qs2[k >> 2] >> ((k & 3) * 2)) & 3) - 1;
                row[k] = d1 * (float)t1 + d2 * (float)t2;
            }
        }
    }
}

/* Multiplication-free dot of one TQ2P weight row with activation x: trits {-1,0,+1} add/subtract
 * x, and the only multiplies are the two scales per block (~2*(in/g) instead of `in`). Returns
 * sum_j W[row,j] * x[j]. Reference scalar form. */
static inline float tq2p_vec_dot_row(const uint8_t *row_data, int in, int g, const float *x) {
    const int qb = g / 4;
    const int nb = in / g;
    const size_t bpb = tq2p_bytes_per_block(g);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_data + (size_t)b * bpb;
        const uint8_t *qs1 = blk;
        const uint8_t *qs2 = blk + qb;
        uint16_t d1h, d2h;
        __builtin_memcpy(&d1h, blk + 2 * qb,     2);
        __builtin_memcpy(&d2h, blk + 2 * qb + 2, 2);
        const float *xb = x + (size_t)b * g;
        float s1 = 0.0f, s2 = 0.0f;                 /* signed sums of x — add/sub only */
        for (int k = 0; k < g; k++) {
            const int t1 = ((qs1[k >> 2] >> ((k & 3) * 2)) & 3) - 1;
            const int t2 = ((qs2[k >> 2] >> ((k & 3) * 2)) & 3) - 1;
            if (t1) s1 = (t1 > 0) ? s1 + xb[k] : s1 - xb[k];
            if (t2) s2 = (t2 > 0) ? s2 + xb[k] : s2 - xb[k];
        }
        acc += tq2p_fp16_to_fp32(d1h) * s1 + tq2p_fp16_to_fp32(d2h) * s2;  /* 2 muls / block */
    }
    return acc;
}

#endif /* SASORI_TQ2P_H */
