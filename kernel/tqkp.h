/* TQ{K}P — K-trit-plane CPU dequant, byte-compatible with sasori/pack.py and the llama.cpp TQ{K}P
 * kernel. K trit planes {-1,0,+1} plus K per-block scales; the matmul is add/subtract only.
 * Reference CPU path; mirrors the strided (tq2_0-style) plane layout the ggml kernel reads.
 *
 * Block layout (row-major, blocks of `g` along the in-dim; g a multiple of 128), per (row, block):
 *     uint8 qs1[g/4] ... uint8 qsK[g/4]   // K planes, 2 bits/trit, strided
 *     fp16  d1 ... dK                      // K per-(row,block) scales
 *   bytes/block = K*g/4 + 2K
 * Strided layout: logical position p -> byte (p/128)*32 + (p%32), bit-pair (p/32)%4.
 */
#ifndef SASORI_TQKP_H
#define SASORI_TQKP_H

#include <stdint.h>
#include <stddef.h>

static inline float tqkp_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  =  h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            int e = -1;
            uint32_t m = man;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0);
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (m << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline size_t tqkp_bytes_per_block(int g, int K) { return (size_t)K * (g / 4) + (size_t)2 * K; }

/* trit at logical position p of plane `qs` (strided layout). */
static inline int tqkp_trit(const uint8_t *qs, int p) {
    const int byte = (p / 128) * 32 + (p % 32);
    const int bp   = (p / 32) % 4;
    return ((qs[byte] >> (bp * 2)) & 3) - 1;
}

/* Dequantize a [out, in] TQ{K}P weight (row-major blocks of `g`) into W (out*in floats). */
static inline void tqkp_dequantize(const uint8_t *data, int out, int in, int g, int K, float *W) {
    const int qb = g / 4;
    const int nb = in / g;
    const size_t bpb = tqkp_bytes_per_block(g, K);
    for (int r = 0; r < out; r++) {
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = data + ((size_t)r * nb + b) * bpb;
            float *row = W + (size_t)r * in + (size_t)b * g;
            for (int p = 0; p < g; p++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    uint16_t dh;
                    __builtin_memcpy(&dh, blk + (size_t)K * qb + (size_t)k * 2, 2);
                    acc += tqkp_fp16_to_fp32(dh) * (float) tqkp_trit(blk + (size_t)k * qb, p);
                }
                row[p] = acc;
            }
        }
    }
}

/* Multiplication-free dot of one TQ{K}P weight row with activation x: trits add/subtract x, the
 * only multiplies are the K scales per block. Returns sum_j W[row,j] * x[j]. Reference scalar form. */
static inline float tqkp_vec_dot_row(const uint8_t *row_data, int in, int g, int K, const float *x) {
    const int qb = g / 4;
    const int nb = in / g;
    const size_t bpb = tqkp_bytes_per_block(g, K);
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row_data + (size_t)b * bpb;
        const float *xb = x + (size_t)b * g;
        for (int k = 0; k < K; k++) {
            uint16_t dh;
            __builtin_memcpy(&dh, blk + (size_t)K * qb + (size_t)k * 2, 2);
            const uint8_t *qs = blk + (size_t)k * qb;
            float s = 0.0f;
            for (int p = 0; p < g; p++) {
                const int t = tqkp_trit(qs, p);
                if (t) s = (t > 0) ? s + xb[p] : s - xb[p];
            }
            acc += tqkp_fp16_to_fp32(dh) * s;
        }
    }
    return acc;
}

#endif /* SASORI_TQKP_H */
