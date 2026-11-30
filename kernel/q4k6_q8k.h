/* q4k6_q8k.h — the q4k6 (K-trit-plane + 6-bit sub-scale + fp16 super) vec_dot against q8_K
 * activations: the DEPLOY-path decode (int8 activations, the fast MADDUBS/VNNI kernel), which the
 * float-activation microbench (microbench_gfine.c) and the fake-quant reference (rd6_q4k6_ref.py)
 * do NOT cover. Single source of truth for R7-4 / R7-4b so the math is written once and validated
 * once (bench_q4k6_q8k.c), then dropped into the llama.cpp fork as a thin wiring step.
 *
 * WHY q8_K and not float: the shipped llama.cpp CPU kernel dots trits against q8_K (int8) activations
 * with `_mm256_maddubs_epi16` + a ysum subtraction (see tqkp_gv_vec_dot_avx2 in tq-llamacpp-b9509.patch).
 * VNNI (`vpdpbusd`) is an int8 instruction, so R7-4b only exists on this path. The trit-dot here is
 * ported VERBATIM from that validated deployed kernel; ONLY the per-sub-group SCALE decode changes
 * (q4k6: `flip_sign(super_f16, sub.sign) * u6`  instead of  a full f16).  => low-risk delta.
 *
 * RELATION TO THE DEPLOYED TQ2P_G32 (id 49): identical trit layout (tqkp.h 256-super stride) and
 * identical q8_K trit-dot; the ONLY difference is scale STORAGE:
 *     TQ2P_G32 : K*(256/g) full f16 scales      -> K2-g32 = 160 B/256 = 5.0000 bpw
 *     q4k6     : K*(256/g) 6-bit(+sign) sub +   -> K2-g32 = 142..148 B/256 = 4.4375..4.625 bpw
 *                K (or 1 shared) fp16 super/256
 * So q4k6 is a NEW ggml type (own id), NOT a drop-in over TQ2P_G32.  This header is the vec_dot;
 * the block struct / GGML_QUANT_SIZES / type_traits / loader wiring in the fork are a separate,
 * mechanical step (spec in bench_q4k6_q8k.c header).
 *
 * CORRECTNESS: the trit-dot is INTEGER-exact (int8*int8 -> int32, no rounding); the only float op is
 * the per-sub-group scale multiply-accumulate. bench_q4k6_q8k.c gates scalar==AVX2(==VNNI) and both
 * vs a float64 dequant-then-dot oracle (rel-to-L1). Anything marked UNVERIFIED (the VNNI intrinsics)
 * is guarded by that gate: NO speed number is trusted unless the gate PASSES on the pod.
 */
#ifndef SASORI_Q4K6_Q8K_H
#define SASORI_Q4K6_Q8K_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "tqkp.h"   /* tqkp_fp16_to_fp32 (IEEE-exact), tqkp_trit (256-super strided plane reader) */

#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#  define Q4K6_HAVE_AVX2 1
#else
#  define Q4K6_HAVE_AVX2 0
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
#  define Q4K6_HAVE_VNNI 1
#else
#  define Q4K6_HAVE_VNNI 0
#endif

#define Q4K6_QK_SUPER 256   /* super-block, matches QK_K / QK_TQKP_SUPER */
#define Q4K6_G        32     /* scale group; nsub = 256/32 = 8 */

/* q8_K activation block, byte-identical to ggml-common.h block_q8_K (QK_K=256). Defined locally so
 * the microbench builds with no ggml headers; the deploy kernel uses the real ggml block_q8_K. */
typedef struct {
    float   d;            /* activation super-scale */
    int8_t  qs[256];      /* quantized activations, one super-block */
    int16_t bsums[16];    /* sums of qs over each group of 16 (used to convert u=t+1 back to t) */
} q4k6_block_q8_K;

/* Packing layouts under decision (R7-4 packing question). Trit region is IDENTICAL in all three
 * (K*64 bytes/256, tqkp.h stride); only the SCALE region differs. */
typedef enum {
    Q4K6_BYTE_PP   = 0,  /* byte-aligned sub (sign+u6, 1 B) + per-plane super  -> 148 B/256 = 4.625  bpw */
    Q4K6_DENSE6_PP = 1,  /* dense 6-bit u6 (no sign)       + per-plane super  -> 144 B/256 = 4.5    bpw */
    Q4K6_DENSE6_SH = 2   /* dense 6-bit u6 (no sign)       + one shared super  -> 142 B/256 = 4.4375 bpw */
} q4k6_layout;

/* nsub scale sub-groups per 256-super-block per plane (=8 at g=32). */
static inline int q4k6_nsub(void) { return Q4K6_QK_SUPER / Q4K6_G; }

/* bytes per (256-super-block, one row) for K planes under `lay`. */
static inline size_t q4k6_super_bytes(int K, q4k6_layout lay) {
    const int nsub = q4k6_nsub();
    const size_t trit = (size_t)K * (Q4K6_QK_SUPER / 4);             /* K*64 */
    size_t sub, sup;
    switch (lay) {
        case Q4K6_BYTE_PP:   sub = (size_t)K * nsub;               sup = (size_t)K * 2; break; /* 1 B/sub */
        case Q4K6_DENSE6_PP: sub = (size_t)K * ((nsub * 6 + 7)/8); sup = (size_t)K * 2; break; /* 6 B/plane */
        case Q4K6_DENSE6_SH: sub = (size_t)K * ((nsub * 6 + 7)/8); sup = 2;             break; /* 1 shared */
        default:             sub = 0; sup = 0; break;
    }
    return trit + sub + sup;
}
static inline double q4k6_bpw(int K, q4k6_layout lay) {
    return (double)q4k6_super_bytes(K, lay) * 8.0 / Q4K6_QK_SUPER;
}

/* ---- scale decode (bit-exact with microbench q4k6_scale / rd6_q4k6_ref) -----------------------
 * s = flip_fp32_signbit(super_f32, sub_sign) * u6.  Non-negative scales in production => sub_sign=0
 * and the sign bit is free (that is the DENSE6 6-bit-only saving). The bit-flip (not numeric negate)
 * reproduces the -0.0 edge exactly like the C/py reference. */
static inline float q4k6_apply_scale(uint8_t sign, uint8_t u6, float superf) {
    uint32_t bits; memcpy(&bits, &superf, 4);
    bits ^= ((uint32_t)(sign & 1)) << 31;
    float s; memcpy(&s, &bits, 4);
    return s * (float)(u6 & 0x3F);
}

/* Decode the nsub float scales for plane k of one super-block into out[nsub]. `scale_region` points
 * at the scale bytes of THIS super-block-row (right after the K*64 trit bytes). */
static inline void q4k6_decode_plane_scales(const uint8_t *scale_region, int K, int k,
                                            q4k6_layout lay, float *out /*[nsub]*/) {
    const int nsub = q4k6_nsub();
    if (lay == Q4K6_BYTE_PP) {
        const uint8_t *sub = scale_region + (size_t)k * nsub;                 /* 1 B/sub */
        const uint8_t *sup = scale_region + (size_t)K * nsub;                 /* K*2 super */
        const float superf = tqkp_fp16_to_fp32(*(const uint16_t *)(sup + (size_t)k * 2));
        for (int j = 0; j < nsub; ++j)
            out[j] = q4k6_apply_scale((sub[j] >> 7) & 1, sub[j] & 0x3F, superf);
        return;
    }
    /* DENSE6: 6-bit u6 (sign always 0), packed nsub*6 bits/plane. */
    const int sub_bytes = (nsub * 6 + 7) / 8;
    const uint8_t *sub = scale_region + (size_t)k * sub_bytes;
    const uint8_t *sup = scale_region + (size_t)K * sub_bytes;
    const float superf = (lay == Q4K6_DENSE6_SH)
        ? tqkp_fp16_to_fp32(*(const uint16_t *)sup)                           /* shared */
        : tqkp_fp16_to_fp32(*(const uint16_t *)(sup + (size_t)k * 2));        /* per-plane */
    for (int j = 0; j < nsub; ++j) {
        const int bit = j * 6, by = bit >> 3, sh = bit & 7;
        uint16_t w; memcpy(&w, sub + by, 2);                                  /* sub_bytes>=2 always (nsub>=2) */
        const uint8_t u6 = (uint8_t)((w >> sh) & 0x3F);
        out[j] = q4k6_apply_scale(0, u6, superf);
    }
}

/* pack helper (used by the microbench to build valid tensors; mirrors decode) --------------------*/
static inline void q4k6_pack_plane_scales(uint8_t *scale_region, int K, int k, q4k6_layout lay,
                                          const uint8_t *sign /*[nsub]*/, const uint8_t *u6 /*[nsub]*/,
                                          uint16_t super_f16) {
    const int nsub = q4k6_nsub();
    if (lay == Q4K6_BYTE_PP) {
        uint8_t *sub = scale_region + (size_t)k * nsub;
        uint8_t *sup = scale_region + (size_t)K * nsub;
        for (int j = 0; j < nsub; ++j) sub[j] = (uint8_t)(((sign[j] & 1) << 7) | (u6[j] & 0x3F));
        memcpy(sup + (size_t)k * 2, &super_f16, 2);
        return;
    }
    const int sub_bytes = (nsub * 6 + 7) / 8;
    uint8_t *sub = scale_region + (size_t)k * sub_bytes;
    uint8_t *sup = scale_region + (size_t)K * sub_bytes;
    for (int j = 0; j < nsub; ++j) {                                          /* pack u6 densely */
        const int bit = j * 6, by = bit >> 3, sh = bit & 7;
        uint16_t w; memcpy(&w, sub + by, 2);
        w = (uint16_t)((w & ~(0x3Fu << sh)) | ((uint16_t)(u6[j] & 0x3F) << sh));
        memcpy(sub + by, &w, 2);
    }
    if (lay == Q4K6_DENSE6_SH) { if (k == 0) memcpy(sup, &super_f16, 2); }
    else memcpy(sup + (size_t)k * 2, &super_f16, 2);
}

/* ---- scalar reference q8_K dot (DEFINES the value; INTEGER-exact trit sum) ----------------------
 * For each 256-super-block, each plane k, each 32-sub-group c: isum = sum_{p in group c}(t_p * y_p),
 * computed exactly in int32; contribution = (y.d * scale_k[c]) * isum, accumulated in float. */
static inline float q4k6_dot_scalar_q8k(const uint8_t *row, int in, int K, q4k6_layout lay,
                                        const q4k6_block_q8_K *y) {
    const int nsub = q4k6_nsub();
    const size_t sb = q4k6_super_bytes(K, lay);
    const int nsblk = in / Q4K6_QK_SUPER;
    float acc = 0.0f;
    float scales[8];
    for (int i = 0; i < nsblk; ++i) {
        const uint8_t *blk = row + (size_t)i * sb;
        const uint8_t *scale_region = blk + (size_t)K * (Q4K6_QK_SUPER / 4);
        const int8_t  *yq = y[i].qs;
        const float    yd = y[i].d;
        for (int k = 0; k < K; ++k) {
            const uint8_t *qs = blk + (size_t)k * (Q4K6_QK_SUPER / 4);        /* plane k, 64 B */
            q4k6_decode_plane_scales(scale_region, K, k, lay, scales);
            for (int c = 0; c < nsub; ++c) {                                  /* 8 groups of 32 */
                int32_t isum = 0;
                for (int q = 0; q < Q4K6_G; ++q) {
                    const int p = c * Q4K6_G + q;
                    isum += (int32_t)tqkp_trit(qs, p) * (int32_t)yq[p];
                }
                acc += (yd * scales[c]) * (float)isum;
            }
        }
    }
    return acc;
}

#if Q4K6_HAVE_AVX2
static inline float q4k6_hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

/* AVX2 q8_K dot — trit-dot ported VERBATIM from tqkp_gv_vec_dot_avx2 (K,g=32 => nsub=8, cps=1),
 * ONLY the scale line uses the q4k6 decode. `_mm256_maddubs_epi16(u_codes, y_i8)` needs u in [0,3]
 * and y in [-127,127] with |product-sum-of-2| < 2^15 (holds: max 2*2*127=508). */
static inline float q4k6_dot_avx2_q8k(const uint8_t *row, int in, int K, q4k6_layout lay,
                                      const q4k6_block_q8_K *y) {
    const int nsub = q4k6_nsub();
    const size_t sb = q4k6_super_bytes(K, lay);
    const int nsblk = in / Q4K6_QK_SUPER;
    const __m256i mask = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);
    __m256 sumf = _mm256_setzero_ps();
    float scales[8];
    for (int i = 0; i < nsblk; ++i) {
        const uint8_t *blk = row + (size_t)i * sb;
        const uint8_t *scale_region = blk + (size_t)K * (Q4K6_QK_SUPER / 4);
        __m256i qy[8];
        for (int c = 0; c < 8; ++c) qy[c] = _mm256_loadu_si256((const __m256i *)(y[i].qs + c*32));
        const int16_t *bs = y[i].bsums;
        for (int k = 0; k < K; ++k) {
            const uint8_t *qs = blk + (size_t)k * (Q4K6_QK_SUPER / 4);
            q4k6_decode_plane_scales(scale_region, K, k, lay, scales);
            __m256i m[8];
            __m256i pa = _mm256_loadu_si256((const __m256i *)(qs + 0));
            m[0] = _mm256_maddubs_epi16(_mm256_and_si256(pa, mask), qy[0]);
            m[1] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 2), mask), qy[1]);
            m[2] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 4), mask), qy[2]);
            m[3] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 6), mask), qy[3]);
            __m256i pb = _mm256_loadu_si256((const __m256i *)(qs + 32));
            m[4] = _mm256_maddubs_epi16(_mm256_and_si256(pb, mask), qy[4]);
            m[5] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 2), mask), qy[5]);
            m[6] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 4), mask), qy[6]);
            m[7] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 6), mask), qy[7]);
            for (int c = 0; c < nsub; ++c) {                                 /* cps=1: one 32-chunk per sub */
                const int32_t ysum = (int32_t)bs[c*2] + (int32_t)bs[c*2 + 1];
                __m256i r = _mm256_sub_epi32(_mm256_madd_epi16(m[c], ones),
                                             _mm256_set_epi32(0,0,0,0,0,0,0, ysum));
                const float sc = y[i].d * scales[c];
                sumf = _mm256_add_ps(sumf, _mm256_mul_ps(_mm256_cvtepi32_ps(r), _mm256_set1_ps(sc)));
            }
        }
    }
    return q4k6_hsum8(sumf);
}
#else
static inline float q4k6_dot_avx2_q8k(const uint8_t *row, int in, int K, q4k6_layout lay,
                                      const q4k6_block_q8_K *y) {
    return q4k6_dot_scalar_q8k(row, in, K, lay, y);
}
#endif

#if Q4K6_HAVE_VNNI
/* AVX-512-VNNI q8_K dot — UNVERIFIED intrinsics (guarded by the bench bit-exact gate; no speed
 * number is trusted unless scalar==vnni PASSES on the pod). vpdpbusd(acc, u8, i8) accumulates
 * 4 u8*i8 products per int32 lane. We feed 64 lanes (two 32-groups) per 512-bit dpbusd: lanes 0..7
 * carry group c's 4-sums, lanes 8..15 carry group c+1's (dpbusd lane j sums input bytes [4j,4j+3];
 * 32 bytes -> lanes 0..7, next 32 -> lanes 8..15). isum_group = sum of its 8 lanes minus ysum_group.
 * This is the Litespark "64 MACs/instruction" shape; the trit UNPACK still uses the AVX2 and/mask
 * path (no blend_epi8 LUT — that further optimization is a documented follow-up, NOT implemented). */
static inline int32_t q4k6_hsum_i32x8_lo(__m512i v) {   /* sum lanes 0..7 (256 low bits) */
    __m256i lo = _mm512_castsi512_si256(v);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1,0,3,2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(s);
}
static inline int32_t q4k6_hsum_i32x8_hi(__m512i v) {   /* sum lanes 8..15 (256 high bits) */
    __m256i hi = _mm512_extracti64x4_epi64(v, 1);
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(hi), _mm256_extracti128_si256(hi, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1,0,3,2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2,3,0,1)));
    return _mm_cvtsi128_si32(s);
}
static inline float q4k6_dot_vnni_q8k(const uint8_t *row, int in, int K, q4k6_layout lay,
                                      const q4k6_block_q8_K *y) {
    const int nsub = q4k6_nsub();
    const size_t sb = q4k6_super_bytes(K, lay);
    const int nsblk = in / Q4K6_QK_SUPER;
    const __m256i mask = _mm256_set1_epi8(3);
    float acc = 0.0f;
    float scales[8];
    for (int i = 0; i < nsblk; ++i) {
        const uint8_t *blk = row + (size_t)i * sb;
        const uint8_t *scale_region = blk + (size_t)K * (Q4K6_QK_SUPER / 4);
        const int16_t *bs = y[i].bsums;
        for (int k = 0; k < K; ++k) {
            const uint8_t *qs = blk + (size_t)k * (Q4K6_QK_SUPER / 4);
            q4k6_decode_plane_scales(scale_region, K, k, lay, scales);
            /* rebuild the 8 chunks of u-codes (t+1 in {0,1,2}) as 32xu8 each, like the AVX2 path */
            __m256i u[8];
            __m256i pa = _mm256_loadu_si256((const __m256i *)(qs + 0));
            u[0] = _mm256_and_si256(pa, mask);
            u[1] = _mm256_and_si256(_mm256_srli_epi16(pa, 2), mask);
            u[2] = _mm256_and_si256(_mm256_srli_epi16(pa, 4), mask);
            u[3] = _mm256_and_si256(_mm256_srli_epi16(pa, 6), mask);
            __m256i pb = _mm256_loadu_si256((const __m256i *)(qs + 32));
            u[4] = _mm256_and_si256(pb, mask);
            u[5] = _mm256_and_si256(_mm256_srli_epi16(pb, 2), mask);
            u[6] = _mm256_and_si256(_mm256_srli_epi16(pb, 4), mask);
            u[7] = _mm256_and_si256(_mm256_srli_epi16(pb, 6), mask);
            for (int c = 0; c < nsub; c += 2) {                              /* two 32-groups per dpbusd */
                const __m512i u512 = _mm512_inserti64x4(_mm512_castsi256_si512(u[c]), u[c+1], 1);
                const __m512i y512 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)(y[i].qs + c*32))),
                    _mm256_loadu_si256((const __m256i *)(y[i].qs + (c+1)*32)), 1);
                const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), u512, y512);
                const int32_t ysum0 = (int32_t)bs[c*2]     + (int32_t)bs[c*2 + 1];
                const int32_t ysum1 = (int32_t)bs[(c+1)*2] + (int32_t)bs[(c+1)*2 + 1];
                const int32_t isum0 = q4k6_hsum_i32x8_lo(dp) - ysum0;
                const int32_t isum1 = q4k6_hsum_i32x8_hi(dp) - ysum1;
                acc += (y[i].d * scales[c])     * (float)isum0;
                acc += (y[i].d * scales[c + 1]) * (float)isum1;
            }
        }
    }
    return acc;
}
#endif /* Q4K6_HAVE_VNNI */

/* ---- single-scale ternary q8_K dot: TQ2_0-upstream PROXY (nsub=1, no sub-scales) ----------------
 * Isolates the COST of q4k6's per-32 sub-scales vs a ternary format with one scale per 256 (what
 * TQ2_0 does). Same trit region (K*64), scale region = K fp16 per super. This is a KERNEL-level
 * proxy for the sub-scale overhead; the REAL TQ2_0 baseline is measured e2e in rd7_q4k6_e2e.py. */
static inline float q4k6_ternary1scale_avx2_q8k(const uint8_t *row, int in, int K,
                                                const q4k6_block_q8_K *y) {
#if Q4K6_HAVE_AVX2
    const size_t sb = (size_t)K * (Q4K6_QK_SUPER / 4) + (size_t)K * 2;       /* trits + K f16/256 */
    const int nsblk = in / Q4K6_QK_SUPER;
    const __m256i mask = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);
    __m256 sumf = _mm256_setzero_ps();
    for (int i = 0; i < nsblk; ++i) {
        const uint8_t *blk = row + (size_t)i * sb;
        const uint16_t *d = (const uint16_t *)(blk + (size_t)K * (Q4K6_QK_SUPER / 4));
        __m256i qy[8];
        for (int c = 0; c < 8; ++c) qy[c] = _mm256_loadu_si256((const __m256i *)(y[i].qs + c*32));
        const int16_t *bs = y[i].bsums;
        for (int k = 0; k < K; ++k) {
            const uint8_t *qs = blk + (size_t)k * (Q4K6_QK_SUPER / 4);
            __m256i pa = _mm256_loadu_si256((const __m256i *)(qs + 0));
            __m256i pb = _mm256_loadu_si256((const __m256i *)(qs + 32));
            __m256i m[8];
            m[0]=_mm256_maddubs_epi16(_mm256_and_si256(pa,mask),qy[0]);
            m[1]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa,2),mask),qy[1]);
            m[2]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa,4),mask),qy[2]);
            m[3]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa,6),mask),qy[3]);
            m[4]=_mm256_maddubs_epi16(_mm256_and_si256(pb,mask),qy[4]);
            m[5]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb,2),mask),qy[5]);
            m[6]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb,4),mask),qy[6]);
            m[7]=_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb,6),mask),qy[7]);
            __m256i acc16 = _mm256_setzero_si256();
            int32_t ysum = 0;
            for (int c = 0; c < 8; ++c) { acc16 = _mm256_add_epi16(acc16, m[c]); ysum += (int32_t)bs[c*2] + (int32_t)bs[c*2+1]; }
            __m256i r = _mm256_sub_epi32(_mm256_madd_epi16(acc16, ones), _mm256_set_epi32(0,0,0,0,0,0,0,ysum));
            const float sc = y[i].d * tqkp_fp16_to_fp32(d[k]);
            sumf = _mm256_add_ps(sumf, _mm256_mul_ps(_mm256_cvtepi32_ps(r), _mm256_set1_ps(sc)));
        }
    }
    return q4k6_hsum8(sumf);
#else
    (void)row;(void)in;(void)K;(void)y; return 0.0f;
#endif
}

#endif /* SASORI_Q4K6_Q8K_H */
