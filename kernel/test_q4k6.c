/* Standalone bit-exact gate for the q4k6 scale format (R6-2, validation step 1). No llama.cpp, no GPU.
 *
 * Proves three things, in order (each stronger than the microbench's loose 5e-3 tol):
 *   (1) pack -> unpack is an EXACT inverse and repack is byte-identical (integers, tolerance ZERO).
 *   (2) the AVX2 vec_dot equals a scalar reference whose summation order is DEFINED to match the AVX2
 *       (8 lane accumulators + the exact hsum tree, single-rounding fmaf) -> ULP-EXACT, not "close".
 *   (3) both dot paths match a float64 dequant-then-dot value oracle within a loose f32 tol (catches a
 *       layout constant that both fast paths would share).
 * Plus, in fixture mode, dequant of a Python-emitted q4k6 tensor is BIT-EXACT (memcmp on fp32 bits)
 * vs sasori/scripts/rd6_q4k6_ref.py, and the C repack is byte-identical to Python's bytes.
 *
 * The q4k6 layout is documented in rd6_q4k6_ref.py; the trit unpack + AVX2 are ported from
 * microbench_gfine.c (the gate-R5-2 decode). Per row: nb=in/32 blocks of [qs_0[8]..qs_{K-1}[8],
 * sub_0..sub_{K-1}] (sub byte: bit7 sign, bits5..0 u6), then in/256 super-blocks of K fp16 super-scales.
 *
 * BUILD (needs tqkp.h in the same dir; -mfma is REQUIRED for the ULP-exact claim):
 *   gcc -O3 -mavx2 -mfma -ffp-contract=off -march=native test_q4k6.c -o test_q4k6 -lm
 * RUN:
 *   ./test_q4k6                       # random self-test (fixed seed), all K in {1,2,3}
 *   ./test_q4k6 q4k6_fixture.bin      # + Python<->C bit-exact cross-check (emit with rd6_q4k6_ref.py)
 *
 * -ffp-contract=off (the GCC-reliable knob; the pragma below is belt-and-suspenders) keeps the scalar
 * reference's bare `t0*xb[j]` a mul matching _mm256_mul_ps — it does NOT weaken the explicit fmaf()
 * calls, which stay true single-rounding FMAs (as do the _mm256_fmadd_ps intrinsics), so scalar-lane
 * and AVX2 run the identical {mul, fma, fma, fma, fma} op sequence per lane and match to the bit.
 * Do NOT add -ffast-math: it would let the compiler reassociate and the ULP claim would be meaningless.
 */
#pragma STDC FP_CONTRACT OFF
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>
#  define HAVE_AVX2 1
#else
#  define HAVE_AVX2 0
#endif
#include "tqkp.h"  /* tqkp_fp16_to_fp32 (IEEE-exact, matches numpy float16->float32) */

#define QK_SUPER 256
#define FIXTURE_MAGIC 0x51344B36

/* ------------------------------------------------------------------ layout helpers */
static inline size_t q4k6_row_bytes(int inn, int K) {
    return (size_t)(inn / 32) * (K * 8 + K) + (size_t)(inn / QK_SUPER) * (2 * K);
}
static inline const uint8_t *q4k6_block(const uint8_t *row, int b, int K) {
    return row + (size_t)b * (K * 8 + K);
}
static inline const uint8_t *q4k6_super(const uint8_t *row, int inn, int K) {
    return row + (size_t)(inn / 32) * (K * 8 + K);
}
/* fp16 super-scale for block b (super-block b/8 at g=32), plane k. */
static inline uint16_t q4k6_dsup16(const uint8_t *row, int inn, int b, int k, int K) {
    const uint8_t *sup = q4k6_super(row, inn, K);
    uint16_t h;
    memcpy(&h, sup + ((size_t)(b / 8) * K + k) * 2, 2);
    return h;
}

/* q4k6 block-scale decode: bit-flip fp32 sign iff sub sign set, then * u6 (ported from microbench). */
static inline float q4k6_scale(uint8_t sb, float dsupf) {
    uint32_t bits;
    memcpy(&bits, &dsupf, 4);
    bits ^= ((uint32_t)(sb & 0x80u)) << 24;
    float s;
    memcpy(&s, &bits, 4);
    return s * (float)(sb & 0x3F);
}

/* trit at local position q in [0,32) of a g=32 plane (strided-by-8: byte q&7, bit-pair q>>3). */
static inline int q4k6_trit(const uint8_t *qs, int q) {
    return ((qs[q & 7] >> (2 * (q >> 3))) & 3) - 1;
}

/* ------------------------------------------------------------------ pack / unpack (C, for self-test) */
static void q4k6_pack(uint8_t *row, int inn, int K, const int8_t *trits /*K*inn*/,
                      const int16_t *sub /*K*(inn/32)*/, const uint16_t *sup16 /*K*(inn/256)*/) {
    const int nb = inn / 32, nsuper = inn / QK_SUPER;
    memset(row, 0, q4k6_row_bytes(inn, K));
    for (int b = 0; b < nb; b++) {
        uint8_t *blk = row + (size_t)b * (K * 8 + K);
        for (int k = 0; k < K; k++) {
            uint8_t *qs = blk + k * 8;
            for (int q = 0; q < 32; q++)
                qs[q & 7] |= (uint8_t)(((int)trits[(size_t)k * inn + b * 32 + q] + 1) << (2 * (q >> 3)));
            const int16_t v = sub[(size_t)k * nb + b];
            const uint8_t mag = (uint8_t)(v < 0 ? -v : v);
            blk[K * 8 + k] = (uint8_t)((v < 0 ? 0x80u : 0u) | (mag & 0x3F));
        }
    }
    uint8_t *sup = q4k6_super(row, inn, K);
    for (int s = 0; s < nsuper; s++)
        for (int k = 0; k < K; k++)
            memcpy(sup + ((size_t)s * K + k) * 2, &sup16[(size_t)k * nsuper + s], 2);
}

/* dequant W (out*in float32) from packed bytes — matches Python dequant_q4k6 bit-for-bit. */
static void q4k6_dequant(const uint8_t *W_packed, int out, int inn, int K, float *W) {
    const int nb = inn / 32;
    for (int r = 0; r < out; r++) {
        const uint8_t *row = W_packed + (size_t)r * q4k6_row_bytes(inn, K);
        float *wr = W + (size_t)r * inn;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = q4k6_block(row, b, K);
            for (int q = 0; q < 32; q++) {
                float acc = 0.0f;
                for (int k = 0; k < K; k++) {
                    const float s = q4k6_scale(blk[K * 8 + k], tqkp_fp16_to_fp32(q4k6_dsup16(row, inn, b, k, K)));
                    acc += s * (float)q4k6_trit(blk + k * 8, q);
                }
                wr[b * 32 + q] = acc;
            }
        }
    }
}

/* ------------------------------------------------------------------ vec_dot: scalar-lane reference
 * DEFINES the summation order to equal the AVX2 kernel below: 8 float lanes, per-block per-plane the
 * exact mul-then-fma chain over the 4 bit-pairs, acc[j]=fma(s,d,acc[j]), then hsum8's exact tree.
 * With FP_CONTRACT OFF + fmaf this is bit-identical to the AVX2 result by construction. */
static float q4k6_dot_scalar_lane(const uint8_t *row, int inn, int K, const float *x) {
    float acc[8] = {0};
    const int nb = inn / 32;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = q4k6_block(row, b, K);
        const float *xb = x + (size_t)b * 32;
        for (int k = 0; k < K; k++) {
            const uint8_t *qs = blk + k * 8;
            const float d = q4k6_scale(blk[K * 8 + k], tqkp_fp16_to_fp32(q4k6_dsup16(row, inn, b, k, K)));
            for (int j = 0; j < 8; j++) {
                const float t0 = (float)((qs[j] >> 0) & 3) - 1.0f;
                const float t1 = (float)((qs[j] >> 2) & 3) - 1.0f;
                const float t2 = (float)((qs[j] >> 4) & 3) - 1.0f;
                const float t3 = (float)((qs[j] >> 6) & 3) - 1.0f;
                float s = t0 * xb[j];               /* mul, matches _mm256_mul_ps(t0,x0) */
                s = fmaf(t1, xb[8 + j], s);
                s = fmaf(t2, xb[16 + j], s);
                s = fmaf(t3, xb[24 + j], s);
                acc[j] = fmaf(s, d, acc[j]);         /* matches acc=_mm256_fmadd_ps(s,d,acc) */
            }
        }
    }
    /* hsum8 tree: A[j]=acc[j]+acc[j+4]; return (A0+A2)+(A1+A3). */
    const float A0 = acc[0] + acc[4], A1 = acc[1] + acc[5], A2 = acc[2] + acc[6], A3 = acc[3] + acc[7];
    return (A0 + A2) + (A1 + A3);
}

#if HAVE_AVX2
static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
static inline __m256 g32_plane_dot(const uint8_t *qs, __m256 x0, __m256 x1, __m256 x2, __m256 x3,
                                   __m128i m3, __m256 one) {
    const __m128i v = _mm_loadl_epi64((const __m128i *)qs);
    const __m128i w0 = _mm_and_si128(v, m3);
    const __m128i w1 = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    const __m128i w2 = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    const __m128i w3 = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    const __m256 t0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(w0)), one);
    const __m256 t1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(w1)), one);
    const __m256 t2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(w2)), one);
    const __m256 t3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(w3)), one);
    __m256 s = _mm256_mul_ps(t0, x0);
    s = _mm256_fmadd_ps(t1, x1, s);
    s = _mm256_fmadd_ps(t2, x2, s);
    s = _mm256_fmadd_ps(t3, x3, s);
    return s;
}
/* K2-g32 q4k6 AVX2 (ported from microbench g32q4k6_dot_avx2; super reloaded per 256-super-block). */
static float q4k6_dot_avx2(const uint8_t *row, int inn, int K, const float *x) {
    const int nb = inn / 32;
    const __m128i m3 = _mm_set1_epi8(3);
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = q4k6_block(row, b, K);
        const float *xb = x + (size_t)b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb + 0);
        const __m256 x1 = _mm256_loadu_ps(xb + 8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);
        for (int k = 0; k < K; k++) {
            const __m256 d = _mm256_set1_ps(q4k6_scale(blk[K * 8 + k],
                                            tqkp_fp16_to_fp32(q4k6_dsup16(row, inn, b, k, K))));
            const __m256 s = g32_plane_dot(blk + k * 8, x0, x1, x2, x3, m3, one);
            acc = _mm256_fmadd_ps(s, d, acc);
        }
    }
    return hsum8(acc);
}
#else
static float q4k6_dot_avx2(const uint8_t *row, int inn, int K, const float *x) {
    return q4k6_dot_scalar_lane(row, inn, K, x);  /* no AVX2: ULP check is degenerate (WARN printed) */
}
#endif

/* ------------------------------------------------------------------ harness */
static uint32_t g_rng = 0x9e3779b9u;
static inline uint32_t xr(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x; }

static void gen_x(float *x, int inn) {
    for (int j = 0; j < inn; j++) x[j] = (float)((int)(xr() % 2000) - 1000) / 1000.0f;
}

/* returns 0 on PASS. (a) scalar-lane vs AVX2 = ULP-EXACT (bit compare, tol 0); (b) AVX2 vs a float64
 * dequant-then-dot value oracle, error taken RELATIVE TO THE L1 NORM of the terms so near-zero
 * cancellation rows can't false-fail (a gross layout bug shows up as O(1) here). */
static int check_dot(const uint8_t *packed, int out, int inn, int K, const float *x,
                     const float *W, const char *tag) {
    double worst_rel = 0.0;
    long ulp_mismatch = 0;
    int first_r = -1;
    for (int r = 0; r < out; r++) {
        const uint8_t *row = packed + (size_t)r * q4k6_row_bytes(inn, K);
        const float ys = q4k6_dot_scalar_lane(row, inn, K, x);
        const float ya = q4k6_dot_avx2(row, inn, K, x);
        if (memcmp(&ys, &ya, sizeof(float)) != 0) {          /* ULP-exact: bit compare, tolerance 0 */
            if (first_r < 0) first_r = r;
            ulp_mismatch++;
        }
        double yref = 0.0, yabs = 0.0;
        for (int j = 0; j < inn; j++) {
            const double p = (double)W[(size_t)r * inn + j] * (double)x[j];
            yref += p; yabs += fabs(p);
        }
        const double rel = fabs((double)ya - yref) / (yabs + 1e-30);
        if (rel > worst_rel) worst_rel = rel;
    }
    printf("RESULT %s ulp_mismatch=%ld/%d  oracle_maxrel_L1=%.3e\n", tag, ulp_mismatch, out, worst_rel);
    if (ulp_mismatch) printf("RESULT %s FIRST_ULP_DIVERGENCE row=%d\n", tag, first_r);
    return (ulp_mismatch == 0 && worst_rel < 1e-4) ? 0 : 1;   /* f32-vs-f64 rel-to-L1 ~1e-6; 1e-4 has margin */
}

static int self_test(void) {
    int fail = 0;
    for (int K = 1; K <= 3; K++) {
        const int out = 40, inn = 512, nb = inn / 32, nsuper = inn / QK_SUPER;
        const size_t rb = q4k6_row_bytes(inn, K);
        uint8_t *packed = malloc((size_t)out * rb);
        float *x = malloc((size_t)inn * sizeof(float));
        float *W = malloc((size_t)out * inn * sizeof(float));
        int8_t tr[3 * 512], tr2[3 * 512];     /* row-local (K<=3, inn=512): originals + decoded */
        int16_t sr[3 * 16], sr2[3 * 16];
        uint16_t su[3 * 2], su2[3 * 2];
        uint8_t repacked[3 * 512];            /* >= max row bytes (K3: 444) */
        long int_bad = 0, byte_bad = 0;

        for (int r = 0; r < out; r++) {
            for (size_t i = 0; i < (size_t)K * inn; i++) tr[i] = (int8_t)((int)(xr() % 3) - 1);
            for (size_t i = 0; i < (size_t)K * nb; i++) {
                int mag = (int)(xr() % 64);                    /* [0,63] */
                sr[i] = (xr() & 1) ? (int16_t)(-mag) : (int16_t)mag;
            }
            for (size_t i = 0; i < (size_t)K * nsuper; i++) {  /* random finite fp16 (exp 6..10) */
                int e = (int)(xr() % 5) + 6;
                su[i] = (uint16_t)((e << 10) | (xr() & 0x3FF));
            }
            uint8_t *row = packed + (size_t)r * rb;
            q4k6_pack(row, inn, K, tr, sr, su);

            /* (1a) decode == original, tolerance ZERO on integers (trits, sub, super bits) */
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = q4k6_block(row, b, K);
                for (int k = 0; k < K; k++) {
                    for (int q = 0; q < 32; q++) tr2[(size_t)k * inn + b * 32 + q] = (int8_t)q4k6_trit(blk + k * 8, q);
                    const uint8_t sb = blk[K * 8 + k];
                    sr2[(size_t)k * nb + b] = (sb & 0x80) ? (int16_t)(-(sb & 0x3F)) : (int16_t)(sb & 0x3F);
                }
            }
            for (int s = 0; s < nsuper; s++)
                for (int k = 0; k < K; k++) su2[(size_t)k * nsuper + s] = q4k6_dsup16(row, inn, s * 8, k, K);
            if (memcmp(tr, tr2, (size_t)K * inn) != 0) int_bad++;
            if (memcmp(sr, sr2, (size_t)K * nb * sizeof(int16_t)) != 0) int_bad++;
            if (memcmp(su, su2, (size_t)K * nsuper * sizeof(uint16_t)) != 0) int_bad++;
            /* (1b) repack from decoded == original bytes */
            q4k6_pack(repacked, inn, K, tr2, sr2, su2);
            if (memcmp(row, repacked, rb) != 0) byte_bad++;
        }
        printf("RESULT selftest_K%d unpack_int_exact=%s  repack_byteexact=%s\n", K,
               int_bad ? "FAIL" : "PASS", byte_bad ? "FAIL" : "PASS");
        if (int_bad || byte_bad) fail = 1;

        /* (2)+(3) dequant + ULP-exact dot + float64 value oracle */
        q4k6_dequant(packed, out, inn, K, W);
        gen_x(x, inn);
        char tag[32]; snprintf(tag, sizeof tag, "selftest_K%d", K);
        if (check_dot(packed, out, inn, K, x, W, tag)) fail = 1;

        free(packed); free(x); free(W);
    }
    return fail;
}

static void *xread(FILE *f, size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "fixture read fail (%zu B)\n", n); exit(2); }
    return p;
}

static int fixture_test(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); return 2; }
    int32_t hdr[5];
    if (fread(hdr, sizeof(int32_t), 5, f) != 5) { fprintf(stderr, "hdr\n"); return 2; }
    if (hdr[0] != FIXTURE_MAGIC) { fprintf(stderr, "bad magic 0x%X\n", hdr[0]); return 2; }
    const int out = hdr[1], inn = hdr[2], g = hdr[3], K = hdr[4];
    if (g != 32) { fprintf(stderr, "fixture g=%d != 32\n", g); return 2; }
    const size_t rb = q4k6_row_bytes(inn, K);
    uint8_t *packed = xread(f, (size_t)out * rb);
    float *refW = xread(f, (size_t)out * inn * sizeof(float));
    float *x = xread(f, (size_t)inn * sizeof(float));
    double *refdot = xread(f, (size_t)out * sizeof(double));
    fclose(f);

    /* Python<->C: dequant must be BIT-EXACT (memcmp on fp32) vs rd6_q4k6_ref.py */
    float *W = malloc((size_t)out * inn * sizeof(float));
    q4k6_dequant(packed, out, inn, K, W);
    long wbad = 0; int wr0 = -1, wc0 = -1;
    for (int r = 0; r < out; r++)
        for (int j = 0; j < inn; j++) {
            const size_t i = (size_t)r * inn + j;
            if (memcmp(&W[i], &refW[i], sizeof(float)) != 0) { if (wr0 < 0) { wr0 = r; wc0 = j; } wbad++; }
        }
    printf("RESULT fixture %dx%d g%d K%d dequant_bitexact=%s  mismatched=%ld/%d\n",
           out, inn, g, K, wbad == 0 ? "PASS" : "FAIL", wbad, out * inn);
    if (wbad) printf("RESULT fixture FIRST_W_DIVERGENCE row=%d col=%d  C=%.9g py=%.9g\n",
                     wr0, wc0, (double)W[(size_t)wr0 * inn + wc0], (double)refW[(size_t)wr0 * inn + wc0]);

    /* Python's numpy-f64 dot vs C's sequential-f64 dot of the SAME (bit-exact) W: only the f64
     * summation ORDER differs, so error relative to the term L1 norm is ~1e-15. */
    double dmaxrel = 0.0;
    for (int r = 0; r < out; r++) {
        double y = 0.0, yabs = 0.0;
        for (int j = 0; j < inn; j++) {
            const double p = (double)W[(size_t)r * inn + j] * (double)x[j];
            y += p; yabs += fabs(p);
        }
        const double rel = fabs(y - refdot[r]) / (yabs + 1e-30);
        if (rel > dmaxrel) dmaxrel = rel;
    }
    printf("RESULT fixture py_dot_vs_C_maxrel_L1=%.3e\n", dmaxrel);

    /* ULP-exact scalar-lane vs AVX2 on the real fixture activation */
    int dfail = check_dot(packed, out, inn, K, x, W, "fixture");

    free(packed); free(refW); free(x); free(refdot); free(W);
    return (wbad == 0 && dmaxrel < 1e-9 && dfail == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (!HAVE_AVX2)
        printf("RESULT WARN=no_avx2  (built without AVX2/FMA; ULP-exact check is scalar-vs-scalar, meaningless)\n");
    int fail = self_test();
    if (argc > 1) fail |= fixture_test(argv[1]);
    printf("Q4K6_BITEXACT=%s\n", fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
