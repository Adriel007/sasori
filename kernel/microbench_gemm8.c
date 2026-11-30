/* microbench_gemm8 — is a TILED (unpack-once, reuse-across-8-columns) TQ3P dot worth building?
 *
 * WHY: the production kernel ggml_vec_dot_tq3p_q8_K has .nrows=1, so in PREFILL ggml calls it
 * row-by-row, once per activation column. With M columns the weight super-block is re-unpacked
 * (srli+and) M times. Hypothesis (reports/ptkq-opt/01-velocidade-k3.md, dir.1): unpacking the 3
 * trit-planes ONCE per (row, super-block) and reusing them across an M=8 q8_K tile beats calling
 * vec_dot 8x. This microbench measures that BEFORE touching ggml.
 *
 *   ROUTE A (baseline = today's prefill): for each weight row, call the *real* extern
 *           ggml_vec_dot_tq3p_q8_K 8x (once per column) -> weight unpacked 8x.
 *   ROUTE B (tiled): for each weight row + super-block, unpack the 3 planes ONCE into a scratch
 *           buffer, then run the maddubs/ysum/scale accumulation 8x reusing it. Same math as the
 *           vec_dot (u=trit+1 trick, per-block bsums subtraction, per-plane fp32 scale) — only the
 *           order changes (unpack hoisted out of the column loop). Written competently in AVX2,
 *           mirroring the patch's inner loop; if it still loses, that is a valid negative.
 *
 * CRITERION (documented, judged by the external harness): SUCCESS if RATIO A/B >= 1.4x,
 *           FALSIFIED if RATIO < 1.15x. RATIO is the tiling speedup.
 *
 * CORRECTNESS GATE: ROUTE B's 8 outputs must match ROUTE A's element-wise. fp16->fp32 is exact
 *           and the int16 maddubs accumulation is exact, so the only possible drift is fp32
 *           mul+add contraction (FMA) differing between the extern kernel's object and this one.
 *           => gate PASSES if max relative diff < 1e-4 (also prints max_abs_diff). A larger diff
 *           means the tiled logic is wrong and the numbers are meaningless.
 *
 * FAITHFULNESS / ASSUMPTIONS (review before trusting):
 *   - ROUTE A calls the SHIPPED kernel symbol (ground truth). ROUTE B is a hand-hoist of the
 *     patch's __AVX2__ tq3p inner loop; plane->qsN, (p0,p1)->qy0,qy1 / (p2,p3)->qy2,qy3 pairing,
 *     the ysum(=bsums) subtraction and the d1,d2,d3 scale order are copied verbatim.
 *   - q8_K activations are built with quantize_row_q8_K_ref (libggml-base) — the same quantizer
 *     kernel_probe.py uses to feed this exact vec_dot, so the block layout is guaranteed correct.
 *   - block layouts are re-declared locally and _Static_assert'd to the patch's sizes
 *     (block_tq3p=198 B, block_q8_K=292 B); a mismatch is a compile error, not silent garbage.
 *   - in MUST be a multiple of 256 (TQ3P super-block == QK_K == 256). The kernel assert(n%256==0)
 *     enforces it; we assert early with a clear message. NOTE: a real "896x4864" Qwen0.5B layer
 *     has in=896, which is NOT a multiple of 256 and is INVALID for TQ3P; we orient that layer as
 *     in=4864 (=19*256), out=896 (its down_proj form). Pick shapes with in%256==0.
 *   - Weights are random VALID trits (each 2-bit field in {0,1,2}); scales are fixed finite fp16
 *     (never NaN, so the gate stays meaningful). The kernel is data-independent (no data branches),
 *     so random content gives correct throughput; A and B share identical bytes, so the gate is
 *     a true consistency check of the tiling, independent of the (garbage) absolute values.
 *
 *   ./microbench_gemm8 <in> <out> <iters> <nth>     (defaults: 2048 6144 100 1)
 *   nth>1 needs -fopenmp at build time (rows are split across threads); without it nth is ignored.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "tqkp.h"   /* tqkp_fp16_to_fp32 (exact fp16->fp32), reference layout doc */

#define TILE     8      /* the M=8 activation tile the hypothesis is about (fixed) */
#define QK       256    /* QK_TQ3P == QK_K */
#define QB       (QK/4) /* 64 bytes/plane */

/* Local mirrors of the patch structs; sizes asserted against the patch's static_asserts. */
typedef struct { uint8_t qs1[QB], qs2[QB], qs3[QB]; uint16_t d1, d2, d3; } blk_tq3p;
typedef struct { float d; int8_t qs[QK]; int16_t bsums[QK/16]; } blk_q8_K;
_Static_assert(sizeof(blk_tq3p) == 3*QB + 6, "tq3p block size != patch (198)");
_Static_assert(sizeof(blk_q8_K) == 4 + QK + 32, "q8_K block size != ggml (292)");

/* Ground-truth kernel + the ref q8_K quantizer + cpu init (all confirmed exported, see
 * kernel_probe.py: vec_dot/ggml_cpu_init in libggml-cpu, quantize_row_q8_K_ref in libggml-base). */
extern void ggml_vec_dot_tq3p_q8_K(int n, float *s, size_t bs, const void *vx, size_t bx,
                                   const void *vy, size_t by, int nrc);
extern void quantize_row_q8_K_ref(const float *x, void *y, int64_t k);
extern void ggml_cpu_init(void);

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

/* ROUTE A: the shipped kernel, called 8x per row (re-unpacks the weight each call). */
static void route_a(int in, int out, size_t row_bytes, const uint8_t *W,
                    blk_q8_K *const *Y, float *o, int nth) {
    (void) nth;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < out; r++) {
        const uint8_t *wrow = W + (size_t) r * row_bytes;
        for (int c = 0; c < TILE; c++)
            ggml_vec_dot_tq3p_q8_K(in, &o[(size_t) r * TILE + c], 0, wrow, 0, Y[c], 0, 1);
    }
}

/* ROUTE B, one row: unpack each super-block's 3 planes ONCE, reuse the scratch across 8 columns. */
static inline void tiled_row(int nb, const blk_tq3p *wrow, blk_q8_K *const *Y, float *orow) {
    __m256 sumf[TILE];
    for (int c = 0; c < TILE; c++) sumf[c] = _mm256_setzero_ps();
    const __m256i m3 = _mm256_set1_epi8(3);

    for (int i = 0; i < nb; i++) {
        const blk_tq3p *b = &wrow[i];
        /* unpack once: wp[plane][half][sub] holds u=trit+1 bytes, exactly the kernel's p0..p3 */
        __m256i wp[3][2][4];
        const uint8_t *planes[3] = { b->qs1, b->qs2, b->qs3 };
        for (int pl = 0; pl < 3; pl++)
            for (int jj = 0; jj < 2; jj++) {
                __m256i q = _mm256_loadu_si256((const __m256i *) (planes[pl] + jj * 32));
                wp[pl][jj][0] = _mm256_and_si256(q, m3);
                wp[pl][jj][1] = _mm256_and_si256(_mm256_srli_epi16(q, 2), m3);
                wp[pl][jj][2] = _mm256_and_si256(_mm256_srli_epi16(q, 4), m3);
                wp[pl][jj][3] = _mm256_and_si256(_mm256_srli_epi16(q, 6), m3);
            }
        const float xd[3] = { tqkp_fp16_to_fp32(b->d1), tqkp_fp16_to_fp32(b->d2),
                              tqkp_fp16_to_fp32(b->d3) };

        for (int c = 0; c < TILE; c++) {
            const blk_q8_K *y = &Y[c][i];
            __m256i a0[3], a1[3];
            for (int pl = 0; pl < 3; pl++) { a0[pl] = _mm256_setzero_si256(); a1[pl] = a0[pl]; }
            for (int jj = 0; jj < 2; jj++) {
                const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (y->qs + jj * 128 +  0));
                const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (y->qs + jj * 128 + 32));
                const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (y->qs + jj * 128 + 64));
                const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (y->qs + jj * 128 + 96));
                for (int pl = 0; pl < 3; pl++) {
                    a0[pl] = _mm256_add_epi16(a0[pl], _mm256_add_epi16(
                        _mm256_maddubs_epi16(wp[pl][jj][0], qy0),
                        _mm256_maddubs_epi16(wp[pl][jj][1], qy1)));
                    a1[pl] = _mm256_add_epi16(a1[pl], _mm256_add_epi16(
                        _mm256_maddubs_epi16(wp[pl][jj][2], qy2),
                        _mm256_maddubs_epi16(wp[pl][jj][3], qy3)));
                }
            }
            const __m256i ysum = _mm256_loadu_si256((const __m256i *) y->bsums);
            for (int pl = 0; pl < 3; pl++) {
                const __m256 d = _mm256_set1_ps(y->d * xd[pl]);
                __m256i s = _mm256_madd_epi16(
                    _mm256_sub_epi16(_mm256_add_epi16(a0[pl], a1[pl]), ysum), _mm256_set1_epi16(1));
                sumf[c] = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(s), d), sumf[c]);
            }
        }
    }
    for (int c = 0; c < TILE; c++) orow[c] = hsum8(sumf[c]);
}

static void route_b(int in, int out, size_t row_bytes, const uint8_t *W,
                    blk_q8_K *const *Y, float *o, int nth) {
    const int nb = in / QK;
    (void) nth;
#pragma omp parallel for num_threads(nth) schedule(static)
    for (int r = 0; r < out; r++)
        tiled_row(nb, (const blk_tq3p *) (W + (size_t) r * row_bytes), Y, &o[(size_t) r * TILE]);
}

int main(int argc, char **argv) {
    const int in    = argc > 1 ? atoi(argv[1]) : 2048;
    const int out   = argc > 2 ? atoi(argv[2]) : 6144;
    const int iters = argc > 3 ? atoi(argv[3]) : 100;
    const int nth   = argc > 4 ? atoi(argv[4]) : 1;
    if (in % QK != 0) {
        fprintf(stderr, "in=%d must be a multiple of %d (TQ3P super-block)\n", in, QK);
        return 2;
    }
    srand(1234);
    ggml_cpu_init();

    const int nb = in / QK;
    const size_t row_bytes = (size_t) nb * sizeof(blk_tq3p);

    /* weight [in,out]: random VALID trits (2-bit fields in {0,1,2}) + fixed finite fp16 scales */
    static const uint16_t SCALE[8] = {0x2000,0x2100,0x2200,0x2300,0x2400,0x2500,0x2600,0x2700};
    uint8_t *W = (uint8_t *) malloc((size_t) out * row_bytes);
    for (size_t r = 0; r < (size_t) out; r++) {
        blk_tq3p *bp = (blk_tq3p *) (W + r * row_bytes);
        for (int i = 0; i < nb; i++) {
            uint8_t *pl[3] = { bp[i].qs1, bp[i].qs2, bp[i].qs3 };
            for (int p = 0; p < 3; p++)
                for (int k = 0; k < QB; k++)
                    pl[p][k] = (uint8_t) ((rand() % 3) | (rand() % 3) << 2 |
                                          (rand() % 3) << 4 | (rand() % 3) << 6);
            bp[i].d1 = SCALE[(r + i)     & 7];
            bp[i].d2 = SCALE[(r + i + 1) & 7];
            bp[i].d3 = SCALE[(r + i + 2) & 7];
        }
    }

    /* 8 activation columns, each F32 in [-1,1] -> q8_K via the ref quantizer */
    blk_q8_K *Y[TILE];
    float *xf = (float *) malloc((size_t) in * sizeof(float));
    for (int c = 0; c < TILE; c++) {
        Y[c] = (blk_q8_K *) malloc((size_t) nb * sizeof(blk_q8_K));
        for (int i = 0; i < in; i++) xf[i] = (float) rand() / RAND_MAX * 2.0f - 1.0f;
        quantize_row_q8_K_ref(xf, Y[c], in);
    }
    free(xf);

    float *oa = (float *) malloc((size_t) out * TILE * sizeof(float));
    float *ob = (float *) malloc((size_t) out * TILE * sizeof(float));

    /* correctness gate (deterministic, run once) */
    route_a(in, out, row_bytes, W, Y, oa, nth);
    route_b(in, out, row_bytes, W, Y, ob, nth);
    double madiff = 0.0, mref = 0.0;
    for (size_t i = 0; i < (size_t) out * TILE; i++) {
        double d = fabs((double) oa[i] - (double) ob[i]);
        if (d > madiff) madiff = d;
        if (fabs((double) oa[i]) > mref) mref = fabs((double) oa[i]);
    }
    const double rel = madiff / (mref + 1e-30);

    /* warmup + timing */
    for (int w = 0; w < 5; w++) { route_a(in, out, row_bytes, W, Y, oa, nth);
                                  route_b(in, out, row_bytes, W, Y, ob, nth); }
    double t0 = now_s();
    for (int it = 0; it < iters; it++) route_a(in, out, row_bytes, W, Y, oa, nth);
    const double us_a = (now_s() - t0) / iters * 1e6;
    t0 = now_s();
    for (int it = 0; it < iters; it++) route_b(in, out, row_bytes, W, Y, ob, nth);
    const double us_b = (now_s() - t0) / iters * 1e6;

    printf("shape in=%d out=%d M=%d nb=%d iters=%d nth=%d  row_bytes=%zu\n",
           in, out, TILE, nb, iters, nth, row_bytes);
    printf("  ROUTE A vec_dot x8 (unpack 8x)  : %.2f us/iter\n", us_a);
    printf("  ROUTE B tiled     (unpack 1x)   : %.2f us/iter\n", us_b);
    printf("  RATIO A/B (tiling speedup)      : %.3fx   [>=1.40 win, <1.15 falsified]\n",
           us_a / us_b);
    printf("  GATE max_abs_diff=%.3e  rel=%.3e  -> %s\n",
           madiff, rel, rel < 1e-4 ? "PASS" : "FAIL (tiled logic wrong)");

    for (int c = 0; c < TILE; c++) free(Y[c]);
    free(W); free(oa); free(ob);
    return rel < 1e-4 ? 0 : 1;
}
