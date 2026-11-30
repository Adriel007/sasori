/* microbench_gfine — GATE for R5-2: with the g-fine (g=32) sub-scale loop VECTORIZED and the
 * sub-scales stored in the q4k6 format (6-bit magnitude + sign vs a per-plane super-scale), does
 * K2-g32-q4k6 (~4.5 bpw) reach >=0.85x of the vectorized K2-g256-f16 path, and how does it compare
 * to K3-g256-f16 (6.19 bpw), the production iso-quality format? All at real AVX2, decode-shaped
 * (M=1 row-dot), measured in BOTH a hot-cache (compute-bound) and a streaming (bandwidth-bound)
 * regime — production decode is streaming.
 *
 * WHY: production ships K3-g256-f16 (198 B/256 = 0.7734 B/elem = 6.19 bpw), iso-quality ~FP at 14B.
 * The R5 plan's ship candidate is K2-g32 with q4k6 scales: same trits (2 planes, 2 bit each = 4 bpw)
 * but per-block scales compressed from f16 to sign+6-bit vs a per-plane super-scale, so the g-fine
 * scale overhead stops eating the byte win. Byte ratio q4k6/K3 = 0.5625/0.7734 = 0.727 => streaming
 * ceiling ~1.375x tok/s at iso-quality (the plan predicted net ~1.25x). This microbench measures the
 * kernel side of that claim BEFORE touching ggml, and keeps the earlier f16-g32 numbers as context:
 * they document that g-fine with f16 scales alone (0.625 B/elem, ceiling 0.825 < 0.85) can NEVER
 * close the gate — the q4k6 scale format is what makes the gate attainable.
 *
 * SIX kernels over K2 (same logical weight W, same activation x, same numeric result) + two over K3:
 *   (1) K2 g=256 f16 SCALAR — reference (repo tqkp_vec_dot_row, shipped scalar reference path).
 *   (2) K2 g=32  f16 SCALAR — reproduces the reported ~0.776x g-fine penalty (scalar sub-scale loop).
 *   (3) K2 g=32  f16 AVX2   — vectorized trit dot + deferred vectorized sub-scale application.
 *   (4) K2 g=256 f16 AVX2   — fair vectorized baseline (in production BOTH paths get vectorized).
 *   (5) K2 g=32  q4k6 SCALAR / (6) AVX2 — the ship candidate: 7-bit scales (sign + u6), per-plane
 *       f16 super-scale hoisted out of the block loop.
 *   (7) K3 g=256 f16 SCALAR (tqkp_vec_dot_row K=3) / (8) AVX2 — the production iso-quality format.
 *
 * q4k6 LAYOUT (as implemented here):
 *   block (g=32, K=2): uint8 qs1[8], qs2[8] (strided-by-8: byte=p&7, bit-pair=p>>3), then 1 scale
 *   byte per plane: bit7=sign, bits5..0=u6 (bit6 unused => 14 of 16 scale bits used, honest padding).
 *   18 B / 32 elem = 0.5625 B/elem = 4.50 bpw (dense 7-bit packing would reach 14 bits/block = 4.44).
 *   Scale decode: s_k = (-1)^sign * u6 * d_super[row][plane]. NOTE on the /63: the spec phrasing
 *   "sign*(u6/63)*d_super" is realized by folding the /63 normalization INTO the stored super-scale
 *   at pack time (d_super_stored = d_super/63). That is exactly Q4_K's integer-scale decode (block
 *   scale = 6-bit int * super-scale, no division at decode), one less op, and it lets the
 *   correctness gate be EXACT (see below).
 *   Super-scale placement: here d_super is one f16 per (row,plane) in a side array, hoisted to a
 *   float outside the block loop (converted 1x per row/plane). In a REAL GGUF the type system needs
 *   self-contained blocks, so d_super would live per SUPER-BLOCK of 256 (Q4_K-style): 2x64 B trits
 *   + 8 sub-scale bytes/plane + 2 f16 = 148 B/256 byte-aligned (4.625 bpw), or 144 B with dense
 *   6-bit packing (4.5 bpw). Our per-row array slightly UNDERCOUNTS streamed bytes vs that
 *   (0.5625+eps vs 0.578 B/elem, ~+2.7%); the RESULT lines print both accountings so the report can
 *   apply either ceiling. The LOOP structure (scale decode per block, super-scale hoisted) is
 *   faithful to what the real kernel would do.
 *
 * AVX2 vectorization strategy (how 2-bit trits become vectorized add/subtract):
 *   The strided plane layout puts consecutive SIMD-lane positions in consecutive BYTES at the SAME
 *   bit-pair (that is exactly why the tq2_0-style kernel uses it). So one 8-/32-byte load + the
 *   standard `(v >> 2*bp) & 0x03` idiom (srli_epi16 then AND set1_epi8(3); cross-byte bits are
 *   masked off) yields, for each bit-pair bp, a run of u = trit+1 bytes in {0,1,2}. We zero-extend
 *   to int32 (cvtepu8_epi32), convert to float, subtract 1.0 -> trit in {-1,0,+1} as float, then
 *   s += trit_f * x via _mm256_fmadd_ps. trit_f is exactly -1/0/+1, so the FMA is EXACT (no rounding
 *   beyond accumulation) and the vectorized result differs from scalar ONLY by summation order.
 *   The sub-scale is applied VECTORIZED and DEFERRED: per-block s stays an __m256, acc_vec =
 *   fmadd(s, broadcast(d), acc_vec), ONE horizontal sum per row — no per-block hsum. For q4k6 the
 *   scale unpack itself stays scalar (1 byte load + branchless sign-XOR + int->float + 1 mul per
 *   block/plane — negligible; what matters is the trit dot + deferred scale, which are vectorized).
 *
 * BYTE CEILINGS (streaming = bandwidth-bound, useful elem/s capped by the elem/byte ratio):
 *   K2 g256 f16: 132 B/256 = 0.515625 B/elem      K2 g32 f16 : 20 B/32  = 0.625    B/elem
 *   K2 g32 q4k6:  18 B/32  = 0.5625   B/elem      K3 g256 f16: 198 B/256 = 0.773438 B/elem
 *   g32f16 /g256f16 ceiling = 0.825  (< 0.85: f16 g-fine can NEVER pass the gate — bytes, not loop)
 *   q4k6   /g256f16 ceiling = 0.9167 (>= 0.85: the corrected, pre-registered gate IS attainable)
 *   q4k6   /K3g256  ceiling = 1.375  (the ship/business number; plan predicted net ~1.25x)
 *
 * CORRECTNESS FIRST (timed only after the gate passes):
 *   All K2 variants must decode the IDENTICAL W. Scales are constructed to be EXACTLY representable
 *   in both formats: magnitude = u6 * 2^(e-6) with u6 in [32,63], e in {-1,0,1} => exact in fp16
 *   (6 significant bits <= 11-bit mantissa) and exact as u6 * (power-of-two super-scale) in q4k6.
 *   So any mismatch beyond summation-order noise is an unpack/layout BUG, which is the point of the
 *   check — it does NOT measure q4k6 SQNR (scale re-quantization error was already measured in R2).
 *   K3 AVX2 is checked against the tqkp_vec_dot_row(K=3) scalar reference on the same bytes.
 *
 * BUILD (no ggml dependency; self-contained, needs tqkp.h in the same dir):
 *   gcc -O3 -mavx2 -mfma -march=native microbench_gfine.c -o microbench_gfine -lm
 *   (-march=native defines __AVX2__/__FMA__; without them the AVX2 paths fall back to scalar and
 *    WARN=no_avx2 is printed — the gate is then meaningless.)
 *
 * RUN:
 *   ./microbench_gfine [in] [stream_mb] [hot_rows] [reps]     (defaults: 1536 256 64 9)
 *   in must be a multiple of 256. stream_mb sizes the SMALLEST weight buffer (q4k6); it must exceed
 *   the CPU's L3 to actually stream from RAM (bump on big-L3 EPYC). Total allocation is ~4.4x
 *   stream_mb (four weight formats live at once).
 *
 * OUTPUT / how to read it (lines start with RESULT for easy parsing):
 *   RESULT bytes_per_elem_*                          format costs (see table above)
 *   RESULT *_byte_ratio_ceiling / q4k6_real_gguf_*   streaming ceilings + per-super-block accounting
 *   RESULT correctness_* / CORRECTNESS=PASS|FAIL     abort before timing if FAIL
 *   RESULT <hot|stream>_<variant>_{us_per_rowdot,GBps,Gelemps}   per-variant throughput
 *   RESULT g32_scalar_over_g256_*                    the reported ~0.776 scalar g-fine penalty
 *   RESULT F16_GATE_RATIO_* / F16_FAIR_RATIO_*       legacy f16-g32 ratios (context: cannot pass)
 *   RESULT Q4K6_RATIO_hot / Q4K6_RATIO_stream        g32q4k6_avx2 / g256f16_avx2 (ceiling 0.9167)
 *   RESULT SHIP_RATIO_hot / SHIP_RATIO_stream        g32q4k6_avx2 / k3g256_avx2  (ceiling 1.375)
 *   RESULT GATE_RATIO=<x>                            = Q4K6_RATIO_stream (decode is streaming)
 *   RESULT GATE_VERDICT=PASS|FAIL                    PASS iff GATE_RATIO >= 0.85
 *   RESULT SHIP_RATIO=<x>                            = SHIP_RATIO_stream (the business number)
 * Interpreting honestly: if the machine is truly bandwidth-bound, expect Q4K6_RATIO_stream near
 * 0.92 and SHIP_RATIO_stream near 1.3-1.375; compute leakage (scale decode, unpack) pulls both
 * down. A SHIP_RATIO_stream >= ~1.2 supports the plan's net ~1.25x tok/s claim on the kernel side;
 * the f16 ratios are printed to document that WITHOUT the q4k6 scale format the g-fine path is
 * byte-capped below the gate no matter how well the loop is vectorized.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "tqkp.h"   /* tqkp_fp16_to_fp32, tqkp_vec_dot_row (g256 scalar reference), strided layout doc */

#define GATE 0.85   /* gate threshold for GATE_RATIO (= Q4K6_RATIO_stream) */

#if defined(__AVX2__) && defined(__FMA__)
#  define HAVE_AVX2 1
#else
#  define HAVE_AVX2 0
#endif

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* fast, deterministic PRNG (rand() would dominate the multi-hundred-MB weight generation) */
static uint32_t g_rng = 0x9e3779b9u;
static inline uint32_t xr(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; g_rng = x; return x; }

/* ---- packing (same logical trits into every K2 layout => variants are numerically comparable) ----
 * g=256: strided per tqkp.h/tqkp_trit  -> byte=(p/128)*32+(p%32), bit-pair=(p/32)%4, 64 bytes/plane.
 * g=32 : strided-by-8 (the tq2_0 idea scaled to 32) -> byte=p&7, bit-pair=p>>3, 8 bytes/plane. This
 *        keeps consecutive lanes in consecutive bytes at the same bit-pair, so AVX2 can unpack it. */
static inline void pack_g256(uint8_t *plane /*64 B, pre-zeroed*/, const int8_t *trit /*256*/) {
    for (int p = 0; p < 256; p++) {
        const int u = trit[p] + 1;                 /* {0,1,2} */
        const int byte = (p / 128) * 32 + (p % 32);
        const int bp   = (p / 32) % 4;
        plane[byte] |= (uint8_t)(u << (2 * bp));
    }
}
static inline void pack_g32(uint8_t *plane /*8 B, pre-zeroed*/, const int8_t *trit /*32*/) {
    for (int p = 0; p < 32; p++) {
        const int u = trit[p] + 1;
        plane[p & 7] |= (uint8_t)(u << (2 * (p >> 3)));
    }
}

/* Exactly-representable scale generator (see header): magnitude u6*2^(e-6), u6 in [32,63], e in
 * {-1,0,1}, random sign. Emits the SAME real number three ways: f16 bits (for f16 formats), the
 * q4k6 scale byte (bit7=sign, bits5..0=u6), and the f16 super-scale 2^(e-6) (exp-only, mantissa 0).
 * fp16 check: value = (-1)^s * 2^((14+e)-15) * (1+(u6-32)/32) = (-1)^s * u6 * 2^(e-6). Exact. */
typedef struct { uint16_t f16; uint8_t qbyte; uint16_t dsup16; } sc_t;
static inline sc_t gen_scale(void) {
    const uint32_t rr = xr();
    const int sign = (int)(rr & 1);
    const int u6   = 32 + (int)((rr >> 1) % 32);   /* [32,63]: top bit set => 5-bit fp16 mantissa */
    const int e    = (int)((rr >> 6) % 3) - 1;     /* {-1,0,1} */
    sc_t s;
    s.f16    = (uint16_t)((sign << 15) | ((14 + e) << 10) | ((u6 - 32) << 5));
    s.qbyte  = (uint8_t)((sign << 7) | u6);        /* bit6 unused (honest 7-of-8 padding) */
    s.dsup16 = (uint16_t)((9 + e) << 10);          /* 2^(e-6), power of two => products exact */
    return s;
}

/* q4k6 block-scale decode: branchless sign via bit-XOR (what a real kernel does — no branch to be
 * "helped" by our per-row-constant test data), then integer-magnitude * hoisted super-scale. */
static inline float q4k6_scale(uint8_t sb, float dsupf) {
    uint32_t b; memcpy(&b, &dsupf, 4);
    b ^= ((uint32_t)(sb & 0x80u)) << 24;           /* flip fp32 sign bit iff scale sign bit set */
    float s; memcpy(&s, &b, 4);
    return s * (float)(sb & 0x3F);
}

/* ------------- kernels: all take (row, in, x, dsup_row) and return the row dot ------------- */
/* dsup_row = 2 f16 super-scales for this row (q4k6 only; NULL and ignored for f16 formats). */

/* (1) K2 g=256 f16 SCALAR: the repo's shipped scalar reference (strided, mul-free trit add/sub). */
static float g256k2_dot_scalar(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup;
    return tqkp_vec_dot_row(row, in, 256, 2, x);
}
/* (7) K3 g=256 f16 SCALAR: same reference path with K=3 (198 B/block). */
static float g256k3_dot_scalar(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup;
    return tqkp_vec_dot_row(row, in, 256, 3, x);
}

/* (2) K2 g=32 f16 SCALAR: same structure, 8x more blocks => 8x more per-block sub-scale handling. */
static float g32f16_dot_scalar(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup;
    const int nb = in / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 20;      /* 2*8 + 2*2 = 20 B/block */
        const float   *xb  = x   + (size_t)b * 32;
        for (int k = 0; k < 2; k++) {
            uint16_t dh; memcpy(&dh, blk + 16 + k * 2, 2);
            const float d = tqkp_fp16_to_fp32(dh);
            const uint8_t *qs = blk + k * 8;
            float s = 0.0f;
            for (int p = 0; p < 32; p++) {
                const int t = ((qs[p & 7] >> (2 * (p >> 3))) & 3) - 1;
                if (t) s = (t > 0) ? s + xb[p] : s - xb[p];
            }
            acc += d * s;
        }
    }
    return acc;
}

/* (5) K2 g=32 q4k6 SCALAR: 18 B/block; scale = sign+u6 byte * per-(row,plane) super-scale, the
 * super-scale converted fp16->fp32 ONCE per row/plane (hoisted out of the block loop). */
static float g32q4k6_dot_scalar(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    const int nb = in / 32;
    const float dsupf[2] = { tqkp_fp16_to_fp32(dsup[0]), tqkp_fp16_to_fp32(dsup[1]) };
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 18;      /* 2*8 + 2*1 = 18 B/block */
        const float   *xb  = x   + (size_t)b * 32;
        for (int k = 0; k < 2; k++) {
            const float d = q4k6_scale(blk[16 + k], dsupf[k]);
            const uint8_t *qs = blk + k * 8;
            float s = 0.0f;
            for (int p = 0; p < 32; p++) {
                const int t = ((qs[p & 7] >> (2 * (p >> 3))) & 3) - 1;
                if (t) s = (t > 0) ? s + xb[p] : s - xb[p];
            }
            acc += d * s;
        }
    }
    return acc;
}

#if HAVE_AVX2
static inline float hsum8(__m256 x) {
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

/* g=32 trit-dot core: unpack the 8 packed bytes (32 trits) of one plane into 4 bit-pair groups of
 * 8, FMA against x0..x3. Shared by the f16 and q4k6 g=32 kernels (identical trit layout). */
static inline __m256 g32_plane_dot(const uint8_t *qs, __m256 x0, __m256 x1, __m256 x2, __m256 x3,
                                   __m128i m3, __m256 one) {
    const __m128i v  = _mm_loadl_epi64((const __m128i *)qs);   /* 8 bytes = 32 trits */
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

/* (3) K2 g=32 f16 AVX2: vectorized trit dot + DEFERRED vectorized sub-scale application
 * (acc_vec += d * s_vec; one hsum per row, no per-block horizontal sum). */
static float g32f16_dot_avx2(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup;
    const int nb = in / 32;
    const __m128i m3  = _mm_set1_epi8(3);
    const __m256  one = _mm256_set1_ps(1.0f);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 20;
        const float   *xb  = x   + (size_t)b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb +  0);   /* logical positions 0..7   (bit-pair 0) */
        const __m256 x1 = _mm256_loadu_ps(xb +  8);   /* 8..15  (bit-pair 1) */
        const __m256 x2 = _mm256_loadu_ps(xb + 16);   /* 16..23 (bit-pair 2) */
        const __m256 x3 = _mm256_loadu_ps(xb + 24);   /* 24..31 (bit-pair 3) */
        for (int k = 0; k < 2; k++) {
            uint16_t dh; memcpy(&dh, blk + 16 + k * 2, 2);
            const __m256 d = _mm256_set1_ps(tqkp_fp16_to_fp32(dh));
            const __m256 s = g32_plane_dot(blk + k * 8, x0, x1, x2, x3, m3, one);
            acc = _mm256_fmadd_ps(s, d, acc);          /* vectorized sub-scale application */
        }
    }
    return hsum8(acc);
}

/* (6) K2 g=32 q4k6 AVX2: same vectorized trit dot; scale unpack is scalar (1 byte + XOR sign +
 * int->float + 1 mul per block/plane) with the fp16 super-scale hoisted to once per row/plane. */
static float g32q4k6_dot_avx2(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    const int nb = in / 32;
    const __m128i m3  = _mm_set1_epi8(3);
    const __m256  one = _mm256_set1_ps(1.0f);
    const float dsupf[2] = { tqkp_fp16_to_fp32(dsup[0]), tqkp_fp16_to_fp32(dsup[1]) };
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * 18;
        const float   *xb  = x   + (size_t)b * 32;
        const __m256 x0 = _mm256_loadu_ps(xb +  0);
        const __m256 x1 = _mm256_loadu_ps(xb +  8);
        const __m256 x2 = _mm256_loadu_ps(xb + 16);
        const __m256 x3 = _mm256_loadu_ps(xb + 24);
        for (int k = 0; k < 2; k++) {
            const __m256 d = _mm256_set1_ps(q4k6_scale(blk[16 + k], dsupf[k]));
            const __m256 s = g32_plane_dot(blk + k * 8, x0, x1, x2, x3, m3, one);
            acc = _mm256_fmadd_ps(s, d, acc);
        }
    }
    return hsum8(acc);
}

/* Unpack one 32-byte group of u-bytes (mask already applied) into 4x8 float trits and FMA into s.
 * Byte j of `w` is u for logical position (base + j); xp points at x[base]. */
static inline __m256 fma32(__m256i w, const float *xp, __m256 s, __m256 one) {
    const __m128i lo = _mm256_castsi256_si128(w);        /* bytes 0..15  */
    const __m128i hi = _mm256_extracti128_si256(w, 1);   /* bytes 16..31 */
    const __m256 t0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), one);                 /* 0..7   */
    const __m256 t1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), one); /* 8..15  */
    const __m256 t2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), one);                 /* 16..23 */
    const __m256 t3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), one); /* 24..31 */
    s = _mm256_fmadd_ps(t0, _mm256_loadu_ps(xp +  0), s);
    s = _mm256_fmadd_ps(t1, _mm256_loadu_ps(xp +  8), s);
    s = _mm256_fmadd_ps(t2, _mm256_loadu_ps(xp + 16), s);
    s = _mm256_fmadd_ps(t3, _mm256_loadu_ps(xp + 24), s);
    return s;
}

/* g=256 f16 AVX2, parameterized by K (K passed as a compile-time constant via the wrappers, so the
 * compiler specializes the loop). 64 B/plane = two 32-byte halves, 4 bit-pairs each. */
static inline float g256_dot_avx2_K(const uint8_t *row, int in, const float *x, int K) {
    const int nb = in / 256;
    const size_t bpb = (size_t)K * 64 + 2 * (size_t)K;
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256  one = _mm256_set1_ps(1.0f);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * bpb;
        const float   *xb  = x   + (size_t)b * 256;
        for (int k = 0; k < K; k++) {
            uint16_t dh; memcpy(&dh, blk + (size_t)K * 64 + (size_t)k * 2, 2);
            const __m256 d = _mm256_set1_ps(tqkp_fp16_to_fp32(dh));
            const uint8_t *qs = blk + (size_t)k * 64;
            __m256 s = _mm256_setzero_ps();
            for (int half = 0; half < 2; half++) {
                const __m256i v = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
                const float *xp = xb + half * 128;      /* positions half*128 + bp*32 + [0..31] */
                s = fma32(_mm256_and_si256(v, m3),                       xp +  0, s, one);
                s = fma32(_mm256_and_si256(_mm256_srli_epi16(v, 2), m3), xp + 32, s, one);
                s = fma32(_mm256_and_si256(_mm256_srli_epi16(v, 4), m3), xp + 64, s, one);
                s = fma32(_mm256_and_si256(_mm256_srli_epi16(v, 6), m3), xp + 96, s, one);
            }
            acc = _mm256_fmadd_ps(s, d, acc);
        }
    }
    return hsum8(acc);
}
/* (4) K2 g=256 f16 AVX2 — the FAIR vectorized baseline. */
static float g256k2_dot_avx2(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup; return g256_dot_avx2_K(row, in, x, 2);
}
/* (8) K3 g=256 f16 AVX2 — the production iso-quality format, vectorized the same way. */
static float g256k3_dot_avx2(const uint8_t *row, int in, const float *x, const uint16_t *dsup) {
    (void)dsup; return g256_dot_avx2_K(row, in, x, 3);
}
#else  /* no AVX2/FMA: fall back to scalar so the file still builds; gate is meaningless (WARN printed) */
static float g32f16_dot_avx2  (const uint8_t *r, int in, const float *x, const uint16_t *d) { return g32f16_dot_scalar  (r, in, x, d); }
static float g32q4k6_dot_avx2 (const uint8_t *r, int in, const float *x, const uint16_t *d) { return g32q4k6_dot_scalar (r, in, x, d); }
static float g256k2_dot_avx2  (const uint8_t *r, int in, const float *x, const uint16_t *d) { return g256k2_dot_scalar  (r, in, x, d); }
static float g256k3_dot_avx2  (const uint8_t *r, int in, const float *x, const uint16_t *d) { return g256k3_dot_scalar  (r, in, x, d); }
#endif

/* ---------------- timing harness ---------------- */
typedef float (*dotfn)(const uint8_t *, int, const float *, const uint16_t *);
static volatile double g_sink = 0.0;

/* one pass = compute the dot for `rows` rows once (M=1 decode over a `rows`-tall weight).
 * dsup/dstride: per-row super-scale array for q4k6 variants (NULL for f16 variants). */
static inline double one_pass(dotfn f, const uint8_t *W, size_t rb, const uint16_t *dsup,
                              int dstride, int rows, int in, const float *x, float *o) {
    const double t0 = now_s();
    if (dsup) {
        for (int r = 0; r < rows; r++)
            o[r] = f(W + (size_t)r * rb, in, x, dsup + (size_t)r * dstride);
    } else {
        for (int r = 0; r < rows; r++)
            o[r] = f(W + (size_t)r * rb, in, x, NULL);
    }
    return now_s() - t0;
}

static int cmp_d(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* returns MEDIAN seconds-per-pass over `reps` measurements; auto-calibrates inner passes to >=30 ms
 * so short (hot-cache) passes are measured above timer noise. */
static double bench(dotfn f, const uint8_t *W, size_t rb, const uint16_t *dsup, int dstride,
                    int rows, int in, const float *x, float *o, int reps) {
    int inner = 1;
    for (;;) {
        double t = 0.0;
        for (int i = 0; i < inner; i++) t += one_pass(f, W, rb, dsup, dstride, rows, in, x, o);
        if (t >= 0.030 || inner >= (1 << 22)) break;
        inner <<= 1;
    }
    double *tm = (double *)malloc((size_t)reps * sizeof(double));
    for (int rep = 0; rep < reps; rep++) {
        double t = 0.0;
        for (int i = 0; i < inner; i++) t += one_pass(f, W, rb, dsup, dstride, rows, in, x, o);
        tm[rep] = t / inner;
        double sk = 0.0; for (int r = 0; r < rows; r++) sk += o[r];   /* defeat DCE (outside timing) */
        g_sink += sk;
    }
    qsort(tm, reps, sizeof(double), cmp_d);
    const double med = tm[reps / 2];
    free(tm);
    return med;
}

/* per-variant report: prints us/row-dot, GB/s (memory), Gelem/s (useful work); returns Gelem/s. */
static double report(const char *regime, const char *variant, double spp /*sec/pass*/,
                     int rows, int in, size_t rb) {
    const double us_per_rowdot = spp / rows * 1e6;
    const double gbps    = (double)rows * rb / spp / 1e9;
    const double gelemps = (double)rows * in / spp / 1e9;
    printf("RESULT %s_%s_us_per_rowdot=%.4f  %s_%s_GBps=%.3f  %s_%s_Gelemps=%.4f\n",
           regime, variant, us_per_rowdot, regime, variant, gbps, regime, variant, gelemps);
    return gelemps;
}

int main(int argc, char **argv) {
    const int in        = argc > 1 ? atoi(argv[1]) : 1536;
    const int stream_mb = argc > 2 ? atoi(argv[2]) : 256;
    const int hot_rows  = argc > 3 ? atoi(argv[3]) : 64;
    const int reps      = argc > 4 ? atoi(argv[4]) : 9;

    if (in % 256 != 0) { fprintf(stderr, "in=%d must be a multiple of 256 (g=256 super-block)\n", in); return 2; }
    if (!HAVE_AVX2) printf("RESULT WARN=no_avx2  (built without AVX2/FMA; AVX2 paths == scalar, gate meaningless)\n");

    const int nb256 = in / 256, nb32 = in / 32;
    const size_t rb256   = (size_t)nb256 * 132;   /* K2 g256 f16 : 2*64 + 4  */
    const size_t rb32f   = (size_t)nb32  * 20;    /* K2 g32  f16 : 2*8  + 4  */
    const size_t rb32q   = (size_t)nb32  * 18;    /* K2 g32  q4k6: 2*8  + 2  */
    const size_t rb256k3 = (size_t)nb256 * 198;   /* K3 g256 f16 : 3*64 + 6  */
    const double bpe256   = (double)rb256   / in;   /* 0.515625 */
    const double bpe32f   = (double)rb32f   / in;   /* 0.625    */
    const double bpe32q   = (double)rb32q   / in;   /* 0.5625 (block only; +2*2 B/row super-scales) */
    const double bpe256k3 = (double)rb256k3 / in;   /* 0.773438 */
    const double ceil_f16  = bpe256   / bpe32f;     /* 0.825 : g32-f16 vs g256-f16 (below gate)      */
    const double ceil_q4k6 = bpe256   / bpe32q;     /* 0.9167: q4k6 vs g256-f16 (the corrected gate) */
    const double ceil_ship = bpe256k3 / bpe32q;     /* 1.375 : q4k6 vs K3-g256 (the ship number)     */
    /* real-GGUF accounting: per-SUPER-BLOCK d (Q4_K-style, byte-aligned 7-bit sub-scales):
     * 2*64 + 2*8 + 2*2 = 148 B/256 elem. Our per-row side array streams slightly fewer bytes. */
    const double bpe32q_gguf = 148.0 / 256.0;       /* 0.578125 */

    /* streaming buffers sized so the SMALLEST format (q4k6) exceeds L3 (bump stream_mb on big-L3) */
    long stream_rows = (long)stream_mb * 1024 * 1024 / (long)rb32q;
    if (stream_rows < hot_rows) stream_rows = hot_rows;
    const int rows = (int)stream_rows;

    printf("RESULT shape in=%d hot_rows=%d stream_rows=%d reps=%d avx2=%d\n",
           in, hot_rows, rows, reps, HAVE_AVX2);
    printf("RESULT bytes_per_elem_g256=%.6f  bytes_per_elem_g32f16=%.6f  bytes_per_elem_g32q4k6=%.6f  bytes_per_elem_k3g256=%.6f\n",
           bpe256, bpe32f, bpe32q, bpe256k3);
    printf("RESULT q4k6_bpw_block=%.4f  (dense 7-bit scale packing = 4.4375 bpw; real per-super-block GGUF = %.4f bpw)\n",
           bpe32q * 8.0, bpe32q_gguf * 8.0);
    printf("RESULT g32_byte_ratio_ceiling=%.4f  q4k6_byte_ratio_ceiling=%.4f  ship_byte_ratio_ceiling=%.4f\n",
           ceil_f16, ceil_q4k6, ceil_ship);
    printf("RESULT q4k6_real_gguf_bpe_estimate=%.6f  q4k6_real_gguf_gate_ceiling=%.4f  q4k6_real_gguf_ship_ceiling=%.4f\n",
           bpe32q_gguf, bpe256 / bpe32q_gguf, bpe256k3 / bpe32q_gguf);
    printf("RESULT streaming_footprint_MB g256=%.1f g32f16=%.1f g32q4k6=%.1f k3g256=%.1f  (each must exceed L3 to stream)\n",
           (double)rows * rb256 / 1048576.0,   (double)rows * rb32f   / 1048576.0,
           (double)rows * rb32q / 1048576.0,   (double)rows * rb256k3 / 1048576.0);

    uint8_t  *W256 = (uint8_t *)malloc((size_t)rows * rb256);
    uint8_t  *W32f = (uint8_t *)malloc((size_t)rows * rb32f);
    uint8_t  *W32q = (uint8_t *)malloc((size_t)rows * rb32q);
    uint8_t  *W3   = (uint8_t *)malloc((size_t)rows * rb256k3);
    uint16_t *dsup = (uint16_t *)malloc((size_t)rows * 2 * sizeof(uint16_t));
    float    *x    = (float    *)malloc((size_t)in * sizeof(float));
    float    *o    = (float    *)malloc((size_t)rows * sizeof(float));
    int8_t   *trit = (int8_t   *)malloc((size_t)in);
    if (!W256 || !W32f || !W32q || !W3 || !dsup || !x || !o || !trit) {
        fprintf(stderr, "alloc failed (four formats live at once, ~%.0f MB total); lower stream_mb\n",
                ((double)rows * (rb256 + rb32f + rb32q + rb256k3)) / 1048576.0);
        return 3;
    }
    memset(W256, 0, (size_t)rows * rb256);   /* zero so pack_* can OR bits in */
    memset(W32f, 0, (size_t)rows * rb32f);
    memset(W32q, 0, (size_t)rows * rb32q);
    memset(W3,   0, (size_t)rows * rb256k3);

    for (int i = 0; i < in; i++) x[i] = (float)((int)(xr() % 2000) - 1000) / 1000.0f;   /* [-1,1] */

    /* K2 family: generate the SAME logical weight in all three layouts. Scale is CONSTANT across
     * blocks within a (row,plane) — the only way g=256 and g=32 (different block groupings) can
     * decode the identical W, so the cross-format equality gate is real. It does NOT cheat timing:
     * scale bytes/halves are re-loaded and re-decoded per block (values live in memory, not
     * hoistable by the compiler), and the data-dependent zero-trit branch distribution of the
     * scalar paths is preserved (random trits). Scale VARIES across rows/planes. */
    for (int r = 0; r < rows; r++) {
        uint8_t *r256 = W256 + (size_t)r * rb256;
        uint8_t *r32f = W32f + (size_t)r * rb32f;
        uint8_t *r32q = W32q + (size_t)r * rb32q;
        for (int k = 0; k < 2; k++) {
            const sc_t sc = gen_scale();
            dsup[(size_t)r * 2 + k] = sc.dsup16;
            for (int p = 0; p < in; p++) trit[p] = (int8_t)((int)(xr() % 3) - 1);   /* {-1,0,1} */
            for (int b = 0; b < nb256; b++) {
                uint8_t *blk = r256 + (size_t)b * 132;
                pack_g256(blk + k * 64, trit + b * 256);
                memcpy(blk + 128 + k * 2, &sc.f16, 2);
            }
            for (int b = 0; b < nb32; b++) {
                uint8_t *blkf = r32f + (size_t)b * 20;
                uint8_t *blkq = r32q + (size_t)b * 18;
                pack_g32(blkf + k * 8, trit + b * 32);
                pack_g32(blkq + k * 8, trit + b * 32);
                memcpy(blkf + 16 + k * 2, &sc.f16, 2);
                blkq[16 + k] = sc.qbyte;
            }
        }
    }

    /* K3 weight (independent buffer; correctness is scalar-vs-AVX2 on the SAME bytes, so no
     * cross-format constraint — scales vary per block here, the realistic case). */
    for (int r = 0; r < rows; r++) {
        uint8_t *rr = W3 + (size_t)r * rb256k3;
        for (int k = 0; k < 3; k++) {
            for (int p = 0; p < in; p++) trit[p] = (int8_t)((int)(xr() % 3) - 1);
            for (int b = 0; b < nb256; b++) {
                uint8_t *blk = rr + (size_t)b * 198;
                pack_g256(blk + k * 64, trit + b * 256);
                const sc_t sc = gen_scale();
                memcpy(blk + 192 + k * 2, &sc.f16, 2);
            }
        }
    }

    /* ---- CORRECTNESS FIRST. K2 family vs the g256 scalar reference (identical W by construction;
     * scales exactly representable in BOTH formats, so any excess diff = unpack/layout bug, not
     * scale re-quantization — q4k6 SQNR is out of scope here, it was measured in R2). K3 AVX2 vs
     * the tqkp scalar K=3 reference. Tolerance is loose only for summation-order differences. ---- */
    const int nchk = rows < 256 ? rows : 256;
    double mref2 = 0.0, mref3 = 0.0;
    double d_g256v = 0.0, d_g32fs = 0.0, d_g32fv = 0.0, d_g32qs = 0.0, d_g32qv = 0.0, d_k3v = 0.0;
    for (int r = 0; r < nchk; r++) {
        const uint16_t *ds = dsup + (size_t)r * 2;
        const float ref2 = g256k2_dot_scalar(W256 + (size_t)r * rb256,   in, x, NULL);
        const float ref3 = g256k3_dot_scalar(W3   + (size_t)r * rb256k3, in, x, NULL);
        if (fabs((double)ref2) > mref2) mref2 = fabs((double)ref2);
        if (fabs((double)ref3) > mref3) mref3 = fabs((double)ref3);
        double e;
        e = fabs((double)g256k2_dot_avx2  (W256 + (size_t)r * rb256, in, x, NULL) - (double)ref2); if (e > d_g256v) d_g256v = e;
        e = fabs((double)g32f16_dot_scalar(W32f + (size_t)r * rb32f, in, x, NULL) - (double)ref2); if (e > d_g32fs) d_g32fs = e;
        e = fabs((double)g32f16_dot_avx2  (W32f + (size_t)r * rb32f, in, x, NULL) - (double)ref2); if (e > d_g32fv) d_g32fv = e;
        e = fabs((double)g32q4k6_dot_scalar(W32q + (size_t)r * rb32q, in, x, ds)  - (double)ref2); if (e > d_g32qs) d_g32qs = e;
        e = fabs((double)g32q4k6_dot_avx2 (W32q + (size_t)r * rb32q, in, x, ds)  - (double)ref2); if (e > d_g32qv) d_g32qv = e;
        e = fabs((double)g256k3_dot_avx2  (W3 + (size_t)r * rb256k3, in, x, NULL) - (double)ref3); if (e > d_k3v)  d_k3v  = e;
    }
    const double n2 = mref2 + 1e-30, n3 = mref3 + 1e-30;
    const double rel_g256v = d_g256v / n2, rel_g32fs = d_g32fs / n2, rel_g32fv = d_g32fv / n2;
    const double rel_g32qs = d_g32qs / n2, rel_g32qv = d_g32qv / n2, rel_k3v   = d_k3v   / n3;
    const double tol = 5e-3;   /* loose: different summation groupings/orders over up to `in` terms */
    printf("RESULT correctness_maxreldiff_g256avx2=%.3e  correctness_maxreldiff_g32f16scalar=%.3e  correctness_maxreldiff_g32f16avx2=%.3e\n",
           rel_g256v, rel_g32fs, rel_g32fv);
    printf("RESULT correctness_maxreldiff_g32q4k6scalar=%.3e  correctness_maxreldiff_g32q4k6avx2=%.3e  correctness_maxreldiff_k3g256avx2=%.3e\n",
           rel_g32qs, rel_g32qv, rel_k3v);
    const int ok = (rel_g256v < tol) && (rel_g32fs < tol) && (rel_g32fv < tol) &&
                   (rel_g32qs < tol) && (rel_g32qv < tol) && (rel_k3v < tol);
    printf("RESULT CORRECTNESS=%s\n", ok ? "PASS" : "FAIL");
    if (!ok) { printf("RESULT ABORT=correctness_failed  (numbers below would be meaningless)\n");
               free(W256); free(W32f); free(W32q); free(W3); free(dsup); free(x); free(o); free(trit);
               return 1; }

    /* ---- HOT CACHE (compute-bound: first hot_rows fit in L1/L2, reused across inner passes) ---- */
    const double H_g256s = report("hot", "g256_scalar",    bench(g256k2_dot_scalar, W256, rb256,   NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb256);
    const double H_g256v = report("hot", "g256_avx2",      bench(g256k2_dot_avx2,   W256, rb256,   NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb256);
    const double H_g32fs = report("hot", "g32_scalar",     bench(g32f16_dot_scalar, W32f, rb32f,   NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb32f);
    const double H_g32fv = report("hot", "g32_avx2",       bench(g32f16_dot_avx2,   W32f, rb32f,   NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb32f);
    const double H_g32qv = report("hot", "g32q4k6_avx2",   bench(g32q4k6_dot_avx2,  W32q, rb32q,   dsup, 2, hot_rows, in, x, o, reps), hot_rows, in, rb32q);
    const double H_g32qs = report("hot", "g32q4k6_scalar", bench(g32q4k6_dot_scalar,W32q, rb32q,   dsup, 2, hot_rows, in, x, o, reps), hot_rows, in, rb32q);
    const double H_k3s   = report("hot", "k3g256_scalar",  bench(g256k3_dot_scalar, W3,   rb256k3, NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb256k3);
    const double H_k3v   = report("hot", "k3g256_avx2",    bench(g256k3_dot_avx2,   W3,   rb256k3, NULL, 0, hot_rows, in, x, o, reps), hot_rows, in, rb256k3);
    (void)H_g32qs; (void)H_k3s;   /* printed for context; ratios below use the vectorized pair */

    /* ---- STREAMING (bandwidth-bound: weights >> L3, re-read from RAM every pass = decode M=1) ---- */
    const double S_g256s = report("stream", "g256_scalar",    bench(g256k2_dot_scalar, W256, rb256,   NULL, 0, rows, in, x, o, reps), rows, in, rb256);
    const double S_g256v = report("stream", "g256_avx2",      bench(g256k2_dot_avx2,   W256, rb256,   NULL, 0, rows, in, x, o, reps), rows, in, rb256);
    const double S_g32fs = report("stream", "g32_scalar",     bench(g32f16_dot_scalar, W32f, rb32f,   NULL, 0, rows, in, x, o, reps), rows, in, rb32f);
    const double S_g32fv = report("stream", "g32_avx2",       bench(g32f16_dot_avx2,   W32f, rb32f,   NULL, 0, rows, in, x, o, reps), rows, in, rb32f);
    const double S_g32qv = report("stream", "g32q4k6_avx2",   bench(g32q4k6_dot_avx2,  W32q, rb32q,   dsup, 2, rows, in, x, o, reps), rows, in, rb32q);
    const double S_g32qs = report("stream", "g32q4k6_scalar", bench(g32q4k6_dot_scalar,W32q, rb32q,   dsup, 2, rows, in, x, o, reps), rows, in, rb32q);
    const double S_k3s   = report("stream", "k3g256_scalar",  bench(g256k3_dot_scalar, W3,   rb256k3, NULL, 0, rows, in, x, o, reps), rows, in, rb256k3);
    const double S_k3v   = report("stream", "k3g256_avx2",    bench(g256k3_dot_avx2,   W3,   rb256k3, NULL, 0, rows, in, x, o, reps), rows, in, rb256k3);
    (void)S_g32qs; (void)S_k3s;

    /* ---- ratios & verdicts (throughput = useful Gelem/s; same element count within a regime) ---- */
    const double pen_hot    = H_g32fs / H_g256s;   /* g32f16_scalar / g256_scalar (the reported ~0.776) */
    const double pen_stream = S_g32fs / S_g256s;
    const double f16g_hot    = H_g32fv / H_g256s;  /* legacy f16 gate: vs SCALAR g256 (handicapped base) */
    const double f16g_stream = S_g32fv / S_g256s;
    const double f16f_hot    = H_g32fv / H_g256v;  /* legacy f16 fair: vs AVX2 g256 (bytes only, ~0.825) */
    const double f16f_stream = S_g32fv / S_g256v;
    const double q_hot    = H_g32qv / H_g256v;     /* corrected gate: q4k6 vs vectorized g256-K2 */
    const double q_stream = S_g32qv / S_g256v;
    const double ship_hot    = H_g32qv / H_k3v;    /* the business number: q4k6 vs K3-g256 iso-quality */
    const double ship_stream = S_g32qv / S_k3v;
    const double gate_ratio  = q_stream;           /* production decode is streaming */

    printf("RESULT g32_scalar_over_g256_hot=%.4f  g32_scalar_over_g256_stream=%.4f\n", pen_hot, pen_stream);
    printf("RESULT F16_GATE_RATIO_hot=%.4f  F16_GATE_RATIO_stream=%.4f  (g32f16_avx2 / g256_SCALAR — legacy framing, context only)\n",
           f16g_hot, f16g_stream);
    printf("RESULT F16_FAIR_RATIO_hot=%.4f  F16_FAIR_RATIO_stream=%.4f  (g32f16_avx2 / g256_AVX2 = bytes-only; ceiling %.3f < %.2f => f16 g-fine can never pass)\n",
           f16f_hot, f16f_stream, ceil_f16, GATE);
    printf("RESULT Q4K6_RATIO_hot=%.4f  Q4K6_RATIO_stream=%.4f  (g32q4k6_avx2 / g256_AVX2; byte ceiling %.4f)\n",
           q_hot, q_stream, ceil_q4k6);
    printf("RESULT SHIP_RATIO_hot=%.4f  SHIP_RATIO_stream=%.4f  (g32q4k6_avx2 / k3g256_avx2; byte ceiling %.4f; plan predicted ~1.25x net)\n",
           ship_hot, ship_stream, ceil_ship);
    printf("RESULT GATE_RATIO=%.4f\n", gate_ratio);
    printf("RESULT GATE_VERDICT=%s  (PASS iff Q4K6_RATIO_stream >= %.2f)\n", gate_ratio >= GATE ? "PASS" : "FAIL", GATE);
    printf("RESULT SHIP_RATIO=%.4f\n", ship_stream);
    if (ceil_f16 < GATE)
        printf("RESULT NOTE=f16_byte_ceiling_below_gate  (g32-f16 capped at %.3fx of g256 by BYTES alone < %.2f; "
               "kept for context — it is the q4k6 scale format, not loop vectorization, that makes the gate attainable)\n",
               ceil_f16, GATE);
    printf("RESULT NOTE=q4k6_byte_ceiling=%.4f_%s_gate  (real per-super-block GGUF accounting: %.4f)\n",
           ceil_q4k6, ceil_q4k6 >= GATE ? "above" : "below", bpe256 / bpe32q_gguf);

    free(W256); free(W32f); free(W32q); free(W3); free(dsup); free(x); free(o); free(trit);
    return 0;
}
