/* tq3p_lut.h — T-MAC-style lookup-table kernel for TQ{K}P weights, CPU, AVX2.
 *
 * EXPERIMENTAL fast path, gated behind the maddubs kernel (tqkp.h / the ggml TQ{K}P vec_dot).
 * It is selected only when a `can_mul_mat`-style predicate holds AND the build/runtime flag is
 * on; otherwise the existing maddubs path runs unchanged. Standalone core (no ggml dependency),
 * validated bit-for-bit against maddubs before integration.
 *
 * Why a LUT beats maddubs here (measured): the dot of a ternary plane with the
 * activation is decomposed via a 16-entry table of activation partial-sums, indexed by 4 weights
 * at a time (a 4-bit index). pshufb does 32 table lookups/instr, VECTORIZED OVER OUTPUT ROWS, so
 * the per-row horizontal reduction (and the pdep unpack) that maddubs pays are eliminated. The
 * table depends only on the activation, so it is built once and reused over all OUT*K row-planes.
 *
 * Ternary -> 2 binary bit-planes: a trit in {-1,0,+1} is split into pos (==+1) and neg (==-1)
 * 4-bit indices, PACKED into one byte (pos | neg<<4) so the index stream has the SAME density as
 * the maddubs 2-bit weight (2 bits/weight/plane) — essential for multi-thread (else 2x memory
 * traffic erases the win).
 *
 * PRECISION: the per-tile LUT is quantized to int8 with one global scale -> a small (~1%) error
 * on top of the A8 activation quant (measured; the maddubs path is exact in A8). This is the
 * documented T-MAC/bitnet.cpp table-quantization tradeoff and MUST be validated end-to-end (PPL)
 * before adoption. Accumulation is int16 (fits within a 256-input block: |partial|<=508,
 * tiles*planes per block ~128 -> < 32767).
 */
#ifndef SASORI_TQ3P_LUT_H
#define SASORI_TQ3P_LUT_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

#define TQ3P_LUT_G   256   /* block size along the in-dim (matches TQ3P) */
#define TQ3P_LUT_GL  4     /* inputs per LUT tile -> 16-entry table (pshufb) */

/* Pre-processed weight: packed pos|neg indices, layout [k][block][tile][row] (row contiguous). */
typedef struct {
    int K, out, in, nb, tpb;   /* nb = in/G ; tpb = G/GL */
    uint8_t *idx;              /* size K*nb*tpb*out : low nibble=pos, high nibble=neg */
} tq3p_lut_weight;

static inline size_t tq3p_lut_idx_size(int K, int out, int in) {
    return (size_t)K * (in / TQ3P_LUT_G) * (TQ3P_LUT_G / TQ3P_LUT_GL) * out;
}

/* Offline: pack K ternary planes (trit[k][r][j] in {-1,0,+1}) into the LUT index layout.
 * Caller owns `w->idx` (size tq3p_lut_idx_size). Done once per weight, not per token. */
static inline void tq3p_lut_pack(const int8_t *const trit[/*K*/], int K, int out, int in,
                                 tq3p_lut_weight *w) {
    const int G = TQ3P_LUT_G, GL = TQ3P_LUT_GL, nb = in / G, tpb = G / GL;
    w->K = K; w->out = out; w->in = in; w->nb = nb; w->tpb = tpb;
    for (int k = 0; k < K; k++)
        for (int b = 0; b < nb; b++)
            for (int tl = 0; tl < tpb; tl++) {
                uint8_t *dst = w->idx + (((size_t)k * nb + b) * tpb + tl) * out;
                for (int r = 0; r < out; r++) {
                    int pos = 0, neg = 0;
                    const int8_t *row = trit[k] + (size_t)r * in + b * G + tl * GL;
                    for (int i = 0; i < GL; i++) {
                        if (row[i] == 1) pos |= (1 << i);
                        else if (row[i] == -1) neg |= (1 << i);
                    }
                    dst[r] = (uint8_t)(pos | (neg << 4));
                }
            }
}

/* Per mul_mat call: build the int8 activation LUT (16 entries/tile) + its global scale.
 * `xq` is the Q8 activation (in int8 elements). `lut` has in/GL*16 bytes. Returns the scale. */
static inline float tq3p_lut_build_table(const int8_t *xq, int in, int8_t *lut) {
    const int GL = TQ3P_LUT_GL, nt = in / GL;
    int gmax = 1;
    for (int t = 0; t < nt; t++)
        for (int c = 0; c < 16; c++) {
            int s = 0;
            for (int i = 0; i < GL; i++) if (c & (1 << i)) s += xq[t * GL + i];
            if (s < 0) s = -s; if (s > gmax) gmax = s;
        }
    const float lscale = gmax / 127.0f;
    for (int t = 0; t < nt; t++)
        for (int c = 0; c < 16; c++) {
            int s = 0;
            for (int i = 0; i < GL; i++) if (c & (1 << i)) s += xq[t * GL + i];
            int q = (int)lrintf(s / lscale);
            lut[(size_t)t * 16 + c] = (int8_t)(q > 127 ? 127 : q < -128 ? -128 : q);
        }
    return lscale;
}

/* Compute one matvec: y[out] = sum_k sum_block alpha[k][r][block] * xscale * lscale * (W_k . x_lut).
 * `alpha` is row-major [K][out][nb] (per-(row,block) plane scale, as in TQ3P). Single-threaded
 * core; the caller (or ggml task scheduler) parallelizes over the (k,block) work-items — the
 * accumulator is per-call private, so it is embarrassingly parallel over output-row tiles. */
static inline void tq3p_lut_matvec(const tq3p_lut_weight *w, const int8_t *lut, float lscale,
                                   float xscale, const float *alpha, float *y) {
    const int K = w->K, out = w->out, nb = w->nb, tpb = w->tpb, GL = TQ3P_LUT_GL;
    int16_t *acc = (int16_t *)malloc((size_t)out * sizeof(int16_t));
    for (int r = 0; r < out; r++) y[r] = 0.0f;
    const __m256i LOW = _mm256_set1_epi8(0x0F);
    for (int k = 0; k < K; k++)
        for (int b = 0; b < nb; b++) {
            memset(acc, 0, (size_t)out * sizeof(int16_t));
            for (int tl = 0; tl < tpb; tl++) {
                int tile = b * tpb + tl;
                __m256i LUTv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + (size_t)tile * 16)));
                const uint8_t *ix = w->idx + (((size_t)k * nb + b) * tpb + tl) * out;
                for (int rg = 0; rg < out; rg += 32) {           /* contiguous row scan */
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(ix + rg));
                    __m256i vp = _mm256_and_si256(raw, LOW);
                    __m256i vn = _mm256_and_si256(_mm256_srli_epi16(raw, 4), LOW);
                    __m256i p = _mm256_shuffle_epi8(LUTv, vp), n = _mm256_shuffle_epi8(LUTv, vn);
                    __m256i p0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p));
                    __m256i p1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p, 1));
                    __m256i n0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(n));
                    __m256i n1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(n, 1));
                    __m256i *A0 = (__m256i *)(acc + rg), *A1 = (__m256i *)(acc + rg + 16);
                    _mm256_storeu_si256(A0, _mm256_add_epi16(_mm256_loadu_si256(A0), _mm256_sub_epi16(p0, n0)));
                    _mm256_storeu_si256(A1, _mm256_add_epi16(_mm256_loadu_si256(A1), _mm256_sub_epi16(p1, n1)));
                }
            }
            const float *al = alpha + ((size_t)k * out) * nb + b;   /* alpha[k][r][b], stride nb over r */
            for (int r = 0; r < out; r++) y[r] += al[(size_t)r * nb] * xscale * lscale * acc[r];
        }
    free(acc);
}

/* Multi-thread variant: each caller (thread `ith` of `nth`) computes a disjoint range of output
 * rows (chunks of 32, so pshufb stays aligned). The accumulator is per-thread; the output ranges
 * are disjoint, so there is no race. Requires out % 32 == 0. Used by the ggml mul_mat hook. */
static inline void tq3p_lut_matvec_range(const tq3p_lut_weight *w, const int8_t *lut, float lscale,
                                         float xscale, const float *alpha, float *y, int ith, int nth) {
    const int K = w->K, out = w->out, nb = w->nb, tpb = w->tpb;
    const int nchunks = out / 32;
    const int per = (nchunks + nth - 1) / nth;
    int c0 = ith * per, c1 = (ith + 1) * per; if (c1 > nchunks) c1 = nchunks;
    const int r0 = c0 * 32, r1 = c1 * 32;
    if (r0 >= r1) return;
    const int rn = r1 - r0;
    int16_t *acc = (int16_t *)malloc((size_t)rn * sizeof(int16_t));
    for (int r = r0; r < r1; r++) y[r] = 0.0f;
    const __m256i LOW = _mm256_set1_epi8(0x0F);
    for (int k = 0; k < K; k++)
        for (int b = 0; b < nb; b++) {
            memset(acc, 0, (size_t)rn * sizeof(int16_t));
            for (int tl = 0; tl < tpb; tl++) {
                int tile = b * tpb + tl;
                __m256i LUTv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lut + (size_t)tile * 16)));
                const uint8_t *ix = w->idx + (((size_t)k * nb + b) * tpb + tl) * out;
                for (int rg = r0; rg < r1; rg += 32) {
                    __m256i raw = _mm256_loadu_si256((const __m256i *)(ix + rg));
                    __m256i vp = _mm256_and_si256(raw, LOW);
                    __m256i vn = _mm256_and_si256(_mm256_srli_epi16(raw, 4), LOW);
                    __m256i p = _mm256_shuffle_epi8(LUTv, vp), n = _mm256_shuffle_epi8(LUTv, vn);
                    __m256i p0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p));
                    __m256i p1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p, 1));
                    __m256i n0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(n));
                    __m256i n1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(n, 1));
                    int16_t *a = acc + (rg - r0);
                    __m256i *A0 = (__m256i *)a, *A1 = (__m256i *)(a + 16);
                    _mm256_storeu_si256(A0, _mm256_add_epi16(_mm256_loadu_si256(A0), _mm256_sub_epi16(p0, n0)));
                    _mm256_storeu_si256(A1, _mm256_add_epi16(_mm256_loadu_si256(A1), _mm256_sub_epi16(p1, n1)));
                }
            }
            const float *al = alpha + ((size_t)k * out) * nb + b;
            for (int r = r0; r < r1; r++) y[r] += al[(size_t)r * nb] * xscale * lscale * acc[r - r0];
        }
    free(acc);
}

/* Batched PREFILL GEMM: Y[OUT][M] = W . X, X having M columns. The weight index for each tile is
 * loaded ONCE and reused across an M-column block of activation tables, so the weight memory traffic
 * is ~M/MB single-matvec reads while the compute is M-fold -> arithmetic intensity x M -> COMPUTE-
 * bound, where the LUT's edge over maddubs converts to a speedup (measured). This
 * is the opposite of single-stream decode (M=1), which is memory-bound on the shared TQ3P bytes and
 * where maddubs wins. Two layout choices make the inner m-loop stream instead of thrash:
 *   - tables are TILE-MAJOR, tables[(tile*M + m)*16] -> the MB tables of a tile are contiguous;
 *   - M is TILED in blocks of TQ3P_LUT_MB so the int16 accumulator (MB*32*2 B) stays L1-resident.
 * `tables` is tile-major [nt][M][16] (nt = nb*tpb). dst Y is contiguous [M][out]. Each thread owns
 * a disjoint range of 32-row output chunks. */
#define TQ3P_LUT_MB 128
static inline void tq3p_lut_matmat_range(const tq3p_lut_weight *w, const int8_t *tables, const float *LS,
                                         const float *XS, const float *alpha, float *Y, int M,
                                         int ith, int nth) {
    const int K = w->K, out = w->out, nb = w->nb, tpb = w->tpb; const int nt = nb * tpb;
    const int nchunks = out / 32, per = (nchunks + nth - 1) / nth;
    int c0 = ith * per, c1 = (ith + 1) * per; if (c1 > nchunks) c1 = nchunks;
    const int r0 = c0 * 32, r1 = c1 * 32; if (r0 >= r1) return;
    int16_t *acc = (int16_t *)malloc((size_t)TQ3P_LUT_MB * 32 * sizeof(int16_t));
    const __m256i LOW = _mm256_set1_epi8(0x0F);
    for (int mb = 0; mb < M; mb += TQ3P_LUT_MB) {
        const int mc = (M - mb < TQ3P_LUT_MB) ? (M - mb) : TQ3P_LUT_MB;
        for (int rg = r0; rg < r1; rg += 32) {
            for (int m = 0; m < mc; m++) for (int r = 0; r < 32; r++) Y[(size_t)(mb + m) * out + rg + r] = 0.0f;
            for (int k = 0; k < K; k++)
                for (int b = 0; b < nb; b++) {
                    memset(acc, 0, (size_t)mc * 32 * sizeof(int16_t));
                    for (int tl = 0; tl < tpb; tl++) {
                        int tile = b * tpb + tl;
                        const uint8_t *ix = w->idx + (((size_t)k * nb + b) * tpb + tl) * out;
                        __m256i raw = _mm256_loadu_si256((const __m256i *)(ix + rg));   /* weight read once */
                        __m256i vp = _mm256_and_si256(raw, LOW);
                        __m256i vn = _mm256_and_si256(_mm256_srli_epi16(raw, 4), LOW);
                        const int8_t *lbase = tables + ((size_t)tile * M + mb) * 16;    /* contiguous over m */
                        for (int m = 0; m < mc; m++) {
                            __m256i LUTv = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(lbase + (size_t)m * 16)));
                            __m256i p = _mm256_shuffle_epi8(LUTv, vp), n = _mm256_shuffle_epi8(LUTv, vn);
                            __m256i p0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p));
                            __m256i p1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p, 1));
                            __m256i n0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(n));
                            __m256i n1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(n, 1));
                            int16_t *a = acc + (size_t)m * 32; __m256i *A0 = (__m256i *)a, *A1 = (__m256i *)(a + 16);
                            _mm256_storeu_si256(A0, _mm256_add_epi16(_mm256_loadu_si256(A0), _mm256_sub_epi16(p0, n0)));
                            _mm256_storeu_si256(A1, _mm256_add_epi16(_mm256_loadu_si256(A1), _mm256_sub_epi16(p1, n1)));
                        }
                    }
                    const float *alk = alpha + ((size_t)k * out) * nb + b;
                    for (int m = 0; m < mc; m++) {
                        float sc = XS[mb + m] * LS[mb + m]; const int16_t *a = acc + (size_t)m * 32;
                        for (int r = 0; r < 32; r++) Y[(size_t)(mb + m) * out + rg + r] += alk[(size_t)(rg + r) * nb] * sc * a[r];
                    }
                }
        }
    }
    free(acc);
}

#endif /* SASORI_TQ3P_LUT_H */
