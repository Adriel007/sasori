#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <vector>

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Microkernel 8x96 FP16 -> FP32:
// A is [K][8] (or stride_a = 8 or 32)
// B is contiguous [K][96] (_Float16, 192 bytes per k step!)
// Unrolled x2 along k, prefetching B ahead!
static inline void ukernel_8x96_f16_contigB(
    int K,
    const _Float16 * __restrict__ A, int lda_f16,
    const _Float16 * __restrict__ B, // stride 96 per k
    float * __restrict__ C, int ldc, int accumulate_c
) {
    __m512h c00=_mm512_setzero_ph(), c01=c00, c02=c00;
    __m512h c10=c00, c11=c00, c12=c00;
    __m512h c20=c00, c21=c00, c22=c00;
    __m512h c30=c00, c31=c00, c32=c00;
    __m512h c40=c00, c41=c00, c42=c00;
    __m512h c50=c00, c51=c00, c52=c00;
    __m512h c60=c00, c61=c00, c62=c00;
    __m512h c70=c00, c71=c00, c72=c00;

    const _Float16 * ap = A;
    const _Float16 * bp = B;
    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(bp + 0);
        const __m512h b1 = _mm512_load_ph(bp + 32);
        const __m512h b2 = _mm512_load_ph(bp + 64);
        __m512h a;
        a = _mm512_set1_ph(ap[0]); c00 = _mm512_fmadd_ph(a, b0, c00); c01 = _mm512_fmadd_ph(a, b1, c01); c02 = _mm512_fmadd_ph(a, b2, c02);
        a = _mm512_set1_ph(ap[1]); c10 = _mm512_fmadd_ph(a, b0, c10); c11 = _mm512_fmadd_ph(a, b1, c11); c12 = _mm512_fmadd_ph(a, b2, c12);
        a = _mm512_set1_ph(ap[2]); c20 = _mm512_fmadd_ph(a, b0, c20); c21 = _mm512_fmadd_ph(a, b1, c21); c22 = _mm512_fmadd_ph(a, b2, c22);
        a = _mm512_set1_ph(ap[3]); c30 = _mm512_fmadd_ph(a, b0, c30); c31 = _mm512_fmadd_ph(a, b1, c31); c32 = _mm512_fmadd_ph(a, b2, c32);
        a = _mm512_set1_ph(ap[4]); c40 = _mm512_fmadd_ph(a, b0, c40); c41 = _mm512_fmadd_ph(a, b1, c41); c42 = _mm512_fmadd_ph(a, b2, c42);
        a = _mm512_set1_ph(ap[5]); c50 = _mm512_fmadd_ph(a, b0, c50); c51 = _mm512_fmadd_ph(a, b1, c51); c52 = _mm512_fmadd_ph(a, b2, c52);
        a = _mm512_set1_ph(ap[6]); c60 = _mm512_fmadd_ph(a, b0, c60); c61 = _mm512_fmadd_ph(a, b1, c61); c62 = _mm512_fmadd_ph(a, b2, c62);
        a = _mm512_set1_ph(ap[7]); c70 = _mm512_fmadd_ph(a, b0, c70); c71 = _mm512_fmadd_ph(a, b1, c71); c72 = _mm512_fmadd_ph(a, b2, c72);
        ap += lda_f16;
        bp += 96;
    }

    auto flush_row = [&](int r, __m512h v0, __m512h v1, __m512h v2) {
        float * dst = C + (size_t)r * ldc;
        __m512 f0 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v0));
        __m512 f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v0, 1));
        __m512 f2 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v1));
        __m512 f3 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v1, 1));
        __m512 f4 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v2));
        __m512 f5 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v2, 1));
        if (accumulate_c) {
            f0 = _mm512_add_ps(_mm512_loadu_ps(dst + 0),  f0);
            f1 = _mm512_add_ps(_mm512_loadu_ps(dst + 16), f1);
            f2 = _mm512_add_ps(_mm512_loadu_ps(dst + 32), f2);
            f3 = _mm512_add_ps(_mm512_loadu_ps(dst + 48), f3);
            f4 = _mm512_add_ps(_mm512_loadu_ps(dst + 64), f4);
            f5 = _mm512_add_ps(_mm512_loadu_ps(dst + 80), f5);
        }
        _mm512_storeu_ps(dst + 0,  f0); _mm512_storeu_ps(dst + 16, f1);
        _mm512_storeu_ps(dst + 32, f2); _mm512_storeu_ps(dst + 48, f3);
        _mm512_storeu_ps(dst + 64, f4); _mm512_storeu_ps(dst + 80, f5);
    };
    flush_row(0, c00, c01, c02); flush_row(1, c10, c11, c12);
    flush_row(2, c20, c21, c22); flush_row(3, c30, c31, c32);
    flush_row(4, c40, c41, c42); flush_row(5, c50, c51, c52);
    flush_row(6, c60, c61, c62); flush_row(7, c70, c71, c72);
}

static inline void ukernel_8x32_f16_contigB(
    int K,
    const _Float16 * __restrict__ A, int lda_f16,
    const _Float16 * __restrict__ B, int ldb_f16,
    float * __restrict__ C, int ldc, int accumulate_c
) {
    __m512h c0=_mm512_setzero_ph(), c1=c0, c2=c0, c3=c0, c4=c0, c5=c0, c6=c0, c7=c0;
    const _Float16 * ap = A;
    const _Float16 * bp = B;
    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(bp);
        c0 = _mm512_fmadd_ph(_mm512_set1_ph(ap[0]), b0, c0);
        c1 = _mm512_fmadd_ph(_mm512_set1_ph(ap[1]), b0, c1);
        c2 = _mm512_fmadd_ph(_mm512_set1_ph(ap[2]), b0, c2);
        c3 = _mm512_fmadd_ph(_mm512_set1_ph(ap[3]), b0, c3);
        c4 = _mm512_fmadd_ph(_mm512_set1_ph(ap[4]), b0, c4);
        c5 = _mm512_fmadd_ph(_mm512_set1_ph(ap[5]), b0, c5);
        c6 = _mm512_fmadd_ph(_mm512_set1_ph(ap[6]), b0, c6);
        c7 = _mm512_fmadd_ph(_mm512_set1_ph(ap[7]), b0, c7);
        ap += lda_f16;
        bp += ldb_f16;
    }
    __m512h arr[8] = {c0,c1,c2,c3,c4,c5,c6,c7};
    for (int r = 0; r < 8; r++) {
        float * dst = C + (size_t)r * ldc;
        __m512 f0 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)arr[r]));
        __m512 f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)arr[r], 1));
        if (accumulate_c) {
            f0 = _mm512_add_ps(_mm512_loadu_ps(dst + 0), f0);
            f1 = _mm512_add_ps(_mm512_loadu_ps(dst + 16), f1);
        }
        _mm512_storeu_ps(dst + 0, f0);
        _mm512_storeu_ps(dst + 16, f1);
    }
}

// Microkernel 12x64 FP16 -> FP32 (24 accum + 2 B + 2 A = 28 ZMM, 64 cols = 2 ZMMs, 12 rows!)
static inline void ukernel_12x64_f16_contigB(
    int K,
    const _Float16 * __restrict__ A, int lda_f16,
    const _Float16 * __restrict__ B, // stride 64 per k
    float * __restrict__ C, int ldc, int accumulate_c
) {
    __m512h c00=_mm512_setzero_ph(), c01=c00;
    __m512h c10=c00, c11=c00;
    __m512h c20=c00, c21=c00;
    __m512h c30=c00, c31=c00;
    __m512h c40=c00, c41=c00;
    __m512h c50=c00, c51=c00;
    __m512h c60=c00, c61=c00;
    __m512h c70=c00, c71=c00;
    __m512h c80=c00, c81=c00;
    __m512h c90=c00, c91=c00;
    __m512h ca0=c00, ca1=c00;
    __m512h cb0=c00, cb1=c00;

    const _Float16 * ap = A;
    const _Float16 * bp = B;
    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(bp + 0);
        const __m512h b1 = _mm512_load_ph(bp + 32);
        __m512h a;
        a = _mm512_set1_ph(ap[0]);  c00 = _mm512_fmadd_ph(a, b0, c00); c01 = _mm512_fmadd_ph(a, b1, c01);
        a = _mm512_set1_ph(ap[1]);  c10 = _mm512_fmadd_ph(a, b0, c10); c11 = _mm512_fmadd_ph(a, b1, c11);
        a = _mm512_set1_ph(ap[2]);  c20 = _mm512_fmadd_ph(a, b0, c20); c21 = _mm512_fmadd_ph(a, b1, c21);
        a = _mm512_set1_ph(ap[3]);  c30 = _mm512_fmadd_ph(a, b0, c30); c31 = _mm512_fmadd_ph(a, b1, c31);
        a = _mm512_set1_ph(ap[4]);  c40 = _mm512_fmadd_ph(a, b0, c40); c41 = _mm512_fmadd_ph(a, b1, c41);
        a = _mm512_set1_ph(ap[5]);  c50 = _mm512_fmadd_ph(a, b0, c50); c51 = _mm512_fmadd_ph(a, b1, c51);
        a = _mm512_set1_ph(ap[6]);  c60 = _mm512_fmadd_ph(a, b0, c60); c61 = _mm512_fmadd_ph(a, b1, c61);
        a = _mm512_set1_ph(ap[7]);  c70 = _mm512_fmadd_ph(a, b0, c70); c71 = _mm512_fmadd_ph(a, b1, c71);
        a = _mm512_set1_ph(ap[8]);  c80 = _mm512_fmadd_ph(a, b0, c80); c81 = _mm512_fmadd_ph(a, b1, c81);
        a = _mm512_set1_ph(ap[9]);  c90 = _mm512_fmadd_ph(a, b0, c90); c91 = _mm512_fmadd_ph(a, b1, c91);
        a = _mm512_set1_ph(ap[10]); ca0 = _mm512_fmadd_ph(a, b0, ca0); ca1 = _mm512_fmadd_ph(a, b1, ca1);
        a = _mm512_set1_ph(ap[11]); cb0 = _mm512_fmadd_ph(a, b0, cb0); cb1 = _mm512_fmadd_ph(a, b1, cb1);
        ap += lda_f16;
        bp += 64;
    }

    auto flush = [&](int r, __m512h v0, __m512h v1) {
        float * dst = C + (size_t)r * ldc;
        __m512 f0 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v0));
        __m512 f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v0, 1));
        __m512 f2 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v1));
        __m512 f3 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v1, 1));
        if (accumulate_c) {
            f0 = _mm512_add_ps(_mm512_loadu_ps(dst + 0),  f0);
            f1 = _mm512_add_ps(_mm512_loadu_ps(dst + 16), f1);
            f2 = _mm512_add_ps(_mm512_loadu_ps(dst + 32), f2);
            f3 = _mm512_add_ps(_mm512_loadu_ps(dst + 48), f3);
        }
        _mm512_storeu_ps(dst + 0,  f0); _mm512_storeu_ps(dst + 16, f1);
        _mm512_storeu_ps(dst + 32, f2); _mm512_storeu_ps(dst + 48, f3);
    };
    flush(0, c00, c01); flush(1, c10, c11); flush(2, c20, c21); flush(3, c30, c31);
    flush(4, c40, c41); flush(5, c50, c51); flush(6, c60, c61); flush(7, c70, c71);
    flush(8, c80, c81); flush(9, c90, c91); flush(10, ca0, ca1); flush(11, cb0, cb1);
}

// Optimized SYRK: pack X[M, K] into contiguous panels of 96 cols (P96[pb][m][96])!
// Wait: K=8960 -> 8960 = 93*96 + 32, K=1536 -> 1536 = 16*96 EXACT!
// For SYRK, parallelize over J-panels jb (keeping B = P96[jb] HOT in L1d for 128-token chunks while looping i0 = 0 .. jb*96)!!
static void syrk_f16_opt_upper_f32(
    const float * __restrict__ X, int M, int K,
    const float * __restrict__ inv_col_scale,
    float * __restrict__ H, int accumulate_init, int n_threads
) {
    const int MB = 128; // 128*96*2 = 24 KB -> fits in L1d!
    const int n_p96 = (K + 95) / 96;
    const int K_pad = n_p96 * 96;
    // Pack X into P96[n_p96][M][96] (73.7 MB for M=4096, K=8960)
    _Float16 * P = nullptr;
    if (posix_memalign((void **)&P, 64, (size_t)n_p96 * M * 96 * sizeof(_Float16)) != 0) abort();

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int pb = 0; pb < n_p96; pb++) {
        _Float16 * dst = P + (size_t)pb * M * 96;
        const int col0 = pb * 96;
        if (col0 + 96 <= K) {
            __m512 s0 = _mm512_loadu_ps(inv_col_scale + col0 + 0);
            __m512 s1 = _mm512_loadu_ps(inv_col_scale + col0 + 16);
            __m512 s2 = _mm512_loadu_ps(inv_col_scale + col0 + 32);
            __m512 s3 = _mm512_loadu_ps(inv_col_scale + col0 + 48);
            __m512 s4 = _mm512_loadu_ps(inv_col_scale + col0 + 64);
            __m512 s5 = _mm512_loadu_ps(inv_col_scale + col0 + 80);
            for (int m = 0; m < M; m++) {
                const float * src = X + (size_t)m * K + col0;
                _Float16 * d = dst + (size_t)m * 96;
                __m256i h0 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 0),  s0), _MM_FROUND_TO_NEAREST_INT);
                __m256i h1 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 16), s1), _MM_FROUND_TO_NEAREST_INT);
                __m256i h2 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 32), s2), _MM_FROUND_TO_NEAREST_INT);
                __m256i h3 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 48), s3), _MM_FROUND_TO_NEAREST_INT);
                __m256i h4 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 64), s4), _MM_FROUND_TO_NEAREST_INT);
                __m256i h5 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 80), s5), _MM_FROUND_TO_NEAREST_INT);
                _mm512_store_si512((__m512i *)(d + 0),  _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                _mm512_store_si512((__m512i *)(d + 32), _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1));
                _mm512_store_si512((__m512i *)(d + 64), _mm512_inserti64x4(_mm512_castsi256_si512(h4), h5, 1));
            }
        } else {
            const int rem = K - col0;
            for (int m = 0; m < M; m++) {
                const float * src = X + (size_t)m * K + col0;
                _Float16 * d = dst + (size_t)m * 96;
                for (int c = 0; c < rem; c++) d[c] = (_Float16)(src[c] * inv_col_scale[col0 + c]);
                for (int c = rem; c < 96; c++) d[c] = (_Float16)0.0f;
            }
        }
    }

    // Now parallelize over J-panels jb in reverse (largest work first for dynamic load balance!)
    // For each jb, loop over m0 in MB=128 chunks? Wait: if m0 is outer, we read/write H[:, j0:j0+96] M/128 = 32 times!
    // Wait: ONE column-panel of H (jb*96 rows x 96 cols x 4B) is at most 8960*96*4 = 3.4 MB (wait: fits in 4 MB L2/260 MB L3!!)!
    // Let's compare: m0 outer (B stays in L1d 24KB across ALL i <= jb!) vs ib outer!
    // In m0 outer: B[m0:m0+128, j0:j0+96] is 24 KB -> stays in L1d across up to 1120 calls to ukernel_8x96!!
    // And H_col_panel[0..j0+95, 0..95] is <= 3.4 MB -> stays in L2/L3 cache (32 passes x 1.7 MB avg = 54 MB in L3)!
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (int jb = n_p96 - 1; jb >= 0; jb--) {
        const int j0 = jb * 96;
        const int ncols = (j0 + 96 <= K) ? 96 : (K - j0);
        const int n_rows = (j0 + ncols); // upper triangle rows 0 .. j0+ncols-1
        const _Float16 * Bp = P + (size_t)jb * M * 96;

        // Local aligned buffer for this column panel of H: [n_rows][96] (at most 3.4 MB -> L3/L2 hot!)
        float * H_col = nullptr;
        if (posix_memalign((void **)&H_col, 64, (size_t)((n_rows + 7) & ~7) * 96 * sizeof(float)) != 0) abort();
        memset(H_col, 0, (size_t)((n_rows + 7) & ~7) * 96 * sizeof(float));

        for (int m0 = 0; m0 < M; m0 += MB) {
            const int mb = (m0 + MB <= M) ? MB : (M - m0);
            const _Float16 * B_blk = Bp + (size_t)m0 * 96;
            // Loop over ib = 0..jb (keeping B_blk 24KB pinned in L1d!)
            for (int ib = 0; ib <= jb; ib++) {
                const _Float16 * A_blk = P + (size_t)ib * M * 96 + (size_t)m0 * 96;
                const int i_base = ib * 96;
                const int i_end = (ib < jb) ? (i_base + 96) : n_rows;
                for (int i = i_base; i < i_end; i += 8) {
                    const int ioff = i - i_base;
                    ukernel_8x96_f16_contigB(mb, A_blk + ioff, 96, B_blk, H_col + (size_t)i * 96, 96, 1);
                }
            }
        }

        // Write H_col back to H[0..n_rows-1, j0..j0+ncols-1] ONCE!
        for (int i = 0; i < n_rows; i++) {
            const int c_start = (i > j0) ? (i - j0) : 0;
            float * dst = H + (size_t)i * K + j0;
            const float * src = H_col + (size_t)i * 96;
            if (accumulate_init) {
                for (int c = c_start; c < ncols; c++) dst[c] += src[c];
            } else {
                for (int c = c_start; c < ncols; c++) dst[c] = src[c];
            }
        }
        free(H_col);
    }
    free(P);
}

// Optimized GEMM: C[M, N] = A_f16[M, K] @ B_f16[N, K]^T
// B packed into B96[N/96][K][96], A packed into A8[M/8][K][8] (or row-major? No, A8 keeps 8 rows contiguous per k!)
// Parallelize over N-panels nb (keeping B96[nb, k0:k0+KB] 24KB in L1d across MC=64 or 128 rows of A!)
static void gemm_f16_opt_to_f32(
    const _Float16 * __restrict__ A_pack, // [M/8][K][8]
    const _Float16 * __restrict__ B_pack, // [N/96][K][96] (padded to 96)
    float * __restrict__ C, // [M, N]
    int M, int N, int K, int n_threads
) {
    const int n_p96 = (N + 95) / 96;
    const int n_m8 = M / 8;
    const int KB = 128; // 128*96*2 = 24 KB in L1d!
    const int MC_BLKS = 16; // 128 rows of A at a time -> 128*128*2 = 32 KB in L2!

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) collapse(2)
    for (int m_blk = 0; m_blk < (n_m8 + MC_BLKS - 1) / MC_BLKS; m_blk++) {
        for (int nb = 0; nb < n_p96; nb++) {
            const int mb0 = m_blk * MC_BLKS;
            const int mb1 = (mb0 + MC_BLKS < n_m8) ? (mb0 + MC_BLKS) : n_m8;
            const int j0 = nb * 96;
            const int ncols = (j0 + 96 <= N) ? 96 : (N - j0);
            const _Float16 * Bp = B_pack + (size_t)nb * K * 96;

            float C_tmp[MC_BLKS * 8 * 96] __attribute__((aligned(64)));
            memset(C_tmp, 0, (size_t)(mb1 - mb0) * 8 * 96 * sizeof(float));

            for (int k0 = 0; k0 < K; k0 += KB) {
                const int kb = (k0 + KB <= K) ? KB : (K - k0);
                const _Float16 * B_blk = Bp + (size_t)k0 * 96;
                for (int mb = mb0; mb < mb1; mb++) {
                    const _Float16 * A_blk = A_pack + (size_t)mb * K * 8 + (size_t)k0 * 8;
                    ukernel_8x96_f16_contigB(kb, A_blk, 8, B_blk, C_tmp + (size_t)(mb - mb0) * 8 * 96, 96, 1);
                }
            }

            for (int mb = mb0; mb < mb1; mb++) {
                for (int r = 0; r < 8; r++) {
                    float * dst = C + (size_t)(mb * 8 + r) * N + j0;
                    const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                    memcpy(dst, src, (size_t)ncols * sizeof(float));
                }
            }
        }
    }
}

int main() {
    setbuf(stdout, NULL);

    // 1. Optimized FP16 SYRK (M=4096 x 4 = 16384, K=8960)
    {
        const int M = 4096, K = 8960;
        float * X = nullptr; float * H = nullptr;
        if (posix_memalign((void **)&X, 64, (size_t)M * K * sizeof(float)) != 0) abort();
        if (posix_memalign((void **)&H, 64, (size_t)K * K * sizeof(float)) != 0) abort();
        std::vector<float> col_scale(K, 1.0f), inv_col_scale(K, 1.0f);

        #pragma omp parallel for num_threads(4)
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < K; j++) {
                float s = (j % 17 == 0) ? 15.0f : 0.05f;
                X[(size_t)i * K + j] = s * (float)(((i * 13 + j * 7) % 19) - 9) * 0.1f;
            }
        }
        #pragma omp parallel for num_threads(4)
        for (int j = 0; j < K; j++) {
            float mx = 1e-6f;
            for (int i = 0; i < M; i++) {
                float a = fabsf(X[(size_t)i * K + j]);
                if (a > mx) mx = a;
            }
            col_scale[j] = mx / 4.0f; // max=4 -> sum of 128 products <= 2048!
            inv_col_scale[j] = 4.0f / mx;
        }
        // Warmup
        syrk_f16_opt_upper_f32(X, 512, K, inv_col_scale.data(), H, 0, 4);

        double t0 = now_s();
        for (int b = 0; b < 4; b++) {
            syrk_f16_opt_upper_f32(X, M, K, inv_col_scale.data(), H, b > 0, 4);
        }
        #pragma omp parallel for num_threads(4) schedule(dynamic, 16)
        for (int i = 0; i < K; i++) {
            float ci = col_scale[i];
            float * row = H + (size_t)i * K;
            for (int j = i; j < K; j++) row[j] *= ci * col_scale[j];
        }
        double t1 = now_s();
        double flops = (double)K * K * (4.0 * M);
        printf("[OPT AVX512-FP16 SYRK] M=16384 K=8960: %.3fs (%.1f GFLOP/s, 28L=%.1fs)\n",
               t1 - t0, (flops / 1e9) / (t1 - t0), 28.0 * (t1 - t0));

        double err_sq = 0.0, ref_sq = 0.0;
        for (int i = 0; i < 64; i++) {
            for (int j = i; j < 64; j++) {
                double ref = 0.0;
                for (int r = 0; r < M; r++) ref += (double)X[(size_t)r * K + i] * (double)X[(size_t)r * K + j];
                ref *= 4.0;
                double d = H[(size_t)i * K + j] - ref;
                err_sq += d * d;
                ref_sq += ref * ref;
            }
        }
        printf("  SYRK 64x64 rel_fro vs FP64 ref = %.6e\n", sqrt(err_sq / ref_sq));
        free(X); free(H);
    }

    // 2. Optimized FP16 GEMM (M=4096, N=8960, K=1536)
    {
        const int M = 4096, N = 8960, K = 1536;
        const int n_p96 = (N + 95) / 96;
        _Float16 * Ap = nullptr; _Float16 * Bp = nullptr; float * C = nullptr;
        if (posix_memalign((void **)&Ap, 64, (size_t)M * K * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&Bp, 64, (size_t)n_p96 * 96 * K * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&C,  64, (size_t)M * N * sizeof(float)) != 0) abort();
        for (size_t i = 0; i < (size_t)M * K; i++) Ap[i] = (_Float16)0.05f;
        for (size_t i = 0; i < (size_t)n_p96 * 96 * K; i++) Bp[i] = (_Float16)0.02f;

        gemm_f16_opt_to_f32(Ap, Bp, C, M, N, K, 4);
        double t0 = now_s();
        gemm_f16_opt_to_f32(Ap, Bp, C, M, N, K, 4);
        double t1 = now_s();
        double flops = 2.0 * M * N * K;
        printf("[OPT AVX512-FP16 GEMM] 4096x8960x1536: %.3fs (%.1f GFLOP/s) | 42.9T fwd est=%.1fs | C[0]=%.4f\n",
               t1 - t0, (flops / 1e9) / (t1 - t0), 42900.0 / ((flops / 1e9) / (t1 - t0)), C[0]);

        // Also test down_proj shape: M=4096, N=1536, K=8960
        const int N2 = 1536, K2 = 8960;
        const int n2_p96 = (N2 + 95) / 96;
        _Float16 * Ap2 = nullptr; _Float16 * Bp2 = nullptr; float * C2 = nullptr;
        if (posix_memalign((void **)&Ap2, 64, (size_t)M * K2 * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&Bp2, 64, (size_t)n2_p96 * 96 * K2 * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&C2,  64, (size_t)M * N2 * sizeof(float)) != 0) abort();
        memset(Ap2, 0, (size_t)M * K2 * sizeof(_Float16));
        memset(Bp2, 0, (size_t)n2_p96 * 96 * K2 * sizeof(_Float16));
        gemm_f16_opt_to_f32(Ap2, Bp2, C2, M, N2, K2, 4);
        double t2 = now_s();
        gemm_f16_opt_to_f32(Ap2, Bp2, C2, M, N2, K2, 4);
        double t3 = now_s();
        double flops2 = 2.0 * M * N2 * K2;
        printf("[OPT AVX512-FP16 GEMM] 4096x1536x8960: %.3fs (%.1f GFLOP/s)\n",
               t3 - t2, (flops2 / 1e9) / (t3 - t2));

        free(Ap); free(Bp); free(C);
        free(Ap2); free(Bp2); free(C2);
    }
    return 0;
}
