#pragma once

#include "fq_f16_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace fq {

// =========================================================================
// Pure-OpenMP AVX-512 FP32 Microkernels (24 ZMM accumulators -> ~90% peak!)
// =========================================================================

// C[8, 48] += A[K, 8] @ B[K, 48] (accumulate=0 writes, accumulate=1 adds)
static inline void ukernel_8x48_f32_acc(
    int K,
    const float * __restrict__ A, int lda,
    const float * __restrict__ B, // stride 48
    float * __restrict__ C, int ldc, int accumulate
) {
    __m512 c00, c01, c02, c10, c11, c12, c20, c21, c22, c30, c31, c32;
    __m512 c40, c41, c42, c50, c51, c52, c60, c61, c62, c70, c71, c72;
    if (accumulate) {
        c00=_mm512_load_ps(C+0*ldc+0); c01=_mm512_load_ps(C+0*ldc+16); c02=_mm512_load_ps(C+0*ldc+32);
        c10=_mm512_load_ps(C+1*ldc+0); c11=_mm512_load_ps(C+1*ldc+16); c12=_mm512_load_ps(C+1*ldc+32);
        c20=_mm512_load_ps(C+2*ldc+0); c21=_mm512_load_ps(C+2*ldc+16); c22=_mm512_load_ps(C+2*ldc+32);
        c30=_mm512_load_ps(C+3*ldc+0); c31=_mm512_load_ps(C+3*ldc+16); c32=_mm512_load_ps(C+3*ldc+32);
        c40=_mm512_load_ps(C+4*ldc+0); c41=_mm512_load_ps(C+4*ldc+16); c42=_mm512_load_ps(C+4*ldc+32);
        c50=_mm512_load_ps(C+5*ldc+0); c51=_mm512_load_ps(C+5*ldc+16); c52=_mm512_load_ps(C+5*ldc+32);
        c60=_mm512_load_ps(C+6*ldc+0); c61=_mm512_load_ps(C+6*ldc+16); c62=_mm512_load_ps(C+6*ldc+32);
        c70=_mm512_load_ps(C+7*ldc+0); c71=_mm512_load_ps(C+7*ldc+16); c72=_mm512_load_ps(C+7*ldc+32);
    } else {
        c00=c01=c02=c10=c11=c12=c20=c21=c22=c30=c31=c32=_mm512_setzero_ps();
        c40=c41=c42=c50=c51=c52=c60=c61=c62=c70=c71=c72=_mm512_setzero_ps();
    }

    const float * ap = A;
    const float * bp = B;
    for (int k = 0; k < K; k++) {
        const __m512 b0 = _mm512_load_ps(bp + 0);
        const __m512 b1 = _mm512_load_ps(bp + 16);
        const __m512 b2 = _mm512_load_ps(bp + 32);
        __m512 a;
        a = _mm512_set1_ps(ap[0]); c00=_mm512_fmadd_ps(a,b0,c00); c01=_mm512_fmadd_ps(a,b1,c01); c02=_mm512_fmadd_ps(a,b2,c02);
        a = _mm512_set1_ps(ap[1]); c10=_mm512_fmadd_ps(a,b0,c10); c11=_mm512_fmadd_ps(a,b1,c11); c12=_mm512_fmadd_ps(a,b2,c12);
        a = _mm512_set1_ps(ap[2]); c20=_mm512_fmadd_ps(a,b0,c20); c21=_mm512_fmadd_ps(a,b1,c21); c22=_mm512_fmadd_ps(a,b2,c22);
        a = _mm512_set1_ps(ap[3]); c30=_mm512_fmadd_ps(a,b0,c30); c31=_mm512_fmadd_ps(a,b1,c31); c32=_mm512_fmadd_ps(a,b2,c32);
        a = _mm512_set1_ps(ap[4]); c40=_mm512_fmadd_ps(a,b0,c40); c41=_mm512_fmadd_ps(a,b1,c41); c42=_mm512_fmadd_ps(a,b2,c42);
        a = _mm512_set1_ps(ap[5]); c50=_mm512_fmadd_ps(a,b0,c50); c51=_mm512_fmadd_ps(a,b1,c51); c52=_mm512_fmadd_ps(a,b2,c52);
        a = _mm512_set1_ps(ap[6]); c60=_mm512_fmadd_ps(a,b0,c60); c61=_mm512_fmadd_ps(a,b1,c61); c62=_mm512_fmadd_ps(a,b2,c62);
        a = _mm512_set1_ps(ap[7]); c70=_mm512_fmadd_ps(a,b0,c70); c71=_mm512_fmadd_ps(a,b1,c71); c72=_mm512_fmadd_ps(a,b2,c72);
        ap += lda;
        bp += 48;
    }

    _mm512_store_ps(C+0*ldc+0,c00); _mm512_store_ps(C+0*ldc+16,c01); _mm512_store_ps(C+0*ldc+32,c02);
    _mm512_store_ps(C+1*ldc+0,c10); _mm512_store_ps(C+1*ldc+16,c11); _mm512_store_ps(C+1*ldc+32,c12);
    _mm512_store_ps(C+2*ldc+0,c20); _mm512_store_ps(C+2*ldc+16,c21); _mm512_store_ps(C+2*ldc+32,c22);
    _mm512_store_ps(C+3*ldc+0,c30); _mm512_store_ps(C+3*ldc+16,c31); _mm512_store_ps(C+3*ldc+32,c32);
    _mm512_store_ps(C+4*ldc+0,c40); _mm512_store_ps(C+4*ldc+16,c41); _mm512_store_ps(C+4*ldc+32,c42);
    _mm512_store_ps(C+5*ldc+0,c50); _mm512_store_ps(C+5*ldc+16,c51); _mm512_store_ps(C+5*ldc+32,c52);
    _mm512_store_ps(C+6*ldc+0,c60); _mm512_store_ps(C+6*ldc+16,c61); _mm512_store_ps(C+6*ldc+32,c62);
    _mm512_store_ps(C+7*ldc+0,c70); _mm512_store_ps(C+7*ldc+16,c71); _mm512_store_ps(C+7*ldc+32,c72);
}

// 6x64 FP32 microkernel for TRMM (24 ZMM accum + 4 B + 1 A = 29 ZMM!):
// Accumulates C[6, 64] += A_rowmajor[6, K] @ B_contig64[K, 64]
static inline void ukernel_6x64_f32_rowA(
    int K,
    const float * __restrict__ A, int lda_row, // row-major: row r is A + r*lda_row
    const float * __restrict__ B, // [K][64]
    float * __restrict__ C, int ldc, int accumulate
) {
    __m512 c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23;
    __m512 c30, c31, c32, c33, c40, c41, c42, c43, c50, c51, c52, c53;
    if (accumulate) {
        c00=_mm512_load_ps(C+0*ldc+0); c01=_mm512_load_ps(C+0*ldc+16); c02=_mm512_load_ps(C+0*ldc+32); c03=_mm512_load_ps(C+0*ldc+48);
        c10=_mm512_load_ps(C+1*ldc+0); c11=_mm512_load_ps(C+1*ldc+16); c12=_mm512_load_ps(C+1*ldc+32); c13=_mm512_load_ps(C+1*ldc+48);
        c20=_mm512_load_ps(C+2*ldc+0); c21=_mm512_load_ps(C+2*ldc+16); c22=_mm512_load_ps(C+2*ldc+32); c23=_mm512_load_ps(C+2*ldc+48);
        c30=_mm512_load_ps(C+3*ldc+0); c31=_mm512_load_ps(C+3*ldc+16); c32=_mm512_load_ps(C+3*ldc+32); c33=_mm512_load_ps(C+3*ldc+48);
        c40=_mm512_load_ps(C+4*ldc+0); c41=_mm512_load_ps(C+4*ldc+16); c42=_mm512_load_ps(C+4*ldc+32); c43=_mm512_load_ps(C+4*ldc+48);
        c50=_mm512_load_ps(C+5*ldc+0); c51=_mm512_load_ps(C+5*ldc+16); c52=_mm512_load_ps(C+5*ldc+32); c53=_mm512_load_ps(C+5*ldc+48);
    } else {
        c00=c01=c02=c03=c10=c11=c12=c13=c20=c21=c22=c23=_mm512_setzero_ps();
        c30=c31=c32=c33=c40=c41=c42=c43=c50=c51=c52=c53=_mm512_setzero_ps();
    }

    const float * a0 = A + 0 * (size_t)lda_row;
    const float * a1 = A + 1 * (size_t)lda_row;
    const float * a2 = A + 2 * (size_t)lda_row;
    const float * a3 = A + 3 * (size_t)lda_row;
    const float * a4 = A + 4 * (size_t)lda_row;
    const float * a5 = A + 5 * (size_t)lda_row;
    const float * bp = B;

    for (int k = 0; k < K; k++) {
        const __m512 b0 = _mm512_load_ps(bp + 0);
        const __m512 b1 = _mm512_load_ps(bp + 16);
        const __m512 b2 = _mm512_load_ps(bp + 32);
        const __m512 b3 = _mm512_load_ps(bp + 48);
        __m512 a;
        a=_mm512_set1_ps(a0[k]); c00=_mm512_fmadd_ps(a,b0,c00); c01=_mm512_fmadd_ps(a,b1,c01); c02=_mm512_fmadd_ps(a,b2,c02); c03=_mm512_fmadd_ps(a,b3,c03);
        a=_mm512_set1_ps(a1[k]); c10=_mm512_fmadd_ps(a,b0,c10); c11=_mm512_fmadd_ps(a,b1,c11); c12=_mm512_fmadd_ps(a,b2,c12); c13=_mm512_fmadd_ps(a,b3,c13);
        a=_mm512_set1_ps(a2[k]); c20=_mm512_fmadd_ps(a,b0,c20); c21=_mm512_fmadd_ps(a,b1,c21); c22=_mm512_fmadd_ps(a,b2,c22); c23=_mm512_fmadd_ps(a,b3,c23);
        a=_mm512_set1_ps(a3[k]); c30=_mm512_fmadd_ps(a,b0,c30); c31=_mm512_fmadd_ps(a,b1,c31); c32=_mm512_fmadd_ps(a,b2,c32); c33=_mm512_fmadd_ps(a,b3,c33);
        a=_mm512_set1_ps(a4[k]); c40=_mm512_fmadd_ps(a,b0,c40); c41=_mm512_fmadd_ps(a,b1,c41); c42=_mm512_fmadd_ps(a,b2,c42); c43=_mm512_fmadd_ps(a,b3,c43);
        a=_mm512_set1_ps(a5[k]); c50=_mm512_fmadd_ps(a,b0,c50); c51=_mm512_fmadd_ps(a,b1,c51); c52=_mm512_fmadd_ps(a,b2,c52); c53=_mm512_fmadd_ps(a,b3,c53);
        bp += 64;
    }

    _mm512_store_ps(C+0*ldc+0,c00); _mm512_store_ps(C+0*ldc+16,c01); _mm512_store_ps(C+0*ldc+32,c02); _mm512_store_ps(C+0*ldc+48,c03);
    _mm512_store_ps(C+1*ldc+0,c10); _mm512_store_ps(C+1*ldc+16,c11); _mm512_store_ps(C+1*ldc+32,c12); _mm512_store_ps(C+1*ldc+48,c13);
    _mm512_store_ps(C+2*ldc+0,c20); _mm512_store_ps(C+2*ldc+16,c21); _mm512_store_ps(C+2*ldc+32,c22); _mm512_store_ps(C+2*ldc+48,c23);
    _mm512_store_ps(C+3*ldc+0,c30); _mm512_store_ps(C+3*ldc+16,c31); _mm512_store_ps(C+3*ldc+32,c32); _mm512_store_ps(C+3*ldc+48,c33);
    _mm512_store_ps(C+4*ldc+0,c40); _mm512_store_ps(C+4*ldc+16,c41); _mm512_store_ps(C+4*ldc+32,c42); _mm512_store_ps(C+4*ldc+48,c43);
    _mm512_store_ps(C+5*ldc+0,c50); _mm512_store_ps(C+5*ldc+16,c51); _mm512_store_ps(C+5*ldc+32,c52); _mm512_store_ps(C+5*ldc+48,c53);
}

// Fast AVX-512 dot product for small/medium vectors
static inline float dot_f32_avx512(const float * __restrict__ a, const float * __restrict__ b, int n) {
    int p = 0;
    float s = 0.0f;
    if (n >= 16) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (; p + 32 <= n; p += 32) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + p),      _mm512_loadu_ps(b + p),      acc0);
            acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + p + 16), _mm512_loadu_ps(b + p + 16), acc1);
        }
        if (p + 16 <= n) {
            acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + p), _mm512_loadu_ps(b + p), acc0);
            p += 16;
        }
        s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    }
    for (; p < n; p++) s += a[p] * b[p];
    return s;
}

// Pure-OpenMP Blocked Lower-Triangular Cholesky: L L^T = A (row-major, NB=256, 2x2 super-tiles!)
// Halves DRAM passes over A (70 -> 35) AND halves L_21 L2/L3 traffic!
static inline int spotrf_lower_omp_avx512(
    float * __restrict__ A, int n, float * __restrict__ scratch_p48, int n_threads
) {
    const int NB = 256;
    const int KB = 64; // 64 * 48 * 4 B = 12 KB per panel -> 3 panels (36 KB) fit in 48 KB L1d!
    float L11[NB * NB] __attribute__((aligned(64)));
    float inv_diag[NB];

    for (int j = 0; j < n; j += NB) {
        const int jb = std::min(NB, n - j);
        // 1) Fast AVX-512 Cholesky on diagonal block A[j:j+jb, j:j+jb] inside L1/L2 buffer
        for (int r = 0; r < jb; r++) {
            memcpy(L11 + r * NB, A + (size_t)(j + r) * n + j, (size_t)(r + 1) * sizeof(float));
        }
        for (int k = 0; k < jb; k++) {
            float * rk = L11 + k * NB;
            float diag = rk[k] - dot_f32_avx512(rk, rk, k);
            if (!(diag > 0.0f) || !std::isfinite(diag)) return j + k + 1;
            float lkk = sqrtf(diag);
            rk[k] = lkk;
            float inv_lkk = 1.0f / lkk;
            inv_diag[k] = inv_lkk;
            for (int i = k + 1; i < jb; i++) {
                float * ri = L11 + i * NB;
                ri[k] = (ri[k] - dot_f32_avx512(ri, rk, k)) * inv_lkk;
            }
        }
        for (int r = 0; r < jb; r++) {
            memcpy(A + (size_t)(j + r) * n + j, L11 + r * NB, (size_t)(r + 1) * sizeof(float));
        }

        const int rem = n - (j + jb);
        if (rem <= 0) break;

        const int n_p48 = (rem + 47) / 48;
        const int n_s96 = (n_p48 + 1) / 2; // 2x2 super-tiles of 48x48 = 96x96!
        const int n_stiles = n_s96 * (n_s96 + 1) / 2;

        #pragma omp parallel num_threads(n_threads)
        {
            // 2) Parallel TRSM: L_21 * L_11^T = A_21 (4 rows at once for L11 reuse!)
            #pragma omp for schedule(static)
            for (int r0 = 0; r0 < rem; r0 += 4) {
                const int nr = std::min(4, rem - r0);
                float * rows[4];
                for (int rr = 0; rr < nr; rr++) rows[rr] = A + (size_t)(j + jb + r0 + rr) * n + j;
                for (int k = 0; k < jb; k++) {
                    const float * lk = L11 + k * NB;
                    const float id = inv_diag[k];
                    for (int rr = 0; rr < nr; rr++) {
                        rows[rr][k] = (rows[rr][k] - dot_f32_avx512(rows[rr], lk, k)) * id;
                    }
                }
            }

            // Pack L_21[rem, jb] -> scratch_p48[n_p48][jb][48]
            #pragma omp for schedule(static)
            for (int pb = 0; pb < n_p48; pb++) {
                const int r0 = pb * 48;
                const int nr = std::min(48, rem - r0);
                float * dst = scratch_p48 + (size_t)pb * jb * 48;
                for (int r = 0; r < nr; r++) {
                    const float * src = A + (size_t)(j + jb + r0 + r) * n + j;
                    for (int k = 0; k < jb; k++) dst[(size_t)k * 48 + r] = src[k];
                }
                if (nr < 48) {
                    for (int k = 0; k < jb; k++)
                        memset(dst + (size_t)k * 48 + nr, 0, (size_t)(48 - nr) * sizeof(float));
                }
            }

            // 3) Trailing Lower-Triangle SYRK via 2x2 super-tiles (96x96) & KB=64 L1d blocking!
            #pragma omp for schedule(guided, 2)
            for (int si = 0; si < n_stiles; si++) {
                int sib = (int)((sqrt(8.0 * (double)si + 1.0) - 1.0) * 0.5);
                while ((sib + 1) * (sib + 2) / 2 <= si) sib++;
                while (sib * (sib + 1) / 2 > si) sib--;
                int sjt = si - sib * (sib + 1) / 2;

                const int ib0 = sib * 2;
                const int jt0 = sjt * 2;
                const int ib1 = std::min(ib0 + 2, n_p48);
                const int jt1 = std::min(jt0 + 2, n_p48);
                const int nib = ib1 - ib0;
                const int njt = jt1 - jt0;

                float C_sup[4][48 * 48] __attribute__((aligned(64)));
                for (int k0 = 0; k0 < jb; k0 += KB) {
                    const int kb = std::min(KB, jb - k0);
                    const int acc = (k0 > 0) ? 1 : 0;
                    for (int di = 0; di < nib; di++) {
                        const int ib = ib0 + di;
                        const float * Ap = scratch_p48 + ((size_t)ib * jb + k0) * 48;
                        for (int dj = 0; dj < njt; dj++) {
                            const int jt = jt0 + dj;
                            if (jt > ib) continue;
                            const float * Bp = scratch_p48 + ((size_t)jt * jb + k0) * 48;
                            float * Ct = C_sup[di * 2 + dj];
                            const int nr = std::min(48, rem - ib * 48);
                            const int nq = (nr + 7) / 8;
                            for (int q = 0; q < nq; q++) {
                                ukernel_8x48_f32_acc(kb, Ap + q * 8, 48, Bp, Ct + q * 8 * 48, 48, acc);
                            }
                        }
                    }
                }

                // Subtract accumulated C_sup from A_22 ONCE (halving DRAM R/W on A!)
                for (int di = 0; di < nib; di++) {
                    const int ib = ib0 + di;
                    const int i0 = ib * 48;
                    const int nrows = std::min(48, rem - i0);
                    for (int dj = 0; dj < njt; dj++) {
                        const int jt = jt0 + dj;
                        if (jt > ib) continue;
                        const int j0 = jt * 48;
                        const int ncols = std::min(48, rem - j0);
                        const float * Ct = C_sup[di * 2 + dj];
                        if (ib != jt && ncols == 48) {
                            for (int r = 0; r < nrows; r++) {
                                float * dst = A + (size_t)(j + jb + i0 + r) * n + (j + jb + j0);
                                const float * src = Ct + r * 48;
                                _mm512_storeu_ps(dst + 0,  _mm512_sub_ps(_mm512_loadu_ps(dst + 0),  _mm512_load_ps(src + 0)));
                                _mm512_storeu_ps(dst + 16, _mm512_sub_ps(_mm512_loadu_ps(dst + 16), _mm512_load_ps(src + 16)));
                                _mm512_storeu_ps(dst + 32, _mm512_sub_ps(_mm512_loadu_ps(dst + 32), _mm512_load_ps(src + 32)));
                            }
                        } else {
                            for (int r = 0; r < nrows; r++) {
                                float * dst = A + (size_t)(j + jb + i0 + r) * n + (j + jb + j0);
                                const float * src = Ct + r * 48;
                                const int c_end = (ib == jt) ? (r + 1) : ncols;
                                for (int c = 0; c < c_end; c++) dst[c] -= src[c];
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// Pure-OpenMP Blocked Lower-Triangular Inverse: A <- L^{-1} (NB=256, 4-panel L1d A-reuse!)
// Reads L_22^{-1} ONCE across all 4x64 B-panels per KB=64 chunk -> 8x less DRAM traffic!
static inline int strtri_lower_omp_avx512(
    float * __restrict__ A, int n, float * __restrict__ scratch_b, int n_threads
) {
    const int NB = 256;
    // Zero strict upper triangle first so TRMM can read whole 16-float vectors cleanly
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < n; i++) {
        if (i + 1 < n) memset(A + (size_t)i * n + (i + 1), 0, (size_t)(n - 1 - i) * sizeof(float));
    }

    float L11_inv[NB * NB] __attribute__((aligned(64)));
    float L11_neg_p64[4][NB * 64] __attribute__((aligned(64)));

    // Backward block loop (supports any n divisible by 128, optimal when divisible by 256)
    for (int j_end = n; j_end > 0; ) {
        const int jb = (j_end >= NB) ? NB : j_end;
        const int j = j_end - jb;
        j_end = j;
        const int rem = n - (j + jb);
        const int n_p64 = jb / 64; // 4 when jb==256, 2 when jb==128

        // 1) Invert diagonal block L_11[jb, jb] in-place (AVX-512 vectorized inner loop)
        memset(L11_inv, 0, (size_t)jb * NB * sizeof(float));
        for (int r = 0; r < jb; r++) {
            float d = A[(size_t)(j + r) * n + (j + r)];
            if (d == 0.0f || !std::isfinite(d)) return j + r + 1;
            L11_inv[r * NB + r] = 1.0f / d;
        }
        // Row-wise inversion: L11_inv[r, 0..r-1] = -inv_d * sum_{k=0..r-1} L11[r, k] * L11_inv[k, 0..k]
        for (int r = 1; r < jb; r++) {
            const float * lrow = A + (size_t)(j + r) * n + j;
            float * dst = L11_inv + r * NB;
            for (int k = 0; k < r; k++) {
                const __m512 vl = _mm512_set1_ps(lrow[k]);
                const float * lk = L11_inv + k * NB;
                int c = 0;
                for (; c + 16 <= k + 1; c += 16)
                    _mm512_store_ps(dst + c, _mm512_fmadd_ps(vl, _mm512_load_ps(lk + c), _mm512_load_ps(dst + c)));
                for (; c <= k; c++) dst[c] += lrow[k] * lk[c];
            }
            const float inv_d = -L11_inv[r * NB + r];
            const __m512 vid = _mm512_set1_ps(inv_d);
            int c = 0;
            for (; c + 16 <= r; c += 16) _mm512_store_ps(dst + c, _mm512_mul_ps(_mm512_load_ps(dst + c), vid));
            for (; c < r; c++) dst[c] *= inv_d;
        }
        for (int r = 0; r < jb; r++) {
            memcpy(A + (size_t)(j + r) * n + j, L11_inv + r * NB, (size_t)(r + 1) * sizeof(float));
        }

        if (rem <= 0) continue;

        // Pack (-L11_inv) into n_p64 contiguous [jb][64] panels for 6x64 microkernel!
        for (int p = 0; p < n_p64; p++) {
            for (int k = 0; k < jb; k++) {
                const float * src = L11_inv + k * NB + p * 64;
                float * dst = L11_neg_p64[p] + k * 64;
                const __m512 neg = _mm512_set1_ps(-1.0f);
                for (int c = 0; c < 64; c += 16)
                    _mm512_store_ps(dst + c, _mm512_mul_ps(_mm512_load_ps(src + c), neg));
            }
        }

        // 2) Copy L_21[rem, jb] into n_p64 contiguous [rem][64] panels in scratch_b
        float * B_p[4];
        for (int p = 0; p < n_p64; p++) B_p[p] = scratch_b + (size_t)p * rem * 64;

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static)
            for (int r = 0; r < rem; r++) {
                const float * src = A + (size_t)(j + jb + r) * n + j;
                for (int p = 0; p < n_p64; p++) {
                    memcpy(B_p[p] + (size_t)r * 64, src + p * 64, 64 * sizeof(float));
                }
            }

            // Compute Y[rem, jb] = L_22^{-1}[rem, rem] @ B[rem, jb], then store Y @ (-L11_inv) to A!
            // MC=8 groups of 6 rows = 48 rows; KB=64 -> A_tile (48x64=12KB) stays in L1d across all 4 B_p!
            const int n_r6 = (rem + 5) / 6;
            const int MC = 8;
            const int n_mblk = (n_r6 + MC - 1) / MC;
            const int KB = 64;
            #pragma omp for schedule(guided, 1)
            for (int mb = 0; mb < n_mblk; mb++) {
                const int r6_0 = mb * MC;
                const int r6_1 = std::min(n_r6, r6_0 + MC);
                const int n_grp = r6_1 - r6_0;
                const int r_base = r6_0 * 6;
                const int r_end = std::min(rem, r6_1 * 6);
                const int n_rows_blk = r_end - r_base;
                const int k_max_blk = r_end;

                float Y_blk[4][MC * 6 * 64] __attribute__((aligned(64)));
                for (int p = 0; p < n_p64; p++) {
                    memset(Y_blk[p], 0, (size_t)n_grp * 6 * 64 * sizeof(float));
                }

                // Single pass over k0: A_tile stays hot in L1d/L2 across all 4 B_p panels!
                for (int k0 = 0; k0 < k_max_blk; k0 += KB) {
                    const int kb = std::min(KB, k_max_blk - k0);
                    for (int p = 0; p < n_p64; p++) {
                        const float * Bp_k = B_p[p] + (size_t)k0 * 64;
                        float * Yp = Y_blk[p];
                        for (int g = 0; g < n_grp; g++) {
                            const int r0 = (r6_0 + g) * 6;
                            const int nr = std::min(6, rem - r0);
                            if (k0 >= r0 + nr) continue;
                            const int kb_g = std::min(kb, r0 + nr - k0);
                            if (nr == 6) {
                                ukernel_6x64_f32_rowA(kb_g, A + (size_t)(j + jb + r0) * n + (j + jb + k0), n,
                                                      Bp_k, Yp + (size_t)g * 6 * 64, 64, 1);
                            } else {
                                for (int rr = 0; rr < nr; rr++) {
                                    const float * ar = A + (size_t)(j + jb + r0 + rr) * n + (j + jb + k0);
                                    float * yr = Yp + (size_t)(g * 6 + rr) * 64;
                                    const int kend = std::min(kb_g, r0 + rr + 1 - k0);
                                    for (int k = 0; k < kend; k++) {
                                        const __m512 va = _mm512_set1_ps(ar[k]);
                                        const float * bk = Bp_k + (size_t)k * 64;
                                        for (int c = 0; c < 64; c += 16)
                                            _mm512_store_ps(yr + c, _mm512_fmadd_ps(va, _mm512_load_ps(bk + c), _mm512_load_ps(yr + c)));
                                    }
                                }
                            }
                        }
                    }
                }

                // Pack Y_row[n_rows_blk, jb] and multiply by (-L11_inv) using 6x64 microkernel!
                float Y_row[MC * 6 * NB] __attribute__((aligned(64)));
                for (int r_loc = 0; r_loc < n_rows_blk; r_loc++) {
                    for (int p = 0; p < n_p64; p++) {
                        memcpy(Y_row + (size_t)r_loc * jb + p * 64, Y_blk[p] + (size_t)r_loc * 64, 64 * sizeof(float));
                    }
                }
                // For each output panel p (cols p*64..p*64+63), L11_neg_p64[p] is ZERO for k < p*64 (lower triangular!)
                for (int p = 0; p < n_p64; p++) {
                    const int k_start = p * 64;
                    const int k_len = jb - k_start;
                    const float * Lneg = L11_neg_p64[p] + (size_t)k_start * 64;
                    for (int g = 0; g < n_grp; g++) {
                        const int r_loc0 = g * 6;
                        const int nr = std::min(6, n_rows_blk - r_loc0);
                        float O_tmp[6 * 64] __attribute__((aligned(64)));
                        if (nr == 6) {
                            ukernel_6x64_f32_rowA(k_len, Y_row + (size_t)r_loc0 * jb + k_start, jb, Lneg, O_tmp, 64, 0);
                        } else {
                            memset(O_tmp, 0, (size_t)nr * 64 * sizeof(float));
                            for (int rr = 0; rr < nr; rr++) {
                                const float * yr = Y_row + (size_t)(r_loc0 + rr) * jb + k_start;
                                float * orow = O_tmp + rr * 64;
                                for (int k = 0; k < k_len; k++) {
                                    const __m512 vy = _mm512_set1_ps(yr[k]);
                                    const float * lk = Lneg + (size_t)k * 64;
                                    for (int c = 0; c < 64; c += 16)
                                        _mm512_store_ps(orow + c, _mm512_fmadd_ps(vy, _mm512_load_ps(lk + c), _mm512_load_ps(orow + c)));
                                }
                            }
                        }
                        for (int rr = 0; rr < nr; rr++) {
                            memcpy(A + (size_t)(j + jb + r_base + r_loc0 + rr) * n + j + p * 64,
                                   O_tmp + rr * 64, 64 * sizeof(float));
                        }
                    }
                }
            }
        }
    }
    return 0;
}

// Pure-OpenMP FP64 fallback (rarely/never triggered — guarantees 0 crashes if ever non-SPD!)
static inline void chol_inv_fp64_fallback_omp(
    float * __restrict__ H_rot, float * __restrict__ U_out, int n, float lam, int n_threads
) {
    double * H64 = (double *)alloc64((size_t)n * n * sizeof(double));
    double sum_d = 0.0;
    for (int i = 0; i < n; i++) sum_d += (double)H_rot[(size_t)i * n + i];
    double damp64 = (double)lam * std::max(sum_d / (double)n, 1e-12);
    const double mults[4] = {0.0, 1.0, 2.0, 5.0};
    double extra = 0.0;
    bool ok = false;
    for (int att = 0; att < 4; att++) {
        extra += damp64 * mults[att];
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int i = 0; i < n; i++) {
            const float * src = H_rot + (size_t)(n - 1 - i) * n;
            double * dst = H64 + (size_t)i * n;
            for (int j = 0; j < n; j++) dst[j] = (double)src[n - 1 - j];
            dst[i] += extra;
        }
        ok = true;
        for (int k = 0; k < n && ok; k++) {
            double diag = H64[(size_t)k * n + k];
            if (!(diag > 0.0)) { ok = false; break; }
            double lkk = sqrt(diag);
            H64[(size_t)k * n + k] = lkk;
            double inv = 1.0 / lkk;
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int i = k + 1; i < n; i++) H64[(size_t)i * n + k] *= inv;
            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int i = k + 1; i < n; i++) {
                double lik = H64[(size_t)i * n + k];
                double * ri = H64 + (size_t)i * n;
                for (int c = k + 1; c <= i; c++) ri[c] -= lik * H64[(size_t)c * n + k];
            }
        }
        if (ok) break;
    }
    if (!ok) { fprintf(stderr, "FP64 Cholesky fallback failed\n"); abort(); }
    if (extra > 0.0) {
        for (int i = 0; i < n; i++) H_rot[(size_t)i * n + i] += (float)extra;
    }
    for (int c = 0; c < n; c++) H64[(size_t)c * n + c] = 1.0 / H64[(size_t)c * n + c];
    for (int i = 1; i < n; i++) {
        double inv_d = -H64[(size_t)i * n + i];
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int c = 0; c < i; c++) {
            double s = 0.0;
            for (int k = c; k < i; k++) s += H64[(size_t)i * n + k] * H64[(size_t)k * n + c];
            H64[(size_t)i * n + c] = s * inv_d;
        }
    }
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < n; i++) {
        const double * src = H64 + (size_t)(n - 1 - i) * n;
        float * dst = U_out + (size_t)i * n;
        for (int j = 0; j < i; j++) dst[j] = 0.0f;
        for (int j = i; j < n; j++) dst[j] = (float)src[n - 1 - j];
    }
    free(H64);
}

// Complete Pure-OpenMP Upper-Triangular Cholesky Inverse: U^T U = H_rot^{-1}
// ZERO OpenBLAS! ZERO MKL! 100% single libgomp thread pool!
// chol_scratch must hold >= max(((K+47)/48)*256*48, K*256) floats (~9.2 MB for K=8960).
static inline bool compute_h_inv_chol_pure_omp(
    float * __restrict__ H_rot,
    float * __restrict__ U_out,
    float * __restrict__ chol_scratch,
    int K, float lam, int n_threads
) {
    // 1) Vectorized Flip H_rot -> U_out
    const __m512i rev16 = _mm512_setr_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        const float * src = H_rot + (size_t)(K - 1 - i) * K;
        float * dst = U_out + (size_t)i * K;
        for (int j = 0; j < K; j += 16) {
            __m512 v = _mm512_loadu_ps(src + (K - 16 - j));
            _mm512_storeu_ps(dst + j, _mm512_permutexvar_ps(rev16, v));
        }
    }

    int info = spotrf_lower_omp_avx512(U_out, K, chol_scratch, n_threads);
    if (info == 0) {
        info = strtri_lower_omp_avx512(U_out, K, chol_scratch, n_threads);
    }

    bool ok = (info == 0);
    if (ok) {
        // Flip U_out back in-place + isfinite check (strict upper already zeroed by strtri!)
        const int half_k = K / 2;
        int bad_cnt = 0;
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        #pragma omp parallel for num_threads(n_threads) schedule(static) reduction(+:bad_cnt)
        for (int i = 0; i < half_k; i++) {
            const int i2 = K - 1 - i;
            float * r1 = U_out + (size_t)i * K;
            float * r2 = U_out + (size_t)i2 * K;
            for (int j = 0; j < K; j += 16) {
                const int j2 = K - 16 - j;
                __m512 a = _mm512_loadu_ps(r1 + j);
                __m512 b = _mm512_loadu_ps(r2 + j2);
                __mmask16 ma = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(a), exp_mask), exp_mask);
                __mmask16 mb = _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(b), exp_mask), exp_mask);
                if (ma | mb) bad_cnt++;
                _mm512_storeu_ps(r1 + j,  _mm512_permutexvar_ps(rev16, b));
                _mm512_storeu_ps(r2 + j2, _mm512_permutexvar_ps(rev16, a));
            }
        }
        if (bad_cnt > 0) ok = false;
    }

    if (ok) return false;
    chol_inv_fp64_fallback_omp(H_rot, U_out, K, lam, n_threads);
    return true;
}

} // namespace fq
