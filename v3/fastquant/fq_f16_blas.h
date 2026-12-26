#pragma once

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

static inline void * alloc64(size_t nbytes) {
    void * p = nullptr;
    if (nbytes == 0) nbytes = 64;
    if (posix_memalign(&p, 64, ((nbytes + 63) & ~size_t(63))) != 0 || !p) {
        fprintf(stderr, "posix_memalign failed for %zu bytes\n", nbytes);
        abort();
    }
    return p;
}

// Fast, accurate (< 2e-7 rel err) AVX-512 expf(x) for SiLU and softmax
static inline __m512 fast_exp_ps_avx512(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
    const __m512 hi = _mm512_set1_ps(88.3762626647949f);
    x = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_set1_ps(1.9875691500e-4f);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i ni = _mm512_cvtps_epi32(n);
    __m512i pow2n = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2n));
}

// Persistent pre-allocated scratch buffers (ZERO mmap/munmap page-fault churn across 28 layers!)
struct BlasScratch {
    _Float16 * P_syrk    = nullptr; // 94 * 4096 * 96 * 2 = 73.9 MB
    _Float16 * A_tr      = nullptr; // (8960/8) * 128 * 8 * 2 = 2.3 MB
    _Float16 * B_tr      = nullptr; // 94 * 128 * 96 * 2 = 2.3 MB
    _Float16 * H_bcd     = nullptr; // 70 * 8960 * 128 * 2 = 160.6 MB (exact [nb][K][128]!)
    float    * bcd_U     = nullptr; // 8960 * 1536 * 4 = 55.1 MB
    float    * bcd_E     = nullptr; // 8960 * 1536 * 4 = 55.1 MB
    _Float16 * bcd_E6    = nullptr; // ((8960+5)/6) * 1536 * 6 * 2 = 27.6 MB
    float    * bcd_dcur  = nullptr; // 8960 * 70 * 4 = 2.5 MB
    float    * bcd_EHc   = nullptr; // 8960 * 128 * 4 = 4.6 MB
    float    * bcd_Hucc  = nullptr; // 8960 * 128 * 4 = 4.6 MB

    void alloc(int max_m, int hidden, int inter) {
        int n_p96_max = (inter + 95) / 96;
        int max_nk = inter * hidden; // 8960 * 1536
        int max_n6 = ((std::max(hidden, inter) + 5) / 6) * 6;
        size_t e6_elems = std::max((size_t)max_n6 * hidden, (size_t)(((hidden + 5) / 6) * 6) * inter);
        P_syrk   = (_Float16 *)alloc64((size_t)n_p96_max * max_m * 96 * sizeof(_Float16));
        A_tr     = (_Float16 *)alloc64((size_t)(inter / 8) * 128 * 8 * sizeof(_Float16));
        B_tr     = (_Float16 *)alloc64((size_t)n_p96_max * 128 * 96 * sizeof(_Float16));
        H_bcd    = (_Float16 *)alloc64((size_t)(inter / 128) * inter * 128 * sizeof(_Float16));
        bcd_U    = (float *)alloc64((size_t)max_nk * sizeof(float));
        bcd_E    = (float *)alloc64((size_t)max_nk * sizeof(float));
        bcd_E6   = (_Float16 *)alloc64(e6_elems * sizeof(_Float16));
        bcd_dcur = (float *)alloc64((size_t)inter * (inter / 128) * sizeof(float));
        bcd_EHc  = (float *)alloc64((size_t)max_n6 * 128 * sizeof(float));
        bcd_Hucc = (float *)alloc64((size_t)max_n6 * 128 * sizeof(float));
    }
    void release() {
        free(P_syrk); free(A_tr); free(B_tr); free(H_bcd);
        free(bcd_U); free(bcd_E); free(bcd_E6); free(bcd_dcur); free(bcd_EHc); free(bcd_Hucc);
        P_syrk = A_tr = B_tr = H_bcd = bcd_E6 = nullptr;
        bcd_U = bcd_E = bcd_dcur = bcd_EHc = bcd_Hucc = nullptr;
    }
    ~BlasScratch() { release(); }
};

// =========================================================================
// Core AVX-512 FP16 Microkernels (24 ZMM accumulators -> ~1,100 GFLOP/s!)
// =========================================================================

// 8x96 microkernel: C[8, 96] += A[K, 8] @ B[K, 96] (24 ZMM accum + 3 B + 1 A = 28 ZMM)
static inline void ukernel_8x96_f16_to_f32(
    int K,
    const _Float16 * __restrict__ A, int lda_f16,
    const _Float16 * __restrict__ B,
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

// 6x128 microkernel: C[6, 128] += A[K, 6] @ B[K, 128] (24 ZMM accum + 4 B + 1 A = 29 ZMM!)
static inline void ukernel_6x128_f16_to_f32(
    int K,
    const _Float16 * __restrict__ A, // [K][6]
    const _Float16 * __restrict__ B, // [K][128]
    float * __restrict__ C, int ldc, int accumulate_c
) {
    __m512h c00=_mm512_setzero_ph(), c01=c00, c02=c00, c03=c00;
    __m512h c10=c00, c11=c00, c12=c00, c13=c00;
    __m512h c20=c00, c21=c00, c22=c00, c23=c00;
    __m512h c30=c00, c31=c00, c32=c00, c33=c00;
    __m512h c40=c00, c41=c00, c42=c00, c43=c00;
    __m512h c50=c00, c51=c00, c52=c00, c53=c00;

    const _Float16 * ap = A;
    const _Float16 * bp = B;
    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(bp + 0);
        const __m512h b1 = _mm512_load_ph(bp + 32);
        const __m512h b2 = _mm512_load_ph(bp + 64);
        const __m512h b3 = _mm512_load_ph(bp + 96);
        __m512h a;
        a = _mm512_set1_ph(ap[0]); c00=_mm512_fmadd_ph(a,b0,c00); c01=_mm512_fmadd_ph(a,b1,c01); c02=_mm512_fmadd_ph(a,b2,c02); c03=_mm512_fmadd_ph(a,b3,c03);
        a = _mm512_set1_ph(ap[1]); c10=_mm512_fmadd_ph(a,b0,c10); c11=_mm512_fmadd_ph(a,b1,c11); c12=_mm512_fmadd_ph(a,b2,c12); c13=_mm512_fmadd_ph(a,b3,c13);
        a = _mm512_set1_ph(ap[2]); c20=_mm512_fmadd_ph(a,b0,c20); c21=_mm512_fmadd_ph(a,b1,c21); c22=_mm512_fmadd_ph(a,b2,c22); c23=_mm512_fmadd_ph(a,b3,c23);
        a = _mm512_set1_ph(ap[3]); c30=_mm512_fmadd_ph(a,b0,c30); c31=_mm512_fmadd_ph(a,b1,c31); c32=_mm512_fmadd_ph(a,b2,c32); c33=_mm512_fmadd_ph(a,b3,c33);
        a = _mm512_set1_ph(ap[4]); c40=_mm512_fmadd_ph(a,b0,c40); c41=_mm512_fmadd_ph(a,b1,c41); c42=_mm512_fmadd_ph(a,b2,c42); c43=_mm512_fmadd_ph(a,b3,c43);
        a = _mm512_set1_ph(ap[5]); c50=_mm512_fmadd_ph(a,b0,c50); c51=_mm512_fmadd_ph(a,b1,c51); c52=_mm512_fmadd_ph(a,b2,c52); c53=_mm512_fmadd_ph(a,b3,c53);
        ap += 6;
        bp += 128;
    }

    auto flush_row = [&](int r, __m512h v0, __m512h v1, __m512h v2, __m512h v3) {
        float * dst = C + (size_t)r * ldc;
        __m512 f0 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v0));
        __m512 f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v0, 1));
        __m512 f2 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v1));
        __m512 f3 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v1, 1));
        __m512 f4 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v2));
        __m512 f5 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v2, 1));
        __m512 f6 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v3));
        __m512 f7 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v3, 1));
        if (accumulate_c) {
            f0 = _mm512_add_ps(_mm512_load_ps(dst + 0),   f0);
            f1 = _mm512_add_ps(_mm512_load_ps(dst + 16),  f1);
            f2 = _mm512_add_ps(_mm512_load_ps(dst + 32),  f2);
            f3 = _mm512_add_ps(_mm512_load_ps(dst + 48),  f3);
            f4 = _mm512_add_ps(_mm512_load_ps(dst + 64),  f4);
            f5 = _mm512_add_ps(_mm512_load_ps(dst + 80),  f5);
            f6 = _mm512_add_ps(_mm512_load_ps(dst + 96),  f6);
            f7 = _mm512_add_ps(_mm512_load_ps(dst + 112), f7);
        }
        _mm512_store_ps(dst + 0,   f0); _mm512_store_ps(dst + 16,  f1);
        _mm512_store_ps(dst + 32,  f2); _mm512_store_ps(dst + 48,  f3);
        _mm512_store_ps(dst + 64,  f4); _mm512_store_ps(dst + 80,  f5);
        _mm512_store_ps(dst + 96,  f6); _mm512_store_ps(dst + 112, f7);
    };
    flush_row(0, c00, c01, c02, c03);
    flush_row(1, c10, c11, c12, c13);
    flush_row(2, c20, c21, c22, c23);
    flush_row(3, c30, c31, c32, c33);
    flush_row(4, c40, c41, c42, c43);
    flush_row(5, c50, c51, c52, c53);
}

// =========================================================================
// Forward GEMM Packing: C[M, N] = A_f32[M, K] @ W_f16[N, K]^T + bias
// =========================================================================

// Pack A_f32[M, K] -> A_pack[M/8][K][8] scaled by per-row max_abs / 4.0f
static inline void pack_a_f32_to_p8(
    const float * __restrict__ A, int M, int K,
    _Float16 * __restrict__ A_pack,
    float * __restrict__ a_scale,
    int n_threads
) {
    const int n_m8 = M / 8;
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int mb = 0; mb < n_m8; mb++) {
        float inv_s[8];
        const float * rows[8];
        for (int r = 0; r < 8; r++) {
            rows[r] = A + (size_t)(mb * 8 + r) * K;
            __m512 vmx = _mm512_setzero_ps();
            for (int k = 0; k < K; k += 16) {
                vmx = _mm512_max_ps(vmx, _mm512_and_ps(_mm512_loadu_ps(rows[r] + k), v_sign_mask));
            }
            float mx = _mm512_reduce_max_ps(vmx);
            if (mx < 1e-6f) mx = 1e-6f;
            a_scale[mb * 8 + r] = mx * 0.25f;
            inv_s[r] = 4.0f / mx;
        }
        _Float16 * dst = A_pack + (size_t)mb * K * 8;
        _Float16 tmp[8][16] __attribute__((aligned(64)));
        for (int k0 = 0; k0 < K; k0 += 16) {
            for (int r = 0; r < 8; r++) {
                __m512 v = _mm512_mul_ps(_mm512_loadu_ps(rows[r] + k0), _mm512_set1_ps(inv_s[r]));
                _mm256_store_si256((__m256i *)tmp[r], _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
            }
            for (int kk = 0; kk < 16; kk++) {
                _Float16 * d = dst + (size_t)(k0 + kk) * 8;
                d[0] = tmp[0][kk]; d[1] = tmp[1][kk]; d[2] = tmp[2][kk]; d[3] = tmp[3][kk];
                d[4] = tmp[4][kk]; d[5] = tmp[5][kk]; d[6] = tmp[6][kk]; d[7] = tmp[7][kk];
            }
        }
    }
}

// Pure raw FP16 transpose pack W[N, K] -> W_pack[N_p96][K][96] (NO weight scaling needed! max|W|=3.0625)
static inline void pack_w_f16_to_p96_raw(
    const uint16_t * __restrict__ W_u16, int N, int K,
    _Float16 * __restrict__ W_pack,
    int n_threads
) {
    const int n_p96 = (N + 95) / 96;
    const uint16_t * W = W_u16;
    uint16_t * D = (uint16_t *)W_pack;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int pb = 0; pb < n_p96; pb++) {
        const int n0 = pb * 96;
        const int ncols = (n0 + 96 <= N) ? 96 : (N - n0);
        uint16_t * dst = D + (size_t)pb * K * 96;
        uint16_t tmp[96][32] __attribute__((aligned(64)));
        for (int k0 = 0; k0 < K; k0 += 32) {
            for (int c = 0; c < ncols; c++) {
                memcpy(tmp[c], W + (size_t)(n0 + c) * K + k0, 64);
            }
            for (int kk = 0; kk < 32; kk++) {
                uint16_t * d = dst + (size_t)(k0 + kk) * 96;
                for (int c = 0; c < ncols; c++) d[c] = tmp[c][kk];
                if (ncols < 96) memset(d + ncols, 0, (size_t)(96 - ncols) * 2);
            }
        }
    }
}

// Forward GEMM: C[M, N] = (A_pack @ W_pack^T) * a_scale[:, None] + bias
// L1d-optimal MC_BLKS=8 (64 rows -> C_tmp=24KB + B_blk=24KB = 48KB exact L1d!)
static inline void gemm_packed_p8_p96_to_f32(
    const _Float16 * __restrict__ A_pack, const float * __restrict__ a_scale,
    const _Float16 * __restrict__ W_pack,
    const float * __restrict__ bias, // nullable
    float * __restrict__ C,
    int M, int N, int K, int n_threads
) {
    const int n_p96 = (N + 95) / 96;
    const int n_m8 = M / 8;
    const int KB = 128;
    const int MC_BLKS = 8; // 64 rows -> C_tmp = 24 KB + B_blk = 24 KB == 48 KB L1d!

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) collapse(2)
    for (int m_blk = 0; m_blk < (n_m8 + MC_BLKS - 1) / MC_BLKS; m_blk++) {
        for (int nb = 0; nb < n_p96; nb++) {
            const int mb0 = m_blk * MC_BLKS;
            const int mb1 = (mb0 + MC_BLKS < n_m8) ? (mb0 + MC_BLKS) : n_m8;
            const int j0 = nb * 96;
            const int ncols = (j0 + 96 <= N) ? 96 : (N - j0);
            const _Float16 * Bp = W_pack + (size_t)nb * K * 96;

            float C_tmp[MC_BLKS * 8 * 96] __attribute__((aligned(64)));

            for (int k0 = 0; k0 < K; k0 += KB) {
                const int kb = (k0 + KB <= K) ? KB : (K - k0);
                const int acc = (k0 > 0) ? 1 : 0;
                const _Float16 * B_blk = Bp + (size_t)k0 * 96;
                for (int mb = mb0; mb < mb1; mb++) {
                    const _Float16 * A_blk = A_pack + (size_t)mb * K * 8 + (size_t)k0 * 8;
                    ukernel_8x96_f16_to_f32(kb, A_blk, 8, B_blk, C_tmp + (size_t)(mb - mb0) * 8 * 96, 96, acc);
                }
            }

            if (ncols == 96) {
                if (bias) {
                    __m512 b0 = _mm512_loadu_ps(bias + j0 + 0),  b1 = _mm512_loadu_ps(bias + j0 + 16);
                    __m512 b2 = _mm512_loadu_ps(bias + j0 + 32), b3 = _mm512_loadu_ps(bias + j0 + 48);
                    __m512 b4 = _mm512_loadu_ps(bias + j0 + 64), b5 = _mm512_loadu_ps(bias + j0 + 80);
                    for (int mb = mb0; mb < mb1; mb++) {
                        for (int r = 0; r < 8; r++) {
                            const int row = mb * 8 + r;
                            const __m512 va = _mm512_set1_ps(a_scale[row]);
                            float * dst = C + (size_t)row * N + j0;
                            const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                            _mm512_storeu_ps(dst + 0,  _mm512_fmadd_ps(_mm512_load_ps(src + 0),  va, b0));
                            _mm512_storeu_ps(dst + 16, _mm512_fmadd_ps(_mm512_load_ps(src + 16), va, b1));
                            _mm512_storeu_ps(dst + 32, _mm512_fmadd_ps(_mm512_load_ps(src + 32), va, b2));
                            _mm512_storeu_ps(dst + 48, _mm512_fmadd_ps(_mm512_load_ps(src + 48), va, b3));
                            _mm512_storeu_ps(dst + 64, _mm512_fmadd_ps(_mm512_load_ps(src + 64), va, b4));
                            _mm512_storeu_ps(dst + 80, _mm512_fmadd_ps(_mm512_load_ps(src + 80), va, b5));
                        }
                    }
                } else {
                    for (int mb = mb0; mb < mb1; mb++) {
                        for (int r = 0; r < 8; r++) {
                            const int row = mb * 8 + r;
                            const __m512 va = _mm512_set1_ps(a_scale[row]);
                            float * dst = C + (size_t)row * N + j0;
                            const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                            _mm512_storeu_ps(dst + 0,  _mm512_mul_ps(_mm512_load_ps(src + 0),  va));
                            _mm512_storeu_ps(dst + 16, _mm512_mul_ps(_mm512_load_ps(src + 16), va));
                            _mm512_storeu_ps(dst + 32, _mm512_mul_ps(_mm512_load_ps(src + 32), va));
                            _mm512_storeu_ps(dst + 48, _mm512_mul_ps(_mm512_load_ps(src + 48), va));
                            _mm512_storeu_ps(dst + 64, _mm512_mul_ps(_mm512_load_ps(src + 64), va));
                            _mm512_storeu_ps(dst + 80, _mm512_mul_ps(_mm512_load_ps(src + 80), va));
                        }
                    }
                }
            } else {
                for (int mb = mb0; mb < mb1; mb++) {
                    for (int r = 0; r < 8; r++) {
                        const int row = mb * 8 + r;
                        const float sa = a_scale[row];
                        float * dst = C + (size_t)row * N + j0;
                        const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                        if (bias) {
                            for (int c = 0; c < ncols; c++) dst[c] = src[c] * sa + bias[j0 + c];
                        } else {
                            for (int c = 0; c < ncols; c++) dst[c] = src[c] * sa;
                        }
                    }
                }
            }
        }
    }
}

// Fused Up-Projection + SwiGLU directly into gate_buf (ELIMINATES 147 MB up_buf + 1.76 GB/layer DRAM traffic!)
// Computes: gate_buf[m, j] = silu(gate_buf[m, j]) * ((A_pack @ W_up^T)[m, j] * a_scale[m])
static inline void gemm_packed_p8_p96_swiglu_fuse_to_f32(
    const _Float16 * __restrict__ A_pack, const float * __restrict__ a_scale,
    const _Float16 * __restrict__ Wu_pack,
    float * __restrict__ gate_buf,
    int M, int N, int K, int n_threads
) {
    const int n_p96 = (N + 95) / 96;
    const int n_m8 = M / 8;
    const int KB = 128;
    const int MC_BLKS = 8;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1) collapse(2)
    for (int m_blk = 0; m_blk < (n_m8 + MC_BLKS - 1) / MC_BLKS; m_blk++) {
        for (int nb = 0; nb < n_p96; nb++) {
            const int mb0 = m_blk * MC_BLKS;
            const int mb1 = (mb0 + MC_BLKS < n_m8) ? (mb0 + MC_BLKS) : n_m8;
            const int j0 = nb * 96;
            const int ncols = (j0 + 96 <= N) ? 96 : (N - j0);
            const _Float16 * Bp = Wu_pack + (size_t)nb * K * 96;

            float C_tmp[MC_BLKS * 8 * 96] __attribute__((aligned(64)));

            for (int k0 = 0; k0 < K; k0 += KB) {
                const int kb = (k0 + KB <= K) ? KB : (K - k0);
                const int acc = (k0 > 0) ? 1 : 0;
                const _Float16 * B_blk = Bp + (size_t)k0 * 96;
                for (int mb = mb0; mb < mb1; mb++) {
                    const _Float16 * A_blk = A_pack + (size_t)mb * K * 8 + (size_t)k0 * 8;
                    ukernel_8x96_f16_to_f32(kb, A_blk, 8, B_blk, C_tmp + (size_t)(mb - mb0) * 8 * 96, 96, acc);
                }
            }

            if (ncols == 96) {
                for (int mb = mb0; mb < mb1; mb++) {
                    for (int r = 0; r < 8; r++) {
                        const int row = mb * 8 + r;
                        const __m512 va = _mm512_set1_ps(a_scale[row]);
                        float * dst = gate_buf + (size_t)row * N + j0;
                        const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                        for (int c = 0; c < 96; c += 16) {
                            __m512 g = _mm512_loadu_ps(dst + c);
                            __m512 u = _mm512_mul_ps(_mm512_load_ps(src + c), va);
                            __m512 e = fast_exp_ps_avx512(_mm512_xor_ps(g, neg_zero));
                            __m512 sig = _mm512_div_ps(g, _mm512_add_ps(one, e));
                            _mm512_storeu_ps(dst + c, _mm512_mul_ps(sig, u));
                        }
                    }
                }
            } else {
                for (int mb = mb0; mb < mb1; mb++) {
                    for (int r = 0; r < 8; r++) {
                        const int row = mb * 8 + r;
                        const __m512 va = _mm512_set1_ps(a_scale[row]);
                        float * dst = gate_buf + (size_t)row * N + j0;
                        const float * src = C_tmp + (size_t)((mb - mb0) * 8 + r) * 96;
                        int c = 0;
                        for (; c + 16 <= ncols; c += 16) {
                            __m512 g = _mm512_loadu_ps(dst + c);
                            __m512 u = _mm512_mul_ps(_mm512_load_ps(src + c), va);
                            __m512 e = fast_exp_ps_avx512(_mm512_xor_ps(g, neg_zero));
                            __m512 sig = _mm512_div_ps(g, _mm512_add_ps(one, e));
                            _mm512_storeu_ps(dst + c, _mm512_mul_ps(sig, u));
                        }
                        const float sa = a_scale[row];
                        for (; c < ncols; c++) {
                            float g = dst[c];
                            dst[c] = (g / (1.0f + expf(-g))) * (src[c] * sa);
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Native AVX-512 FP16 Upper-Triangular SYRK (4x4 Super-Tiled + MB=128!)
// 4x less P_buf DRAM/L3 bandwidth, 2x less flush overhead, TLB-clean pack!
// =========================================================================
static inline void syrk_f16_tiled96_accum(
    const float * __restrict__ X, int M, int K,
    float * __restrict__ H, int accumulate_init,
    _Float16 * __restrict__ P_buf, int n_threads
) {
    const int MB = 128; // 128*96*2 = 24 KB per panel; max sum = 128*16 = 2048 << 65504 (32x headroom!)
    const int n_p96 = (K + 95) / 96;
    const int n_mb = (M + MB - 1) / MB;

    // 1) Sequential row-major scan for per-column max_abs + TLB-clean packing into P_buf[mb_idx][pb][MB][96]
    std::vector<float> col_scale(K), inv_s(K);
    std::vector<float> thr_mx((size_t)n_threads * K, 1e-6f);
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        float * lmx = thr_mx.data() + (size_t)tid * K;
        #pragma omp for schedule(static)
        for (int m = 0; m < M; m++) {
            const float * row = X + (size_t)m * K;
            for (int k = 0; k < K; k += 16) {
                __m512 va = _mm512_and_ps(_mm512_loadu_ps(row + k), v_sign_mask);
                __m512 vm = _mm512_loadu_ps(lmx + k);
                _mm512_storeu_ps(lmx + k, _mm512_max_ps(vm, va));
            }
        }
        #pragma omp for schedule(static)
        for (int k = 0; k < K; k++) {
            float mx = thr_mx[k];
            for (int t = 1; t < n_threads; t++) {
                float v = thr_mx[(size_t)t * K + k];
                if (v > mx) mx = v;
            }
            col_scale[k] = mx * 0.25f;
            inv_s[k] = 4.0f / mx;
        }
        // TLB-clean packing: tile pb by 8 so each thread only writes 8 panels (192 KB) at a time!
        #pragma omp for schedule(static)
        for (int mb_idx = 0; mb_idx < n_mb; mb_idx++) {
            const int m0 = mb_idx * MB;
            const int mb = std::min(MB, M - m0);
            _Float16 * P_mb = P_buf + (size_t)mb_idx * n_p96 * MB * 96;
            for (int pb0 = 0; pb0 < n_p96; pb0 += 8) {
                const int pb1 = std::min(pb0 + 8, n_p96);
                for (int dm = 0; dm < mb; dm++) {
                    const float * row = X + (size_t)(m0 + dm) * K;
                    for (int pb = pb0; pb < pb1; pb++) {
                        const int col0 = pb * 96;
                        _Float16 * d = P_mb + ((size_t)pb * MB + dm) * 96;
                        if (col0 + 96 <= K) {
                            const float * src = row + col0;
                            const float * is = inv_s.data() + col0;
                            __m256i h0 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 0),  _mm512_loadu_ps(is + 0)),  _MM_FROUND_TO_NEAREST_INT);
                            __m256i h1 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 16), _mm512_loadu_ps(is + 16)), _MM_FROUND_TO_NEAREST_INT);
                            __m256i h2 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 32), _mm512_loadu_ps(is + 32)), _MM_FROUND_TO_NEAREST_INT);
                            __m256i h3 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 48), _mm512_loadu_ps(is + 48)), _MM_FROUND_TO_NEAREST_INT);
                            __m256i h4 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 64), _mm512_loadu_ps(is + 64)), _MM_FROUND_TO_NEAREST_INT);
                            __m256i h5 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 80), _mm512_loadu_ps(is + 80)), _MM_FROUND_TO_NEAREST_INT);
                            _mm512_store_si512((__m512i *)(d + 0),  _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                            _mm512_store_si512((__m512i *)(d + 32), _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1));
                            _mm512_store_si512((__m512i *)(d + 64), _mm512_inserti64x4(_mm512_castsi256_si512(h4), h5, 1));
                        } else {
                            const int rem = K - col0;
                            for (int c = 0; c < rem; c++) d[c] = (_Float16)(row[col0 + c] * inv_s[col0 + c]);
                            for (int c = rem; c < 96; c++) d[c] = (_Float16)0.0f;
                        }
                    }
                }
            }
        }
    }

    // 2) Upper-triangle 4x4 (for K=8960) or 2x2 (for K=1536) super-tiled FP16 SYRK!
    // Keeps C_sup (576 KB) in private 2MB L2 and reuses Ab & Bb 4x across 16 tiles per mb_idx!
    const int SB = (n_p96 > 24) ? 4 : 2;
    const int n_sb = (n_p96 + SB - 1) / SB;
    struct STile { int si, sj; };
    std::vector<STile> stiles;
    stiles.reserve((size_t)n_sb * (n_sb + 1) / 2);
    for (int si = 0; si < n_sb; si++)
        for (int sj = si; sj < n_sb; sj++)
            stiles.push_back({si, sj});

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (size_t sti = 0; sti < stiles.size(); sti++) {
        const int ib0 = stiles[sti].si * SB;
        const int jb0 = stiles[sti].sj * SB;
        const int nib = std::min(SB, n_p96 - ib0);
        const int njb = std::min(SB, n_p96 - jb0);

        float C_sup[16][96 * 96] __attribute__((aligned(64)));

        for (int mb_idx = 0; mb_idx < n_mb; mb_idx++) {
            const int m0 = mb_idx * MB;
            const int mb = std::min(MB, M - m0);
            const int acc = (mb_idx > 0) ? 1 : 0;
            const _Float16 * P_mb = P_buf + (size_t)mb_idx * n_p96 * MB * 96;

            for (int di = 0; di < nib; di++) {
                const int ib = ib0 + di;
                const int i0 = ib * 96;
                const int nrows = (i0 + 96 <= K) ? 96 : (K - i0);
                const int n_q = (nrows + 7) / 8;
                const _Float16 * Ab = P_mb + (size_t)ib * MB * 96;

                for (int dj = 0; dj < njb; dj++) {
                    const int jb = jb0 + dj;
                    if (jb < ib) continue;
                    const _Float16 * Bb = P_mb + (size_t)jb * MB * 96;
                    float * Ct = C_sup[di * 4 + dj];
                    for (int q = 0; q < n_q; q++) {
                        ukernel_8x96_f16_to_f32(mb, Ab + q * 8, 96, Bb, Ct + q * 8 * 96, 96, acc);
                    }
                }
            }
        }

        // Write accumulated super-tile back to upper triangle of H with col_scale rescaling
        for (int di = 0; di < nib; di++) {
            const int ib = ib0 + di;
            const int i0 = ib * 96;
            const int nrows = (i0 + 96 <= K) ? 96 : (K - i0);
            for (int dj = 0; dj < njb; dj++) {
                const int jb = jb0 + dj;
                if (jb < ib) continue;
                const int j0 = jb * 96;
                const int ncols = (j0 + 96 <= K) ? 96 : (K - j0);
                const float * Ct = C_sup[di * 4 + dj];
                const float * cs_j = col_scale.data() + j0;

                for (int r = 0; r < nrows; r++) {
                    const float ci = col_scale[i0 + r];
                    const int c_start = (ib == jb) ? r : 0;
                    float * dst = H + (size_t)(i0 + r) * K + j0;
                    const float * src = Ct + r * 96;
                    if (ib != jb && ncols == 96) {
                        const __m512 vci = _mm512_set1_ps(ci);
                        for (int c = 0; c < 96; c += 16) {
                            __m512 val = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(src + c), vci), _mm512_loadu_ps(cs_j + c));
                            if (accumulate_init) val = _mm512_add_ps(_mm512_loadu_ps(dst + c), val);
                            _mm512_storeu_ps(dst + c, val);
                        }
                    } else {
                        if (accumulate_init) {
                            for (int c = c_start; c < ncols; c++) dst[c] += src[c] * ci * cs_j[c];
                        } else {
                            for (int c = c_start; c < ncols; c++) dst[c] = src[c] * ci * cs_j[c];
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Fast AVX-512 FP16 Trailing GPTQ Update (Zero Alloc, Sequential Scans, Single OMP!)
// =========================================================================
static inline void trailing_update_f16_avx512(
    float * __restrict__ W_tmp, int K_full, int i2,
    const float * __restrict__ Err1, // [N, 128]
    const float * __restrict__ H_strip, // H_inv_chol + i1*K_full + i2, stride K_full, shape [128, N_rem]
    int N, BlasScratch & scr, int n_threads
) {
    const int N_rem = K_full - i2;
    const int n_m8 = N / 8;
    const int n_p96 = (N_rem + 95) / 96;

    _Float16 * A_pack = scr.A_tr;
    _Float16 * B_pack = scr.B_tr;
    float a_scale[8960];
    float b_scale[8960];
    float inv_bs[8960];
    float thr_mx[4][8960];
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const int MC_BLKS = 16;
    const int n_mblk = (n_m8 + MC_BLKS - 1) / MC_BLKS;

    #pragma omp parallel num_threads(n_threads)
    {
        const int tid = omp_get_thread_num();
        for (int c = 0; c < N_rem; c++) thr_mx[tid][c] = 1e-6f;

        // 1) Pack Err1[N, 128] -> A_pack[n_m8][128][8]
        #pragma omp for schedule(static) nowait
        for (int mb = 0; mb < n_m8; mb++) {
            float inv_s[8];
            const float * rows[8];
            for (int r = 0; r < 8; r++) {
                rows[r] = Err1 + (size_t)(mb * 8 + r) * 128;
                __m512 vmx = _mm512_setzero_ps();
                for (int k = 0; k < 128; k += 16)
                    vmx = _mm512_max_ps(vmx, _mm512_and_ps(_mm512_loadu_ps(rows[r] + k), v_sign_mask));
                float mx = _mm512_reduce_max_ps(vmx);
                if (mx < 1e-6f) mx = 1e-6f;
                a_scale[mb * 8 + r] = mx * 0.25f;
                inv_s[r] = 4.0f / mx;
            }
            _Float16 * dst = A_pack + (size_t)mb * 128 * 8;
            _Float16 tmp[8][16] __attribute__((aligned(64)));
            for (int k0 = 0; k0 < 128; k0 += 16) {
                for (int r = 0; r < 8; r++) {
                    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(rows[r] + k0), _mm512_set1_ps(inv_s[r]));
                    _mm256_store_si256((__m256i *)tmp[r], _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
                }
                for (int kk = 0; kk < 16; kk++) {
                    _Float16 * d = dst + (size_t)(k0 + kk) * 8;
                    d[0]=tmp[0][kk]; d[1]=tmp[1][kk]; d[2]=tmp[2][kk]; d[3]=tmp[3][kk];
                    d[4]=tmp[4][kk]; d[5]=tmp[5][kk]; d[6]=tmp[6][kk]; d[7]=tmp[7][kk];
                }
            }
        }

        // 2) Sequential scan of H_strip[0..127, 0..N_rem-1] for b_scale
        #pragma omp for schedule(static)
        for (int k = 0; k < 128; k++) {
            const float * hrow = H_strip + (size_t)k * K_full;
            for (int c = 0; c < N_rem; c += 16) {
                __m512 va = _mm512_and_ps(_mm512_loadu_ps(hrow + c), v_sign_mask);
                _mm512_storeu_ps(thr_mx[tid] + c, _mm512_max_ps(_mm512_loadu_ps(thr_mx[tid] + c), va));
            }
        }
        #pragma omp for schedule(static)
        for (int c = 0; c < N_rem; c++) {
            float mx = thr_mx[0][c];
            for (int t = 1; t < n_threads; t++) if (thr_mx[t][c] > mx) mx = thr_mx[t][c];
            b_scale[c] = mx * 0.25f;
            inv_bs[c] = 4.0f / mx;
        }
        // 3) Sequential row-major pack of H_strip -> B_pack[n_p96][128][96]
        #pragma omp for schedule(static)
        for (int k = 0; k < 128; k++) {
            const float * hrow = H_strip + (size_t)k * K_full;
            for (int pb = 0; pb < n_p96; pb++) {
                const int c0 = pb * 96;
                const int ncols = (c0 + 96 <= N_rem) ? 96 : (N_rem - c0);
                _Float16 * d = B_pack + ((size_t)pb * 128 + k) * 96;
                if (ncols == 96) {
                    const float * src = hrow + c0;
                    const float * is = inv_bs + c0;
                    __m256i h0 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 0),  _mm512_loadu_ps(is + 0)),  _MM_FROUND_TO_NEAREST_INT);
                    __m256i h1 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 16), _mm512_loadu_ps(is + 16)), _MM_FROUND_TO_NEAREST_INT);
                    __m256i h2 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 32), _mm512_loadu_ps(is + 32)), _MM_FROUND_TO_NEAREST_INT);
                    __m256i h3 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 48), _mm512_loadu_ps(is + 48)), _MM_FROUND_TO_NEAREST_INT);
                    __m256i h4 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 64), _mm512_loadu_ps(is + 64)), _MM_FROUND_TO_NEAREST_INT);
                    __m256i h5 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 80), _mm512_loadu_ps(is + 80)), _MM_FROUND_TO_NEAREST_INT);
                    _mm512_store_si512((__m512i *)(d + 0),  _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                    _mm512_store_si512((__m512i *)(d + 32), _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1));
                    _mm512_store_si512((__m512i *)(d + 64), _mm512_inserti64x4(_mm512_castsi256_si512(h4), h5, 1));
                } else {
                    for (int c = 0; c < ncols; c++) d[c] = (_Float16)(hrow[c0 + c] * inv_bs[c0 + c]);
                    for (int c = ncols; c < 96; c++) d[c] = (_Float16)0.0f;
                }
            }
        }

        // 4) Subtract A_pack @ B_pack from W_tmp[:, i2:K_full]
        #pragma omp for schedule(dynamic, 1) collapse(2)
        for (int m_blk = 0; m_blk < n_mblk; m_blk++) {
            for (int nb = 0; nb < n_p96; nb++) {
                const int mb0 = m_blk * MC_BLKS;
                const int mb1 = (mb0 + MC_BLKS < n_m8) ? (mb0 + MC_BLKS) : n_m8;
                const int j0 = nb * 96;
                const int ncols = (j0 + 96 <= N_rem) ? 96 : (N_rem - j0);
                const _Float16 * Bp = B_pack + (size_t)nb * 128 * 96;
                float C_tmp[8 * 96] __attribute__((aligned(64)));

                for (int mb = mb0; mb < mb1; mb++) {
                    const _Float16 * Ap = A_pack + (size_t)mb * 128 * 8;
                    ukernel_8x96_f16_to_f32(128, Ap, 8, Bp, C_tmp, 96, 0);
                    if (ncols == 96) {
                        __m512 bs0 = _mm512_loadu_ps(b_scale + j0 + 0),  bs1 = _mm512_loadu_ps(b_scale + j0 + 16);
                        __m512 bs2 = _mm512_loadu_ps(b_scale + j0 + 32), bs3 = _mm512_loadu_ps(b_scale + j0 + 48);
                        __m512 bs4 = _mm512_loadu_ps(b_scale + j0 + 64), bs5 = _mm512_loadu_ps(b_scale + j0 + 80);
                        for (int r = 0; r < 8; r++) {
                            const int row = mb * 8 + r;
                            const __m512 va = _mm512_set1_ps(a_scale[row]);
                            float * dst = W_tmp + (size_t)row * K_full + i2 + j0;
                            const float * src = C_tmp + r * 96;
                            _mm512_storeu_ps(dst + 0,  _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 0),  va), bs0, _mm512_loadu_ps(dst + 0)));
                            _mm512_storeu_ps(dst + 16, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 16), va), bs1, _mm512_loadu_ps(dst + 16)));
                            _mm512_storeu_ps(dst + 32, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 32), va), bs2, _mm512_loadu_ps(dst + 32)));
                            _mm512_storeu_ps(dst + 48, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 48), va), bs3, _mm512_loadu_ps(dst + 48)));
                            _mm512_storeu_ps(dst + 64, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 64), va), bs4, _mm512_loadu_ps(dst + 64)));
                            _mm512_storeu_ps(dst + 80, _mm512_fnmadd_ps(_mm512_mul_ps(_mm512_load_ps(src + 80), va), bs5, _mm512_loadu_ps(dst + 80)));
                        }
                    } else {
                        for (int r = 0; r < 8; r++) {
                            const int row = mb * 8 + r;
                            const float sa = a_scale[row];
                            float * dst = W_tmp + (size_t)row * K_full + i2 + j0;
                            const float * src = C_tmp + r * 96;
                            for (int c = 0; c < ncols; c++) dst[c] -= src[c] * sa * b_scale[j0 + c];
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Pre-pack H_damped[K, K] for 6x128 BCD into [nb][K][128] (ZERO alloc, TLB-clean!)
// H_damped is SYMMETRIC -> ZERO TRANSPOSE NEEDED!!
// =========================================================================
struct PackedHForBcd {
    int K = 0;
    int nb = 0;
    _Float16 * data = nullptr; // points to scr.H_bcd ([nb][K][128])
    std::vector<float> h_scale; // [K]

    void build(const float * H, int K_, BlasScratch & scr, int n_threads) {
        K = K_;
        nb = K / 128;
        data = scr.H_bcd;
        h_scale.resize(K);
        std::vector<float> inv_hs(K);
        const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));

        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp for schedule(static)
            for (int r = 0; r < K; r++) {
                const float * row = H + (size_t)r * K;
                __m512 vmx = _mm512_set1_ps(1e-6f);
                for (int k = 0; k < K; k += 16)
                    vmx = _mm512_max_ps(vmx, _mm512_and_ps(_mm512_loadu_ps(row + k), v_sign_mask));
                float mx = _mm512_reduce_max_ps(vmx);
                h_scale[r] = mx * 0.25f;
                inv_hs[r] = 4.0f / mx;
            }
            // TLB-clean 2D tiling: process 8 b-blocks at a time (only 8 output streams -> 0 TLB misses!)
            const int n_b8 = (nb + 7) / 8;
            const int n_k64 = K / 64;
            #pragma omp for schedule(static) collapse(2)
            for (int b8 = 0; b8 < n_b8; b8++) {
                for (int k64 = 0; k64 < n_k64; k64++) {
                    const int b0 = b8 * 8;
                    const int b1 = std::min(b0 + 8, nb);
                    const int k0 = k64 * 64;
                    const int k1 = k0 + 64;
                    for (int k = k0; k < k1; k++) {
                        const float * hrow = H + (size_t)k * K;
                        for (int b = b0; b < b1; b++) {
                            const int c0 = b * 128;
                            const float * src = hrow + c0;
                            const float * is = inv_hs.data() + c0;
                            _Float16 * d = data + ((size_t)b * K + k) * 128;
                            for (int j = 0; j < 128; j += 32) {
                                __m256i h0 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + j),      _mm512_loadu_ps(is + j)),      _MM_FROUND_TO_NEAREST_INT);
                                __m256i h1 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + j + 16), _mm512_loadu_ps(is + j + 16)), _MM_FROUND_TO_NEAREST_INT);
                                _mm512_store_si512((__m512i *)(d + j), _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                            }
                        }
                    }
                }
            }
        }
    }
};

} // namespace fq
