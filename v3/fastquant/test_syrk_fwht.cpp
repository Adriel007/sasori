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

// =========================================================================
// 1. AVX-512 In-place 128-point Normalized Sylvester Walsh-Hadamard Transform
//    128 floats = 8 ZMM registers (v0..v7). ZERO memory traffic during 7 stages!
// =========================================================================
static inline void fwht128_f32_avx512(float * __restrict__ x) {
    __m512 v0 = _mm512_loadu_ps(x + 0);
    __m512 v1 = _mm512_loadu_ps(x + 16);
    __m512 v2 = _mm512_loadu_ps(x + 32);
    __m512 v3 = _mm512_loadu_ps(x + 48);
    __m512 v4 = _mm512_loadu_ps(x + 64);
    __m512 v5 = _mm512_loadu_ps(x + 80);
    __m512 v6 = _mm512_loadu_ps(x + 96);
    __m512 v7 = _mm512_loadu_ps(x + 112);

    // Stage 1 (stride 1): pairs (0,1), (2,3), ...
    // Within each ZMM: swap adjacent floats via shuffle(0xB1), xor signs on odd lanes
    const __m512i sign1 = _mm512_set_epi32(
        0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0,
        0x80000000, 0, 0x80000000, 0, 0x80000000, 0, 0x80000000, 0);
    const __m512i sign2 = _mm512_set_epi32(
        0x80000000, 0x80000000, 0, 0, 0x80000000, 0x80000000, 0, 0,
        0x80000000, 0x80000000, 0, 0, 0x80000000, 0x80000000, 0, 0);
    const __m512i sign4 = _mm512_set_epi32(
        0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0,
        0x80000000, 0x80000000, 0x80000000, 0x80000000, 0, 0, 0, 0);
    const __m512i sign8 = _mm512_set_epi32(
        0x80000000, 0x80000000, 0x80000000, 0x80000000,
        0x80000000, 0x80000000, 0x80000000, 0x80000000,
        0, 0, 0, 0, 0, 0, 0, 0);

    auto stage14 = [&](__m512 v) -> __m512 {
        // Stride 1: even gets v[2k]+v[2k+1], odd gets v[2k]-v[2k+1]
        // Note: xor(v, sign1) negates odd lanes -> swap(v) + xor(v, sign1) gives:
        //   even: v[2k+1] + v[2k], odd: v[2k] - v[2k+1] !! EXACT!!
        __m512 s = _mm512_permute_ps(v, 0xB1);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign1)));
        // Stride 2: swap pairs of 2 (0x4E = [2,3,0,1])
        s = _mm512_permute_ps(v, 0x4E);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign2)));
        // Stride 4: swap 128-bit halves inside 256-bit lanes -> shuffle_f32x4(v, v, 0xB1)
        s = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign4)));
        // Stride 8: swap 256-bit halves -> shuffle_f32x4(v, v, 0x4E)
        s = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign8)));
        return v;
    };

    v0 = stage14(v0); v1 = stage14(v1); v2 = stage14(v2); v3 = stage14(v3);
    v4 = stage14(v4); v5 = stage14(v5); v6 = stage14(v6); v7 = stage14(v7);

    // Stage 5 (stride 16)
    __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
    __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
    __m512 t4 = _mm512_add_ps(v4, v5), t5 = _mm512_sub_ps(v4, v5);
    __m512 t6 = _mm512_add_ps(v6, v7), t7 = _mm512_sub_ps(v6, v7);

    // Stage 6 (stride 32)
    v0 = _mm512_add_ps(t0, t2); v2 = _mm512_sub_ps(t0, t2);
    v1 = _mm512_add_ps(t1, t3); v3 = _mm512_sub_ps(t1, t3);
    v4 = _mm512_add_ps(t4, t6); v6 = _mm512_sub_ps(t4, t6);
    v5 = _mm512_add_ps(t5, t7); v7 = _mm512_sub_ps(t5, t7);

    // Stage 7 (stride 64) + scale by 1/sqrt(128)
    const __m512 inv_s = _mm512_set1_ps(0.08838834764831845f);
    _mm512_storeu_ps(x + 0,   _mm512_mul_ps(_mm512_add_ps(v0, v4), inv_s));
    _mm512_storeu_ps(x + 16,  _mm512_mul_ps(_mm512_add_ps(v1, v5), inv_s));
    _mm512_storeu_ps(x + 32,  _mm512_mul_ps(_mm512_add_ps(v2, v6), inv_s));
    _mm512_storeu_ps(x + 48,  _mm512_mul_ps(_mm512_add_ps(v3, v7), inv_s));
    _mm512_storeu_ps(x + 64,  _mm512_mul_ps(_mm512_sub_ps(v0, v4), inv_s));
    _mm512_storeu_ps(x + 80,  _mm512_mul_ps(_mm512_sub_ps(v1, v5), inv_s));
    _mm512_storeu_ps(x + 96,  _mm512_mul_ps(_mm512_sub_ps(v2, v6), inv_s));
    _mm512_storeu_ps(x + 112, _mm512_mul_ps(_mm512_sub_ps(v3, v7), inv_s));
}

// In-place rotate_hessian: H = 0.5 * (H_rot + H_rot^T) where H_rot = H128 D_s H D_s H128
static void rotate_hessian_fwht_inplace(float * __restrict__ H, const float * __restrict__ signs, int K, int n_threads) {
    const int nb = K / 128;
    // 1) Apply signs on both axes + row FWHT
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        float * row = H + (size_t)i * K;
        const __m512 vsi = _mm512_set1_ps(signs[i]);
        for (int b = 0; b < nb; b++) {
            float * blk = row + b * 128;
            for (int j = 0; j < 128; j += 16) {
                __m512 v = _mm512_loadu_ps(blk + j);
                __m512 vs = _mm512_mul_ps(vsi, _mm512_loadu_ps(signs + b * 128 + j));
                _mm512_storeu_ps(blk + j, _mm512_mul_ps(v, vs));
            }
            fwht128_f32_avx512(blk);
        }
    }
    // 2) In-place blocked transpose (32x32 tiles)
    const int TB = 32;
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4)
    for (int bi = 0; bi < K; bi += TB) {
        // Diagonal tile
        for (int i = bi; i < bi + TB && i < K; i++) {
            for (int j = i + 1; j < bi + TB && j < K; j++) {
                float tmp = H[(size_t)i * K + j];
                H[(size_t)i * K + j] = H[(size_t)j * K + i];
                H[(size_t)j * K + i] = tmp;
            }
        }
        // Off-diagonal tiles
        for (int bj = bi + TB; bj < K; bj += TB) {
            for (int i = bi; i < bi + TB; i++) {
                float * ri = H + (size_t)i * K + bj;
                for (int j = 0; j < TB; j++) {
                    float * rj = H + (size_t)(bj + j) * K + i;
                    float tmp = ri[j];
                    ri[j] = *rj;
                    *rj = tmp;
                }
            }
        }
    }
    // 3) Row FWHT on transposed matrix (= column FWHT!)
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        float * row = H + (size_t)i * K;
        for (int b = 0; b < nb; b++) {
            fwht128_f32_avx512(row + b * 128);
        }
    }
    // 4) Symmetrize H = 0.5 * (H + H^T) in-place (note H^T vs H is identical after symmetrizing!)
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4)
    for (int bi = 0; bi < K; bi += TB) {
        for (int i = bi; i < bi + TB && i < K; i++) {
            for (int j = i + 1; j < bi + TB && j < K; j++) {
                float avg = 0.5f * (H[(size_t)i * K + j] + H[(size_t)j * K + i]);
                H[(size_t)i * K + j] = avg;
                H[(size_t)j * K + i] = avg;
            }
        }
        for (int bj = bi + TB; bj < K; bj += TB) {
            for (int i = bi; i < bi + TB; i++) {
                float * ri = H + (size_t)i * K + bj;
                for (int j = 0; j < TB; j++) {
                    float * rj = H + (size_t)(bj + j) * K + i;
                    float avg = 0.5f * (ri[j] + *rj);
                    ri[j] = avg;
                    *rj = avg;
                }
            }
        }
    }
}

// =========================================================================
// 2. P8 + P96 AVX-512 FP16 SYRK (lda = 8!)
// =========================================================================
static inline void ukernel_8x96_f16_lda8(
    int K,
    const _Float16 * __restrict__ A, // [K][8]
    const _Float16 * __restrict__ B, // [K][96]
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
        ap += 8;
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

static void syrk_f16_p8p96_upper_f32(
    const float * __restrict__ X, int M, int K,
    const float * __restrict__ inv_col_scale,
    float * __restrict__ H, int accumulate_init, int n_threads
) {
    const int MB = 128;
    const int n_p96 = (K + 95) / 96;
    const int n_p8 = (K + 7) / 8;
    _Float16 * P96 = nullptr;
    _Float16 * P8  = nullptr;
    if (posix_memalign((void **)&P96, 64, (size_t)n_p96 * M * 96 * sizeof(_Float16)) != 0) abort();
    if (posix_memalign((void **)&P8,  64, (size_t)n_p8  * M * 8  * sizeof(_Float16)) != 0) abort();

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int pb = 0; pb < n_p96; pb++) {
        _Float16 * dst96 = P96 + (size_t)pb * M * 96;
        const int col0 = pb * 96;
        const int p8_base = pb * 12;
        if (col0 + 96 <= K) {
            __m512 s0 = _mm512_loadu_ps(inv_col_scale + col0 + 0);
            __m512 s1 = _mm512_loadu_ps(inv_col_scale + col0 + 16);
            __m512 s2 = _mm512_loadu_ps(inv_col_scale + col0 + 32);
            __m512 s3 = _mm512_loadu_ps(inv_col_scale + col0 + 48);
            __m512 s4 = _mm512_loadu_ps(inv_col_scale + col0 + 64);
            __m512 s5 = _mm512_loadu_ps(inv_col_scale + col0 + 80);
            for (int m = 0; m < M; m++) {
                const float * src = X + (size_t)m * K + col0;
                _Float16 * d = dst96 + (size_t)m * 96;
                __m256i h0 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 0),  s0), _MM_FROUND_TO_NEAREST_INT);
                __m256i h1 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 16), s1), _MM_FROUND_TO_NEAREST_INT);
                __m256i h2 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 32), s2), _MM_FROUND_TO_NEAREST_INT);
                __m256i h3 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 48), s3), _MM_FROUND_TO_NEAREST_INT);
                __m256i h4 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 64), s4), _MM_FROUND_TO_NEAREST_INT);
                __m256i h5 = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_loadu_ps(src + 80), s5), _MM_FROUND_TO_NEAREST_INT);
                _mm512_store_si512((__m512i *)(d + 0),  _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1));
                _mm512_store_si512((__m512i *)(d + 32), _mm512_inserti64x4(_mm512_castsi256_si512(h2), h3, 1));
                _mm512_store_si512((__m512i *)(d + 64), _mm512_inserti64x4(_mm512_castsi256_si512(h4), h5, 1));
                for (int q = 0; q < 12; q++) {
                    memcpy(P8 + (size_t)(p8_base + q) * M * 8 + (size_t)m * 8, d + q * 8, 16);
                }
            }
        } else {
            const int rem = K - col0;
            const int n_q = (rem + 7) / 8;
            for (int m = 0; m < M; m++) {
                const float * src = X + (size_t)m * K + col0;
                _Float16 * d = dst96 + (size_t)m * 96;
                for (int c = 0; c < rem; c++) d[c] = (_Float16)(src[c] * inv_col_scale[col0 + c]);
                for (int c = rem; c < 96; c++) d[c] = (_Float16)0.0f;
                for (int q = 0; q < n_q; q++) {
                    memcpy(P8 + (size_t)(p8_base + q) * M * 8 + (size_t)m * 8, d + q * 8, 16);
                }
            }
        }
    }

    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (int jb = n_p96 - 1; jb >= 0; jb--) {
        const int j0 = jb * 96;
        const int ncols = (j0 + 96 <= K) ? 96 : (K - j0);
        const int n_rows = j0 + ncols;
        const int n_i8 = (n_rows + 7) / 8;
        const _Float16 * Bp = P96 + (size_t)jb * M * 96;

        float * H_col = nullptr;
        if (posix_memalign((void **)&H_col, 64, (size_t)n_i8 * 8 * 96 * sizeof(float)) != 0) abort();
        memset(H_col, 0, (size_t)n_i8 * 8 * 96 * sizeof(float));

        for (int m0 = 0; m0 < M; m0 += MB) {
            const int mb = (m0 + MB <= M) ? MB : (M - m0);
            const _Float16 * B_blk = Bp + (size_t)m0 * 96;
            for (int i8 = 0; i8 < n_i8; i8++) {
                const _Float16 * A_blk = P8 + (size_t)i8 * M * 8 + (size_t)m0 * 8;
                ukernel_8x96_f16_lda8(mb, A_blk, B_blk, H_col + (size_t)i8 * 8 * 96, 96, 1);
            }
        }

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
    free(P96);
    free(P8);
}

int main() {
    setbuf(stdout, NULL);
    // 1. Test FWHT correctness + speed on 8960x8960
    {
        // First verify 128-point FWHT against exact Sylvester H128 matrix!
        std::vector<float> H128(128 * 128, 0.0f);
        H128[0] = 1.0f;
        for (int sz = 1; sz < 128; sz <<= 1) {
            for (int i = 0; i < sz; i++) {
                for (int j = 0; j < sz; j++) {
                    float v = H128[i * 128 + j];
                    H128[i * 128 + (j + sz)] = v;
                    H128[(i + sz) * 128 + j] = v;
                    H128[(i + sz) * 128 + (j + sz)] = -v;
                }
            }
        }
        float inv_s = 1.0f / sqrtf(128.0f);
        for (auto & v : H128) v *= inv_s;

        std::vector<float> x(128), y_ref(128, 0.0f), y_got(128);
        for (int i = 0; i < 128; i++) x[i] = sinf(0.37f * i + 1.1f);
        for (int i = 0; i < 128; i++)
            for (int j = 0; j < 128; j++) y_ref[i] += H128[i * 128 + j] * x[j];
        y_got = x;
        fwht128_f32_avx512(y_got.data());
        float max_diff = 0.0f;
        for (int i = 0; i < 128; i++) max_diff = fmaxf(max_diff, fabsf(y_got[i] - y_ref[i]));
        printf("[FWHT128 unit] max_abs_diff vs dense H128 = %.3e\n", max_diff);

        // Speed on K=8960
        const int K = 8960;
        std::vector<float> H((size_t)K * K, 0.1f), signs(K, 1.0f);
        for (int i = 0; i < K; i++) signs[i] = (i & 1) ? -1.0f : 1.0f;
        rotate_hessian_fwht_inplace(H.data(), signs.data(), K, 4); // warmup
        double t0 = now_s();
        rotate_hessian_fwht_inplace(H.data(), signs.data(), K, 4);
        double t1 = now_s();
        printf("[FWHT 8960x8960] %.3fs/layer (28L = %.2fs!)\n", t1 - t0, 28.0 * (t1 - t0));
    }

    // 2. Test P8+P96 FP16 SYRK on M=16384, K=8960
    {
        const int M = 4096, K = 8960;
        float * X = nullptr; float * H = nullptr;
        if (posix_memalign((void **)&X, 64, (size_t)M * K * sizeof(float)) != 0) abort();
        if (posix_memalign((void **)&H, 64, (size_t)K * K * sizeof(float)) != 0) abort();
        std::vector<float> inv_col_scale(K, 1.0f);
        #pragma omp parallel for num_threads(4)
        for (int i = 0; i < M; i++)
            for (int j = 0; j < K; j++)
                X[(size_t)i * K + j] = 0.01f * (float)(((i * 13 + j * 7) % 19) - 9);
        syrk_f16_p8p96_upper_f32(X, 512, K, inv_col_scale.data(), H, 0, 4);
        double t0 = now_s();
        for (int b = 0; b < 4; b++)
            syrk_f16_p8p96_upper_f32(X, M, K, inv_col_scale.data(), H, b > 0, 4);
        double t1 = now_s();
        double flops = (double)K * K * (4.0 * M);
        printf("[P8+P96 AVX512-FP16 SYRK] M=16384 K=8960: %.3fs (%.1f GFLOP/s, 28L=%.1fs) H[0]=%.3f\n",
               t1 - t0, (flops / 1e9) / (t1 - t0), 28.0 * (t1 - t0), H[0]);
        free(X); free(H);
    }
    return 0;
}
