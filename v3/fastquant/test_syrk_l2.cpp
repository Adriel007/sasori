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

static inline void ukernel_8x96_f16(
    int K, const _Float16 * __restrict__ A, int lda,
    const _Float16 * __restrict__ B, // stride 96
    float * __restrict__ C, int ldc, int acc
) {
    __m512h c00=_mm512_setzero_ph(), c01=c00, c02=c00;
    __m512h c10=c00, c11=c00, c12=c00;
    __m512h c20=c00, c21=c00, c22=c00;
    __m512h c30=c00, c31=c00, c32=c00;
    __m512h c40=c00, c41=c00, c42=c00;
    __m512h c50=c00, c51=c00, c52=c00;
    __m512h c60=c00, c61=c00, c62=c00;
    __m512h c70=c00, c71=c00, c72=c00;
    const _Float16 * ap = A, * bp = B;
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
        ap += lda; bp += 96;
    }
    auto fl = [&](int r, __m512h v0, __m512h v1, __m512h v2) {
        float * dst = C + (size_t)r * ldc;
        __m512 f0 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v0));
        __m512 f1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v0, 1));
        __m512 f2 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v1));
        __m512 f3 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v1, 1));
        __m512 f4 = _mm512_cvtph_ps(_mm512_castsi512_si256((__m512i)v2));
        __m512 f5 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64((__m512i)v2, 1));
        if (acc) {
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
    fl(0,c00,c01,c02); fl(1,c10,c11,c12); fl(2,c20,c21,c22); fl(3,c30,c31,c32);
    fl(4,c40,c41,c42); fl(5,c50,c51,c52); fl(6,c60,c61,c62); fl(7,c70,c71,c72);
}

static void syrk_f16_tiled96(
    const float * __restrict__ X, int M, int K,
    const float * __restrict__ inv_s,
    float * __restrict__ H, int acc_init, int n_threads
) {
    const int MB = 128;
    const int n_p96 = (K + 95) / 96;
    _Float16 * P = nullptr;
    if (posix_memalign((void **)&P, 64, (size_t)n_p96 * M * 96 * sizeof(_Float16)) != 0) abort();

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int pb = 0; pb < n_p96; pb++) {
        _Float16 * dst = P + (size_t)pb * M * 96;
        const int col0 = pb * 96;
        if (col0 + 96 <= K) {
            __m512 s0 = _mm512_loadu_ps(inv_s + col0 + 0),  s1 = _mm512_loadu_ps(inv_s + col0 + 16);
            __m512 s2 = _mm512_loadu_ps(inv_s + col0 + 32), s3 = _mm512_loadu_ps(inv_s + col0 + 48);
            __m512 s4 = _mm512_loadu_ps(inv_s + col0 + 64), s5 = _mm512_loadu_ps(inv_s + col0 + 80);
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
                for (int c = 0; c < rem; c++) d[c] = (_Float16)(src[c] * inv_s[col0 + c]);
                for (int c = rem; c < 96; c++) d[c] = (_Float16)0.0f;
            }
        }
    }

    // Build flat upper-triangle tile list (ib <= jb)
    struct Tile { int ib, jb; };
    std::vector<Tile> tiles;
    tiles.reserve((size_t)n_p96 * (n_p96 + 1) / 2);
    for (int ib = 0; ib < n_p96; ib++)
        for (int jb = ib; jb < n_p96; jb++)
            tiles.push_back({ib, jb});

    #pragma omp parallel for num_threads(n_threads) schedule(static, 8)
    for (size_t ti = 0; ti < tiles.size(); ti++) {
        const int ib = tiles[ti].ib, jb = tiles[ti].jb;
        const int i0 = ib * 96, j0 = jb * 96;
        const int nrows = (i0 + 96 <= K) ? 96 : (K - i0);
        const int ncols = (j0 + 96 <= K) ? 96 : (K - j0);
        const _Float16 * Ap = P + (size_t)ib * M * 96;
        const _Float16 * Bp = P + (size_t)jb * M * 96;
        float C_tile[96 * 96] __attribute__((aligned(64)));
        memset(C_tile, 0, sizeof(C_tile));

        for (int m0 = 0; m0 < M; m0 += MB) {
            const int mb = (m0 + MB <= M) ? MB : (M - m0);
            const _Float16 * Ab = Ap + (size_t)m0 * 96;
            const _Float16 * Bb = Bp + (size_t)m0 * 96;
            for (int q = 0; q < (nrows + 7) / 8; q++) {
                ukernel_8x96_f16(mb, Ab + q * 8, 96, Bb, C_tile + q * 8 * 96, 96, 1);
            }
        }
        for (int r = 0; r < nrows; r++) {
            const int c_start = (ib == jb) ? r : 0;
            float * dst = H + (size_t)(i0 + r) * K + j0;
            const float * src = C_tile + r * 96;
            if (acc_init) {
                for (int c = c_start; c < ncols; c++) dst[c] += src[c];
            } else {
                for (int c = c_start; c < ncols; c++) dst[c] = src[c];
            }
        }
    }
    free(P);
}

int main() {
    setbuf(stdout, NULL);
    const int M = 4096, K = 8960;
    float * X = nullptr; float * H = nullptr;
    if (posix_memalign((void **)&X, 64, (size_t)M * K * sizeof(float)) != 0) abort();
    if (posix_memalign((void **)&H, 64, (size_t)K * K * sizeof(float)) != 0) abort();
    std::vector<float> inv_s(K, 1.0f);
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < M; i++)
        for (int j = 0; j < K; j++)
            X[(size_t)i * K + j] = 0.01f * (float)(((i * 13 + j * 7) % 19) - 9);
    syrk_f16_tiled96(X, 512, K, inv_s.data(), H, 0, 4);
    double t0 = now_s();
    for (int b = 0; b < 4; b++) syrk_f16_tiled96(X, M, K, inv_s.data(), H, b > 0, 4);
    double t1 = now_s();
    double flops = (double)K * K * (4.0 * M);
    printf("[TILED96 AVX512-FP16 SYRK] M=16384 K=8960: %.3fs (%.1f GFLOP/s, 28L=%.1fs) H[0]=%.3f\n",
           t1 - t0, (flops / 1e9) / (t1 - t0), 28.0 * (t1 - t0), H[0]);
    free(X); free(H);
    return 0;
}
