#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <vector>

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Pack X [M, K] (row-major FP32, M even, K % 16 == 0) into strips:
// P[kb * (M/2) * 16 + kp * 16 + j] = uint32_t pair (bf16(X[2*kp, 16*kb+j]), bf16(X[2*kp+1, 16*kb+j]))
static void pack_f32_to_bf16_strips16(
    const float * __restrict__ X, int M, int K, uint32_t * __restrict__ P, int n_threads
) {
    const int n_kb = K / 16;
    const int half_m = M / 2;
    static const int16_t idx_arr[32] __attribute__((aligned(64))) = {
        0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23,
        8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31
    };
    const __m512i idx = _mm512_load_si512((const __m512i *)idx_arr);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int kb = 0; kb < n_kb; kb++) {
        uint32_t * dst = P + (size_t)kb * half_m * 16;
        const int col0 = kb * 16;
        for (int kp = 0; kp < half_m; kp++) {
            const float * r0 = X + (size_t)(2 * kp) * K + col0;
            const float * r1 = X + (size_t)(2 * kp + 1) * K + col0;
            __m512 v0 = _mm512_loadu_ps(r0);
            __m512 v1 = _mm512_loadu_ps(r1);
            __m512bh b01 = _mm512_cvtne2ps_pbh(v1, v0);
            __m512i inter = _mm512_permutexvar_epi16(idx, (__m512i)b01);
            _mm512_store_si512((__m512i *)(dst + (size_t)kp * 16), inter);
        }
    }
}

// Microkernel 8x48: computes H[i0:i0+8, j0:j0+48] += A_strip[i_half] @ B_strips[jb..jb+2]^T
// A_ptr points to uint32_t pairs at stride 16 per kp, starting at row offset (0 or 8) inside strip
static inline void ukernel_8x48_bf16(
    int half_m,
    const uint32_t * __restrict__ A0, // stride 16 uint32_t per kp, reads [0..7]
    const uint32_t * __restrict__ B0, // stride 16 uint32_t per kp
    const uint32_t * __restrict__ B1,
    const uint32_t * __restrict__ B2,
    float * __restrict__ C, int ldc, int accumulate
) {
    __m512 c00, c01, c02, c10, c11, c12, c20, c21, c22, c30, c31, c32;
    __m512 c40, c41, c42, c50, c51, c52, c60, c61, c62, c70, c71, c72;
    if (accumulate) {
        c00 = _mm512_loadu_ps(C + 0*ldc + 0);  c01 = _mm512_loadu_ps(C + 0*ldc + 16); c02 = _mm512_loadu_ps(C + 0*ldc + 32);
        c10 = _mm512_loadu_ps(C + 1*ldc + 0);  c11 = _mm512_loadu_ps(C + 1*ldc + 16); c12 = _mm512_loadu_ps(C + 1*ldc + 32);
        c20 = _mm512_loadu_ps(C + 2*ldc + 0);  c21 = _mm512_loadu_ps(C + 2*ldc + 16); c22 = _mm512_loadu_ps(C + 2*ldc + 32);
        c30 = _mm512_loadu_ps(C + 3*ldc + 0);  c31 = _mm512_loadu_ps(C + 3*ldc + 16); c32 = _mm512_loadu_ps(C + 3*ldc + 32);
        c40 = _mm512_loadu_ps(C + 4*ldc + 0);  c41 = _mm512_loadu_ps(C + 4*ldc + 16); c42 = _mm512_loadu_ps(C + 4*ldc + 32);
        c50 = _mm512_loadu_ps(C + 5*ldc + 0);  c51 = _mm512_loadu_ps(C + 5*ldc + 16); c52 = _mm512_loadu_ps(C + 5*ldc + 32);
        c60 = _mm512_loadu_ps(C + 6*ldc + 0);  c61 = _mm512_loadu_ps(C + 6*ldc + 16); c62 = _mm512_loadu_ps(C + 6*ldc + 32);
        c70 = _mm512_loadu_ps(C + 7*ldc + 0);  c71 = _mm512_loadu_ps(C + 7*ldc + 16); c72 = _mm512_loadu_ps(C + 7*ldc + 32);
    } else {
        c00 = c01 = c02 = c10 = c11 = c12 = c20 = c21 = c22 = c30 = c31 = c32 = _mm512_setzero_ps();
        c40 = c41 = c42 = c50 = c51 = c52 = c60 = c61 = c62 = c70 = c71 = c72 = _mm512_setzero_ps();
    }

    for (int kp = 0; kp < half_m; kp++) {
        __m512bh b0 = (__m512bh)_mm512_load_si512((const __m512i *)(B0 + (size_t)kp * 16));
        __m512bh b1 = (__m512bh)_mm512_load_si512((const __m512i *)(B1 + (size_t)kp * 16));
        __m512bh b2 = (__m512bh)_mm512_load_si512((const __m512i *)(B2 + (size_t)kp * 16));
        const uint32_t * ap = A0 + (size_t)kp * 16;

        __m512bh a;
        a = (__m512bh)_mm512_set1_epi32((int)ap[0]);
        c00 = _mm512_dpbf16_ps(c00, a, b0); c01 = _mm512_dpbf16_ps(c01, a, b1); c02 = _mm512_dpbf16_ps(c02, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[1]);
        c10 = _mm512_dpbf16_ps(c10, a, b0); c11 = _mm512_dpbf16_ps(c11, a, b1); c12 = _mm512_dpbf16_ps(c12, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[2]);
        c20 = _mm512_dpbf16_ps(c20, a, b0); c21 = _mm512_dpbf16_ps(c21, a, b1); c22 = _mm512_dpbf16_ps(c22, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[3]);
        c30 = _mm512_dpbf16_ps(c30, a, b0); c31 = _mm512_dpbf16_ps(c31, a, b1); c32 = _mm512_dpbf16_ps(c32, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[4]);
        c40 = _mm512_dpbf16_ps(c40, a, b0); c41 = _mm512_dpbf16_ps(c41, a, b1); c42 = _mm512_dpbf16_ps(c42, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[5]);
        c50 = _mm512_dpbf16_ps(c50, a, b0); c51 = _mm512_dpbf16_ps(c51, a, b1); c52 = _mm512_dpbf16_ps(c52, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[6]);
        c60 = _mm512_dpbf16_ps(c60, a, b0); c61 = _mm512_dpbf16_ps(c61, a, b1); c62 = _mm512_dpbf16_ps(c62, a, b2);
        a = (__m512bh)_mm512_set1_epi32((int)ap[7]);
        c70 = _mm512_dpbf16_ps(c70, a, b0); c71 = _mm512_dpbf16_ps(c71, a, b1); c72 = _mm512_dpbf16_ps(c72, a, b2);
    }

    _mm512_storeu_ps(C + 0*ldc + 0, c00); _mm512_storeu_ps(C + 0*ldc + 16, c01); _mm512_storeu_ps(C + 0*ldc + 32, c02);
    _mm512_storeu_ps(C + 1*ldc + 0, c10); _mm512_storeu_ps(C + 1*ldc + 16, c11); _mm512_storeu_ps(C + 1*ldc + 32, c12);
    _mm512_storeu_ps(C + 2*ldc + 0, c20); _mm512_storeu_ps(C + 2*ldc + 16, c21); _mm512_storeu_ps(C + 2*ldc + 32, c22);
    _mm512_storeu_ps(C + 3*ldc + 0, c30); _mm512_storeu_ps(C + 3*ldc + 16, c31); _mm512_storeu_ps(C + 3*ldc + 32, c32);
    _mm512_storeu_ps(C + 4*ldc + 0, c40); _mm512_storeu_ps(C + 4*ldc + 16, c41); _mm512_storeu_ps(C + 4*ldc + 32, c42);
    _mm512_storeu_ps(C + 5*ldc + 0, c50); _mm512_storeu_ps(C + 5*ldc + 16, c51); _mm512_storeu_ps(C + 5*ldc + 32, c52);
    _mm512_storeu_ps(C + 6*ldc + 0, c60); _mm512_storeu_ps(C + 6*ldc + 16, c61); _mm512_storeu_ps(C + 6*ldc + 32, c62);
    _mm512_storeu_ps(C + 7*ldc + 0, c70); _mm512_storeu_ps(C + 7*ldc + 16, c71); _mm512_storeu_ps(C + 7*ldc + 32, c72);
}

static inline void ukernel_8x16_bf16(
    int half_m,
    const uint32_t * __restrict__ A0,
    const uint32_t * __restrict__ B0,
    float * __restrict__ C, int ldc, int accumulate
) {
    __m512 c0, c1, c2, c3, c4, c5, c6, c7;
    if (accumulate) {
        c0 = _mm512_loadu_ps(C + 0*ldc); c1 = _mm512_loadu_ps(C + 1*ldc);
        c2 = _mm512_loadu_ps(C + 2*ldc); c3 = _mm512_loadu_ps(C + 3*ldc);
        c4 = _mm512_loadu_ps(C + 4*ldc); c5 = _mm512_loadu_ps(C + 5*ldc);
        c6 = _mm512_loadu_ps(C + 6*ldc); c7 = _mm512_loadu_ps(C + 7*ldc);
    } else {
        c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = _mm512_setzero_ps();
    }
    for (int kp = 0; kp < half_m; kp++) {
        __m512bh b0 = (__m512bh)_mm512_load_si512((const __m512i *)(B0 + (size_t)kp * 16));
        const uint32_t * ap = A0 + (size_t)kp * 16;
        c0 = _mm512_dpbf16_ps(c0, (__m512bh)_mm512_set1_epi32((int)ap[0]), b0);
        c1 = _mm512_dpbf16_ps(c1, (__m512bh)_mm512_set1_epi32((int)ap[1]), b0);
        c2 = _mm512_dpbf16_ps(c2, (__m512bh)_mm512_set1_epi32((int)ap[2]), b0);
        c3 = _mm512_dpbf16_ps(c3, (__m512bh)_mm512_set1_epi32((int)ap[3]), b0);
        c4 = _mm512_dpbf16_ps(c4, (__m512bh)_mm512_set1_epi32((int)ap[4]), b0);
        c5 = _mm512_dpbf16_ps(c5, (__m512bh)_mm512_set1_epi32((int)ap[5]), b0);
        c6 = _mm512_dpbf16_ps(c6, (__m512bh)_mm512_set1_epi32((int)ap[6]), b0);
        c7 = _mm512_dpbf16_ps(c7, (__m512bh)_mm512_set1_epi32((int)ap[7]), b0);
    }
    _mm512_storeu_ps(C + 0*ldc, c0); _mm512_storeu_ps(C + 1*ldc, c1);
    _mm512_storeu_ps(C + 2*ldc, c2); _mm512_storeu_ps(C + 3*ldc, c3);
    _mm512_storeu_ps(C + 4*ldc, c4); _mm512_storeu_ps(C + 5*ldc, c5);
    _mm512_storeu_ps(C + 6*ldc, c6); _mm512_storeu_ps(C + 7*ldc, c7);
}

// Compute upper triangle of H[K, K] += X[M, K]^T @ X[M, K] in blocks of MB tokens
static void syrk_bf16_upper_f32(
    const float * __restrict__ X, int M, int K, float * __restrict__ H, int accumulate_init, int n_threads
) {
    const int MB = 512; // half_m = 256 -> each strip is 256*64 = 16 KB (fits in L1d!)
    const int n_kb = K / 16;
    const size_t strip_sz = (size_t)(MB / 2) * 16;
    uint32_t * P = nullptr;
    posix_memalign((void **)&P, 64, (size_t)n_kb * strip_sz * sizeof(uint32_t));

    // Precompute upper-triangle tile list (ib_block of 4 strips = 64 rows, jb_block of 3 strips = 48 cols)
    // Simpler: parallelize over row-strips ib = 0..n_kb-1 with dynamic schedule!
    for (int m0 = 0; m0 < M; m0 += MB) {
        const int mb = (m0 + MB <= M) ? MB : (M - m0);
        const int half_m = mb / 2;
        pack_f32_to_bf16_strips16(X + (size_t)m0 * K, mb, K, P, n_threads);
        const int acc = (m0 > 0) || accumulate_init;

        #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 2)
        for (int ib = 0; ib < n_kb; ib++) {
            const uint32_t * A_strip = P + (size_t)ib * half_m * 16;
            const int i0 = ib * 16;
            int jb = ib;
            // Do diagonal strip first (8x16 x2)
            for (int h = 0; h < 2; h++) {
                ukernel_8x16_bf16(half_m, A_strip + h * 8,
                                  P + (size_t)jb * half_m * 16,
                                  H + (size_t)(i0 + h * 8) * K + jb * 16, K, acc);
            }
            jb++;
            // Groups of 3 strips (48 cols)
            for (; jb + 3 <= n_kb; jb += 3) {
                const uint32_t * B0 = P + (size_t)(jb + 0) * half_m * 16;
                const uint32_t * B1 = P + (size_t)(jb + 1) * half_m * 16;
                const uint32_t * B2 = P + (size_t)(jb + 2) * half_m * 16;
                ukernel_8x48_bf16(half_m, A_strip + 0, B0, B1, B2,
                                  H + (size_t)(i0 + 0) * K + jb * 16, K, acc);
                ukernel_8x48_bf16(half_m, A_strip + 8, B0, B1, B2,
                                  H + (size_t)(i0 + 8) * K + jb * 16, K, acc);
            }
            for (; jb < n_kb; jb++) {
                const uint32_t * B0 = P + (size_t)jb * half_m * 16;
                ukernel_8x16_bf16(half_m, A_strip + 0, B0, H + (size_t)(i0 + 0) * K + jb * 16, K, acc);
                ukernel_8x16_bf16(half_m, A_strip + 8, B0, H + (size_t)(i0 + 8) * K + jb * 16, K, acc);
            }
        }
    }
    free(P);
}

int main() {
    setbuf(stdout, NULL);
    // 1. Test our custom AVX-512 VDPBF16PS SYRK on M=4096, K=8960 (x4 = 16384 tokens)
    const int M = 4096, K = 8960;
    float * X = nullptr;
    float * H = nullptr;
    posix_memalign((void **)&X, 64, (size_t)M * K * sizeof(float));
    posix_memalign((void **)&H, 64, (size_t)K * K * sizeof(float));
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            X[(size_t)i * K + j] = 0.01f * (float)(((i * 13 + j * 7) % 19) - 9);
        }
    }
    memset(H, 0, (size_t)K * K * sizeof(float));
    // Warmup
    syrk_bf16_upper_f32(X, 512, K, H, 0, 4);

    double t0 = now_s();
    for (int b = 0; b < 4; b++) {
        syrk_bf16_upper_f32(X, M, K, H, b > 0 ? 1 : 0, 4);
    }
    double t1 = now_s();
    double flops_1L = (double)K * K * (4.0 * M); // upper triangle = 0.5 * 2 * K^2 * M_tot
    printf("[Custom VDPBF16PS SYRK] M=16384 K=8960: %.3fs (%.1f GFLOP/s, 28L=%.1fs) H[0,0]=%.4f\n",
           t1 - t0, (flops_1L / 1e9) / (t1 - t0), 28.0 * (t1 - t0), H[0]);

    // Verify accuracy vs exact FP32 dot for first 16x16 block
    double max_rel = 0.0;
    for (int i = 0; i < 16; i++) {
        for (int j = i; j < 16; j++) {
            double ref = 0.0;
            for (int r = 0; r < M; r++) ref += (double)X[(size_t)r * K + i] * (double)X[(size_t)r * K + j];
            ref *= 4.0;
            double got = H[(size_t)i * K + j];
            double rel = fabs(got - ref) / (fabs(ref) + 1e-6);
            if (rel > max_rel) max_rel = rel;
        }
    }
    printf("  SYRK 16x16 upper-tri max_rel_err vs FP64 ref = %.6e\n", max_rel);

    // 2. Test MKL from libtorch_cpu.so properly!
    void * h_mkl = dlopen("/home/antigravity/sasori_research/.venv/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so", RTLD_LAZY);
    if (!h_mkl) {
        printf("[MKL] dlopen failed: %s\n", dlerror());
    } else {
        using spotrf_fn = void (*)(const char*, const int*, float*, const int*, int*);
        using strtri_fn = void (*)(const char*, const char*, const int*, float*, const int*, int*);
        using bf16_gemm_fn = void (*)(int, int, int, int, int, int, float, const uint16_t*, int, const uint16_t*, int, float, float*, int);
        auto spotrf = (spotrf_fn)dlsym(h_mkl, "mkl_lapack_spotrf");
        auto strtri = (strtri_fn)dlsym(h_mkl, "mkl_lapack_strtri");
        auto bf16_gemm = (bf16_gemm_fn)dlsym(h_mkl, "cblas_gemm_bf16bf16f32");

        // Prepare SPD H
        #pragma omp parallel for num_threads(4)
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) {
                H[(size_t)i * K + j] = (i == j) ? 10.0f : (0.0001f * ((i + j) % 7 - 3));
            }
        }
        int n = K, info = 0;
        double ts0 = now_s();
        spotrf("U", &n, H, &n, &info);
        double ts1 = now_s();
        strtri("U", "N", &n, H, &n, &info);
        double ts2 = now_s();
        printf("[MKL] 8960 spotrf=%.3fs strtri=%.3fs total=%.3fs (28L=%.1fs) info=%d\n",
               ts1 - ts0, ts2 - ts1, ts2 - ts0, 28.0 * (ts2 - ts0), info);

        if (bf16_gemm) {
            int bm = 8960, bn = 4096, bk = 1536;
            std::vector<uint16_t> Xb((size_t)bn * bk, 0x3dcc), Wb((size_t)bm * bk, 0x3dcc);
            std::vector<float> Y((size_t)bn * bm, 0.0f);
            bf16_gemm(101, 111, 112, bn, bm, bk, 1.0f, Xb.data(), bk, Wb.data(), bk, 0.0f, Y.data(), bm);
            double tb0 = now_s();
            bf16_gemm(101, 111, 112, bn, bm, bk, 1.0f, Xb.data(), bk, Wb.data(), bk, 0.0f, Y.data(), bm);
            double tb1 = now_s();
            double gflops = 2.0 * bm * bn * bk / 1e9;
            printf("[MKL] BF16 GEMM 4096x8960x1536: %.3fs (%.1f GFLOP/s) Y[0]=%.4f\n",
                   tb1 - tb0, gflops / (tb1 - tb0), Y[0]);
        }
    }

    free(X);
    free(H);
    return 0;
}
