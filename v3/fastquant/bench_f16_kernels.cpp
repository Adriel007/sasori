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

// Microkernel 6x96 in AVX-512 FP16: 6 rows x 3 ZMM (96 FP16 cols) = 18 ZMM accumulators!
// Wait: 8x96 = 8 rows x 3 ZMM (96 FP16 cols) = 24 ZMM accumulators + 3 B ZMM + 1 A ZMM = 28 ZMM (< 32)!
// A is [MR, K] or [K, MR] (packed [K][8] fp16 so A[k*8 + r] is contiguous 16B)
// B is [K][96] fp16 (3 consecutive ZMM loads per k)
// Accumulates for K steps in FP16, then converts & adds to FP32 C[8, 96]!
static inline void ukernel_8x96_f16_to_f32(
    int K,
    const _Float16 * __restrict__ A, // [K][8]
    const _Float16 * __restrict__ B0, // [K][32]
    const _Float16 * __restrict__ B1, // [K][32]
    const _Float16 * __restrict__ B2, // [K][32]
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

    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(B0 + (size_t)k * 32);
        const __m512h b1 = _mm512_load_ph(B1 + (size_t)k * 32);
        const __m512h b2 = _mm512_load_ph(B2 + (size_t)k * 32);
        const _Float16 * ap = A + (size_t)k * 8;
        __m512h a;
        a = _mm512_set1_ph(ap[0]); c00 = _mm512_fmadd_ph(a, b0, c00); c01 = _mm512_fmadd_ph(a, b1, c01); c02 = _mm512_fmadd_ph(a, b2, c02);
        a = _mm512_set1_ph(ap[1]); c10 = _mm512_fmadd_ph(a, b0, c10); c11 = _mm512_fmadd_ph(a, b1, c11); c12 = _mm512_fmadd_ph(a, b2, c12);
        a = _mm512_set1_ph(ap[2]); c20 = _mm512_fmadd_ph(a, b0, c20); c21 = _mm512_fmadd_ph(a, b1, c21); c22 = _mm512_fmadd_ph(a, b2, c22);
        a = _mm512_set1_ph(ap[3]); c30 = _mm512_fmadd_ph(a, b0, c30); c31 = _mm512_fmadd_ph(a, b1, c31); c32 = _mm512_fmadd_ph(a, b2, c32);
        a = _mm512_set1_ph(ap[4]); c40 = _mm512_fmadd_ph(a, b0, c40); c41 = _mm512_fmadd_ph(a, b1, c41); c42 = _mm512_fmadd_ph(a, b2, c42);
        a = _mm512_set1_ph(ap[5]); c50 = _mm512_fmadd_ph(a, b0, c50); c51 = _mm512_fmadd_ph(a, b1, c51); c52 = _mm512_fmadd_ph(a, b2, c52);
        a = _mm512_set1_ph(ap[6]); c60 = _mm512_fmadd_ph(a, b0, c60); c61 = _mm512_fmadd_ph(a, b1, c61); c62 = _mm512_fmadd_ph(a, b2, c62);
        a = _mm512_set1_ph(ap[7]); c70 = _mm512_fmadd_ph(a, b0, c70); c71 = _mm512_fmadd_ph(a, b1, c71); c72 = _mm512_fmadd_ph(a, b2, c72);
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

// Microkernel 8x32 for remainder / diagonal blocks
static inline void ukernel_8x32_f16_to_f32(
    int K,
    const _Float16 * __restrict__ A, // [K][8]
    const _Float16 * __restrict__ B0, // [K][32]
    float * __restrict__ C, int ldc, int accumulate_c
) {
    __m512h c0=_mm512_setzero_ph(), c1=c0, c2=c0, c3=c0, c4=c0, c5=c0, c6=c0, c7=c0;
    for (int k = 0; k < K; k++) {
        const __m512h b0 = _mm512_load_ph(B0 + (size_t)k * 32);
        const _Float16 * ap = A + (size_t)k * 8;
        c0 = _mm512_fmadd_ph(_mm512_set1_ph(ap[0]), b0, c0);
        c1 = _mm512_fmadd_ph(_mm512_set1_ph(ap[1]), b0, c1);
        c2 = _mm512_fmadd_ph(_mm512_set1_ph(ap[2]), b0, c2);
        c3 = _mm512_fmadd_ph(_mm512_set1_ph(ap[3]), b0, c3);
        c4 = _mm512_fmadd_ph(_mm512_set1_ph(ap[4]), b0, c4);
        c5 = _mm512_fmadd_ph(_mm512_set1_ph(ap[5]), b0, c5);
        c6 = _mm512_fmadd_ph(_mm512_set1_ph(ap[6]), b0, c6);
        c7 = _mm512_fmadd_ph(_mm512_set1_ph(ap[7]), b0, c7);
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

// Per-column scaled FP16 SYRK with periodic FP32 flush!
// H[K, K] upper triangle += X[M, K]^T @ X[M, K] (K divisible by 32)
// Notice: pack X [M, K] ONCE into strips of 32 cols: P[kb][m][32] (m=0..M-1),
// where each strip has M*32*2 bytes. For M=4096, K=8960 -> 73.4 MB (fits in 260 MB L3!).
// Then loop over upper-triangle blocks (ib, jb) in the OUTER loop, and stream over m in chunks of MB=256
// in the INNER loop -> H[i, j] is written ONLY ONCE per 4096-token batch!! ZERO H-traffic!!
static void syrk_f16_scaled_upper_f32(
    const float * __restrict__ X, int M, int K,
    const float * __restrict__ inv_col_scale, // [K]
    float * __restrict__ H, int accumulate_init, int n_threads
) {
    const int n_kb = K / 32;
    // Pack X into strips P[n_kb][M][32] in FP16 scaled by inv_col_scale
    _Float16 * P = nullptr;
    if (posix_memalign((void **)&P, 64, (size_t)n_kb * M * 32 * sizeof(_Float16)) != 0) abort();

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int kb = 0; kb < n_kb; kb++) {
        _Float16 * dst = P + (size_t)kb * M * 32;
        const int col0 = kb * 32;
        __m512 s0 = _mm512_loadu_ps(inv_col_scale + col0);
        __m512 s1 = _mm512_loadu_ps(inv_col_scale + col0 + 16);
        for (int m = 0; m < M; m++) {
            const float * src = X + (size_t)m * K + col0;
            __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(src), s0);
            __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(src + 16), s1);
            __m256i h0 = _mm512_cvtps_ph(v0, _MM_FROUND_TO_NEAREST_INT);
            __m256i h1 = _mm512_cvtps_ph(v1, _MM_FROUND_TO_NEAREST_INT);
            __m512i comb = _mm512_inserti64x4(_mm512_castsi256_si512(h0), h1, 1);
            _mm512_store_si512((__m512i *)(dst + (size_t)m * 32), comb);
        }
    }

    // Build list of upper-triangle macro-tiles (ib, jb_start) where ib is 32 rows, jb is 96 cols (3 strips)
    // Even simpler: parallelize over ib = 0..n_kb-1 with dynamic(1), and inside each (ib, jb) do ALL M in chunks of 256!
    const int MB = 256;
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 1)
    for (int ib = 0; ib < n_kb; ib++) {
        const _Float16 * A_strip = P + (size_t)ib * M * 32;
        const int i0 = ib * 32;
        // Pack A_strip [M][32] into 4 sub-strips of [M][8] on stack/heap?
        // Actually A_strip[m*32 + q*8 + r] is ALREADY contiguous in 8 elements!
        // We just pass stride 32 into a specialized microkernel reading A_strip + m*32 + q*8!
        // Wait: copying A_strip into thread-local A_sub[4][MB][8] is tiny (16 KB) and keeps A in L1!
        _Float16 A_sub[4][MB * 8] __attribute__((aligned(64)));

        // Do in chunks of MB along M? Wait: if M is outer over jb, H is written M/MB times.
        // If jb is outer and M is inner, we reload B strip only ONCE per jb!
        // Wait: for one ib (32 rows), there are <= n_kb=280 jb's.
        // Total B size across all jb is 73 MB (fits in 260 MB L3!).
        // And H[i0:i0+32, j0:j0+96] is 32*96*4 = 12 KB -> stays in L1d for ALL M=4096 tokens!!
        // Let's keep H_tile[32][96] on stack, accumulate ALL M=4096 in chunks of MB=256, then store H ONCE!!
        float H_tile[32 * 96] __attribute__((aligned(64)));

        // Diagonal 32x32 first
        {
            const int jb = ib;
            const _Float16 * B0 = P + (size_t)jb * M * 32;
            float H_diag[32 * 32] __attribute__((aligned(64)));
            memset(H_diag, 0, sizeof(H_diag));
            for (int m0 = 0; m0 < M; m0 += MB) {
                const int mb = (m0 + MB <= M) ? MB : (M - m0);
                for (int q = 0; q < 4; q++) {
                    for (int m = 0; m < mb; m++) {
                        memcpy(&A_sub[q][m * 8], A_strip + (size_t)(m0 + m) * 32 + q * 8, 16);
                    }
                    ukernel_8x32_f16_to_f32(mb, A_sub[q], B0 + (size_t)m0 * 32, H_diag + q * 8 * 32, 32, 1);
                }
            }
            for (int r = 0; r < 32; r++) {
                float * dst = H + (size_t)(i0 + r) * K + jb * 32;
                if (accumulate_init) {
                    for (int c = 0; c < 32; c++) dst[c] += H_diag[r * 32 + c];
                } else {
                    memcpy(dst, H_diag + r * 32, 32 * sizeof(float));
                }
            }
        }

        // Off-diagonal 32x96 blocks
        int jb = ib + 1;
        for (; jb + 3 <= n_kb; jb += 3) {
            const _Float16 * B0 = P + (size_t)(jb + 0) * M * 32;
            const _Float16 * B1 = P + (size_t)(jb + 1) * M * 32;
            const _Float16 * B2 = P + (size_t)(jb + 2) * M * 32;
            memset(H_tile, 0, sizeof(H_tile));
            for (int m0 = 0; m0 < M; m0 += MB) {
                const int mb = (m0 + MB <= M) ? MB : (M - m0);
                for (int q = 0; q < 4; q++) {
                    for (int m = 0; m < mb; m++) {
                        memcpy(&A_sub[q][m * 8], A_strip + (size_t)(m0 + m) * 32 + q * 8, 16);
                    }
                    ukernel_8x96_f16_to_f32(mb, A_sub[q],
                                            B0 + (size_t)m0 * 32,
                                            B1 + (size_t)m0 * 32,
                                            B2 + (size_t)m0 * 32,
                                            H_tile + q * 8 * 96, 96, 1);
                }
            }
            for (int r = 0; r < 32; r++) {
                float * dst = H + (size_t)(i0 + r) * K + jb * 32;
                if (accumulate_init) {
                    for (int c = 0; c < 96; c += 16) {
                        _mm512_storeu_ps(dst + c, _mm512_add_ps(_mm512_loadu_ps(dst + c), _mm512_load_ps(H_tile + r * 96 + c)));
                    }
                } else {
                    memcpy(dst, H_tile + r * 96, 96 * sizeof(float));
                }
            }
        }
        for (; jb < n_kb; jb++) {
            const _Float16 * B0 = P + (size_t)jb * M * 32;
            float H_rem[32 * 32] __attribute__((aligned(64)));
            memset(H_rem, 0, sizeof(H_rem));
            for (int m0 = 0; m0 < M; m0 += MB) {
                const int mb = (m0 + MB <= M) ? MB : (M - m0);
                for (int q = 0; q < 4; q++) {
                    for (int m = 0; m < mb; m++) {
                        memcpy(&A_sub[q][m * 8], A_strip + (size_t)(m0 + m) * 32 + q * 8, 16);
                    }
                    ukernel_8x32_f16_to_f32(mb, A_sub[q], B0 + (size_t)m0 * 32, H_rem + q * 8 * 32, 32, 1);
                }
            }
            for (int r = 0; r < 32; r++) {
                float * dst = H + (size_t)(i0 + r) * K + jb * 32;
                if (accumulate_init) {
                    for (int c = 0; c < 32; c++) dst[c] += H_rem[r * 32 + c];
                } else {
                    memcpy(dst, H_rem + r * 32, 32 * sizeof(float));
                }
            }
        }
    }
    free(P);
}

// GEMM FP16 -> FP32: C[M, N] = A_f16[M, K] @ B_f16[N, K]^T (for Forward pass!)
// Suppose weights B[N, K] are ALREADY FP16 in GGUF! We pack B once per layer into B_pack[N/32][K][32] (~27 MB for 8960x1536!).
// Then for each token batch M=4096, we pack A[M, K] into A_pack[M/8][K][8] (~12 MB) and run 8x96 FP16 microkernel!
static void gemm_f16_packed_to_f32(
    const _Float16 * __restrict__ A_pack, // [M/8][K][8]
    const _Float16 * __restrict__ B_pack, // [N/32][K][32]
    float * __restrict__ C, // [M, N]
    int M, int N, int K, int n_threads
) {
    const int n_mb = M / 8;
    const int n_nb = N / 32;
    const int KB = 256;
    #pragma omp parallel for num_threads(n_threads) schedule(static) collapse(2)
    for (int mb = 0; mb < n_mb; mb++) {
        for (int nb3 = 0; nb3 < (n_nb + 2) / 3; nb3++) {
            const int nb = nb3 * 3;
            const _Float16 * Ap = A_pack + (size_t)mb * K * 8;
            float * Cp = C + (size_t)(mb * 8) * N + nb * 32;
            if (nb + 3 <= n_nb) {
                const _Float16 * B0 = B_pack + (size_t)(nb + 0) * K * 32;
                const _Float16 * B1 = B_pack + (size_t)(nb + 1) * K * 32;
                const _Float16 * B2 = B_pack + (size_t)(nb + 2) * K * 32;
                for (int k0 = 0; k0 < K; k0 += KB) {
                    const int kb = (k0 + KB <= K) ? KB : (K - k0);
                    ukernel_8x96_f16_to_f32(kb, Ap + (size_t)k0 * 8,
                                            B0 + (size_t)k0 * 32, B1 + (size_t)k0 * 32, B2 + (size_t)k0 * 32,
                                            Cp, N, k0 > 0);
                }
            } else {
                for (int j = nb; j < n_nb; j++) {
                    const _Float16 * B0 = B_pack + (size_t)j * K * 32;
                    for (int k0 = 0; k0 < K; k0 += KB) {
                        const int kb = (k0 + KB <= K) ? KB : (K - k0);
                        ukernel_8x32_f16_to_f32(kb, Ap + (size_t)k0 * 8, B0 + (size_t)k0 * 32,
                                                C + (size_t)(mb * 8) * N + j * 32, N, k0 > 0);
                    }
                }
            }
        }
    }
}

int main() {
    setbuf(stdout, NULL);

    // 1. Test FP16 SYRK (M=4096 x 4 = 16384, K=8960)
    {
        const int M = 4096, K = 8960;
        float * X = nullptr; float * H = nullptr;
        if (posix_memalign((void **)&X, 64, (size_t)M * K * sizeof(float)) != 0) abort();
        if (posix_memalign((void **)&H, 64, (size_t)K * K * sizeof(float)) != 0) abort();
        std::vector<float> col_scale(K, 1.0f), inv_col_scale(K, 1.0f);

        #pragma omp parallel for num_threads(4)
        for (int i = 0; i < M; i++) {
            for (int j = 0; j < K; j++) {
                float s = (j % 17 == 0) ? 15.0f : 0.05f; // mix of outlier & small channels!
                X[(size_t)i * K + j] = s * (float)(((i * 13 + j * 7) % 19) - 9) * 0.1f;
            }
        }
        // Compute col_scale
        #pragma omp parallel for num_threads(4)
        for (int j = 0; j < K; j++) {
            float mx = 1e-6f;
            for (int i = 0; i < M; i++) {
                float a = fabsf(X[(size_t)i * K + j]);
                if (a > mx) mx = a;
            }
            col_scale[j] = mx / 8.0f;
            inv_col_scale[j] = 8.0f / mx;
        }
        // Warmup
        syrk_f16_scaled_upper_f32(X, 512, K, inv_col_scale.data(), H, 0, 4);

        double t0 = now_s();
        for (int b = 0; b < 4; b++) {
            syrk_f16_scaled_upper_f32(X, M, K, inv_col_scale.data(), H, b > 0, 4);
        }
        // Rescale upper tri
        #pragma omp parallel for num_threads(4) schedule(dynamic, 16)
        for (int i = 0; i < K; i++) {
            float ci = col_scale[i];
            float * row = H + (size_t)i * K;
            for (int j = i; j < K; j++) row[j] *= ci * col_scale[j];
        }
        double t1 = now_s();
        double flops = (double)K * K * (4.0 * M);
        printf("[AVX512-FP16 SYRK] M=16384 K=8960: %.3fs (%.1f GFLOP/s, 28L=%.1fs)\n",
               t1 - t0, (flops / 1e9) / (t1 - t0), 28.0 * (t1 - t0));

        // Verify accuracy vs FP64 on first 64x64 upper tri (includes outlier & tiny channels!)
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

    // 2. Test FP16 GEMM (M=4096, N=8960, K=1536) — like gate_proj/up_proj!
    {
        const int M = 4096, N = 8960, K = 1536;
        _Float16 * Ap = nullptr; _Float16 * Bp = nullptr; float * C = nullptr;
        if (posix_memalign((void **)&Ap, 64, (size_t)M * K * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&Bp, 64, (size_t)N * K * sizeof(_Float16)) != 0) abort();
        if (posix_memalign((void **)&C,  64, (size_t)M * N * sizeof(float)) != 0) abort();
        for (size_t i = 0; i < (size_t)M * K; i++) Ap[i] = (_Float16)0.05f;
        for (size_t i = 0; i < (size_t)N * K; i++) Bp[i] = (_Float16)0.02f;

        // Warmup
        gemm_f16_packed_to_f32(Ap, Bp, C, M, N, K, 4);
        double t0 = now_s();
        gemm_f16_packed_to_f32(Ap, Bp, C, M, N, K, 4);
        double t1 = now_s();
        double flops = 2.0 * M * N * K;
        printf("[AVX512-FP16 GEMM] 4096x8960x1536: %.3fs (%.1f GFLOP/s) | 42.9T fwd est=%.1fs | C[0]=%.4f\n",
               t1 - t0, (flops / 1e9) / (t1 - t0), 42900.0 / ((flops / 1e9) / (t1 - t0)), C[0]);
        free(Ap); free(Bp); free(C);
    }
    return 0;
}
