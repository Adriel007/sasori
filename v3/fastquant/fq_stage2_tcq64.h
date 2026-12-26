#pragma once

#include "fq_f16_blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace fq {

// =========================================================================
// OpenBLAS dynamic loader (clean pthreads, ZERO libgomp conflict, 3ms load)
// =========================================================================
struct OpenBlasApi {
    void * handle = nullptr;
    using set_thr_fn = void (*)(int);
    using spotrf_fn = void (*)(const char*, const int*, float*, const int*, int*);
    using strtri_fn = void (*)(const char*, const char*, const int*, float*, const int*, int*);
    using dpotrf_fn = void (*)(const char*, const int*, double*, const int*, int*);
    using dtrtri_fn = void (*)(const char*, const char*, const int*, double*, const int*, int*);
    using sgemm_fn  = void (*)(const char*, const char*, const int*, const int*, const int*,
                               const float*, const float*, const int*, const float*, const int*,
                               const float*, float*, const int*);

    set_thr_fn set_num_threads = nullptr;
    spotrf_fn spotrf = nullptr;
    strtri_fn strtri = nullptr;
    dpotrf_fn dpotrf = nullptr;
    dtrtri_fn dtrtri = nullptr;
    sgemm_fn  sgemm  = nullptr;

    bool load(int n_threads) {
        const char * path = "/home/antigravity/sasori_research/.venv/lib/python3.12/site-packages/scipy.libs/libscipy_openblas-5f890258.so";
        handle = dlopen(path, RTLD_NOW);
        if (!handle) {
            fprintf(stderr, "dlopen(%s) failed: %s\n", path, dlerror());
            return false;
        }
        set_num_threads = (set_thr_fn)dlsym(handle, "scipy_openblas_set_num_threads");
        spotrf = (spotrf_fn)dlsym(handle, "scipy_spotrf_");
        strtri = (strtri_fn)dlsym(handle, "scipy_strtri_");
        dpotrf = (dpotrf_fn)dlsym(handle, "scipy_dpotrf_");
        dtrtri = (dtrtri_fn)dlsym(handle, "scipy_dtrtri_");
        sgemm  = (sgemm_fn)dlsym(handle, "scipy_sgemm_");
        if (!spotrf || !strtri || !dpotrf || !dtrtri || !sgemm) {
            fprintf(stderr, "Missing OpenBLAS LAPACK/BLAS symbols\n");
            return false;
        }
        if (set_num_threads) set_num_threads(n_threads);
        return true;
    }
    ~OpenBlasApi() { if (handle) dlclose(handle); }
};

// =========================================================================
// AVX-512 In-place 128-point Normalized Sylvester FWHT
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
        __m512 s = _mm512_permute_ps(v, 0xB1);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign1)));
        s = _mm512_permute_ps(v, 0x4E);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign2)));
        s = _mm512_shuffle_f32x4(v, v, 0xB1);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign4)));
        s = _mm512_shuffle_f32x4(v, v, 0x4E);
        v = _mm512_add_ps(s, _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(v), sign8)));
        return v;
    };

    v0 = stage14(v0); v1 = stage14(v1); v2 = stage14(v2); v3 = stage14(v3);
    v4 = stage14(v4); v5 = stage14(v5); v6 = stage14(v6); v7 = stage14(v7);

    __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
    __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
    __m512 t4 = _mm512_add_ps(v4, v5), t5 = _mm512_sub_ps(v4, v5);
    __m512 t6 = _mm512_add_ps(v6, v7), t7 = _mm512_sub_ps(v6, v7);

    v0 = _mm512_add_ps(t0, t2); v2 = _mm512_sub_ps(t0, t2);
    v1 = _mm512_add_ps(t1, t3); v3 = _mm512_sub_ps(t1, t3);
    v4 = _mm512_add_ps(t4, t6); v6 = _mm512_sub_ps(t4, t6);
    v5 = _mm512_add_ps(t5, t7); v7 = _mm512_sub_ps(t5, t7);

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

// Reg (beta=0.50, lam=0.01) + In-place FWHT rotation on H[K, K]
static inline void reg_and_rotate_hessian_inplace(
    float * __restrict__ H, const float * __restrict__ signs, int K,
    float beta, float lam, int n_threads
) {
    // 1) Pre-rotation shrinkage & damping (exact full_b050)
    std::vector<float> d_diag(K);
    double sum_d = 0.0;
    for (int i = 0; i < K; i++) {
        float d = H[(size_t)i * K + i];
        if (d == 0.0f) d = 1.0f;
        d_diag[i] = d;
        sum_d += (double)d;
    }
    double mean_d = sum_d / (double)K;
    if (mean_d < 1e-12) mean_d = 1e-12;
    const float damp = (float)(lam * mean_d);
    const float scale_off = 1.0f - beta;

    const int nb = K / 128;
    // Fuse scale_off + diag fix + sign multiply + row FWHT in ONE single pass over H!!
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        float * row = H + (size_t)i * K;
        const float si = signs[i];
        const __m512 v_off_si = _mm512_set1_ps(scale_off * si);
        for (int b = 0; b < nb; b++) {
            float * blk = row + b * 128;
            const float * sb = signs + b * 128;
            for (int j = 0; j < 128; j += 16) {
                __m512 v = _mm512_loadu_ps(blk + j);
                __m512 vs = _mm512_mul_ps(v_off_si, _mm512_loadu_ps(sb + j));
                _mm512_storeu_ps(blk + j, _mm512_mul_ps(v, vs));
            }
        }
        // Exact diagonal: signs[i]*signs[i] == +1.0f!
        row[i] = d_diag[i] + damp;
        for (int b = 0; b < nb; b++) {
            fwht128_f32_avx512(row + b * 128);
        }
    }

    // 2) Blocked in-place transpose
    const int TB = 32;
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4)
    for (int bi = 0; bi < K; bi += TB) {
        for (int i = bi; i < bi + TB && i < K; i++) {
            for (int j = i + 1; j < bi + TB && j < K; j++) {
                float tmp = H[(size_t)i * K + j];
                H[(size_t)i * K + j] = H[(size_t)j * K + i];
                H[(size_t)j * K + i] = tmp;
            }
        }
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

    // 3) Column FWHT (row FWHT on transposed H)
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        float * row = H + (size_t)i * K;
        for (int b = 0; b < nb; b++) {
            fwht128_f32_avx512(row + b * 128);
        }
    }

    // 4) Symmetrize H = 0.5 * (H + H^T)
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

// Compute upper-triangular Cholesky inverse U (U^T U = H_rot^{-1}) via Flip + OpenBLAS spotrf + strtri
// Automatic FP64 fallback if ever non-SPD or non-finite!
static inline bool compute_h_inv_chol_openblas(
    const OpenBlasApi & blas,
    float * __restrict__ H_rot, // [K, K] (may get extra damping ONLY if FP64 fallback triggers)
    float * __restrict__ U_out, // [K, K]
    int K, float lam, int n_threads
) {
    // 1) Vectorized AVX-512 Flip H_rot -> U_out: U_out[i, j] = H_rot[K-1-i, K-1-j]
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

    int n = K, info = 0;
    blas.spotrf("U", &n, U_out, &n, &info);
    if (info == 0) {
        blas.strtri("U", "N", &n, U_out, &n, &info);
    }

    bool ok = (info == 0);
    if (ok) {
        // Fused AVX-512 zero strict-upper + in-place flip + isfinite check in ONE pass!
        const int half_k = K / 2;
        int bad_cnt = 0;
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        const __m512 vzero = _mm512_setzero_ps();
        #pragma omp parallel for num_threads(n_threads) schedule(static) reduction(+:bad_cnt)
        for (int i = 0; i < half_k; i++) {
            const int i2 = K - 1 - i;
            float * r1 = U_out + (size_t)i * K;
            float * r2 = U_out + (size_t)i2 * K;
            // For row i (before flip): valid entries are j <= i (0..i), zero j > i
            // After flip, row i becomes row i2 (valid cols >= i2), and row i2 becomes row i (valid cols >= i)!
            // Simply zero r1[i+1 .. K-1] and r2[i2+1 .. K-1], then AVX-512 swap+reverse!
            if (i + 1 < K) memset(r1 + i + 1, 0, (size_t)(K - 1 - i) * sizeof(float));
            if (i2 + 1 < K) memset(r2 + i2 + 1, 0, (size_t)(K - 1 - i2) * sizeof(float));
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
            (void)vzero;
        }
        if (bad_cnt > 0) ok = false;
    }

    if (ok) return false; // 0 FP64 fallbacks!

    // FP64 fallback
    double * H64 = (double *)alloc64((size_t)K * K * sizeof(double));
    double sum_d = 0.0;
    for (int i = 0; i < K; i++) sum_d += (double)H_rot[(size_t)i * K + i];
    double damp64 = (double)lam * std::max(sum_d / (double)K, 1e-12);
    const double mults[4] = {0.0, 1.0, 2.0, 5.0};
    double extra_diag = 0.0;
    for (int attempt = 0; attempt < 4; attempt++) {
        extra_diag += damp64 * mults[attempt];
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int i = 0; i < K; i++) {
            const float * src = H_rot + (size_t)(K - 1 - i) * K;
            double * dst = H64 + (size_t)i * K;
            for (int j = 0; j < K; j++) dst[j] = (double)src[K - 1 - j];
            dst[i] += extra_diag;
        }
        info = 0;
        blas.dpotrf("U", &n, H64, &n, &info);
        if (info == 0) {
            blas.dtrtri("U", "N", &n, H64, &n, &info);
            if (info == 0) break;
        }
    }
    if (info != 0) { fprintf(stderr, "FP64 Cholesky fallback failed info=%d\n", info); abort(); }
    if (extra_diag > 0.0) {
        for (int i = 0; i < K; i++) H_rot[(size_t)i * K + i] += (float)extra_diag;
    }
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int i = 0; i < K; i++) {
        const double * src = H64 + (size_t)(K - 1 - i) * K;
        float * dst = U_out + (size_t)i * K;
        for (int j = 0; j < i; j++) dst[j] = 0.0f;
        for (int j = i; j < K; j++) dst[j] = (float)src[K - 1 - j];
    }
    free(H64);
    return true;
}

// Convert F16 weight W_f16[N, K] -> F32, apply signs, apply in-place AVX-512 FWHT128
static inline void rotate_weight_f16_to_f32_fwht(
    const uint16_t * __restrict__ W_u16, const float * __restrict__ signs,
    float * __restrict__ W_rot, int N, int K, int n_threads
) {
    const _Float16 * W = (const _Float16 *)W_u16;
    const int nb = K / 128;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int r = 0; r < N; r++) {
        const _Float16 * src = W + (size_t)r * K;
        float * dst = W_rot + (size_t)r * K;
        for (int b = 0; b < nb; b++) {
            float * blk = dst + b * 128;
            const _Float16 * sb = src + b * 128;
            const float * sg = signs + b * 128;
            for (int j = 0; j < 128; j += 16) {
                __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(sb + j)));
                _mm512_storeu_ps(blk + j, _mm512_mul_ps(wv, _mm512_loadu_ps(sg + j)));
            }
            fwht128_f32_avx512(blk);
        }
    }
}

// Compute descending trace(H_rot_block) Block Energy Ordering across K/128 blocks.
// perm_blocks[pos] = orig_block_idx.
static inline void compute_block_energy_order(const float * __restrict__ H_rot, int K, std::vector<int> & perm_blocks) {
    const int nb = K / 128;
    std::vector<std::pair<double, int>> tr(nb);
    for (int b = 0; b < nb; b++) {
        double s = 0.0;
        const int c0 = b * 128;
        for (int j = 0; j < 128; j++) {
            s += (double)H_rot[(size_t)(c0 + j) * K + (c0 + j)];
        }
        tr[b] = {s, b};
    }
    std::stable_sort(tr.begin(), tr.end(), [](const auto & a, const auto & b) {
        return a.first > b.first;
    });
    perm_blocks.resize(nb);
    for (int pos = 0; pos < nb; pos++) perm_blocks[pos] = tr[pos].second;
}

// Permute rows and columns of H_src[K, K] in 128x128 blocks into H_dst[K, K] according to perm_blocks.
static inline void permute_hessian_blocks(
    const float * __restrict__ H_src,
    float * __restrict__ H_dst,
    const int * __restrict__ perm_blocks,
    int K,
    int n_threads
) {
    const int nb = K / 128;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int pi = 0; pi < nb; pi++) {
        const int oi = perm_blocks[pi] * 128;
        const int di = pi * 128;
        for (int r = 0; r < 128; r++) {
            const float * src_row = H_src + (size_t)(oi + r) * K;
            float * dst_row = H_dst + (size_t)(di + r) * K;
            for (int pj = 0; pj < nb; pj++) {
                const int oj = perm_blocks[pj] * 128;
                const int dj = pj * 128;
                memcpy(dst_row + dj, src_row + oj, 128 * sizeof(float));
            }
        }
    }
}

// Fused F16 -> F32 * signs -> FWHT128 directly into permuted block columns perm_blocks.
static inline void rotate_weight_f16_to_f32_fwht_permuted(
    const uint16_t * __restrict__ W_u16,
    const float * __restrict__ signs,
    const int * __restrict__ perm_blocks,
    float * __restrict__ W_rot,
    int N, int K, int n_threads
) {
    const _Float16 * W = (const _Float16 *)W_u16;
    const int nb = K / 128;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int r = 0; r < N; r++) {
        const _Float16 * src = W + (size_t)r * K;
        float * dst = W_rot + (size_t)r * K;
        for (int pos = 0; pos < nb; pos++) {
            const int orig_b = perm_blocks[pos];
            float * blk = dst + pos * 128;
            const _Float16 * sb = src + orig_b * 128;
            const float * sg = signs + orig_b * 128;
            for (int j = 0; j < 128; j += 16) {
                __m512 wv = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(sb + j)));
                _mm512_storeu_ps(blk + j, _mm512_mul_ps(wv, _mm512_loadu_ps(sg + j)));
            }
            fwht128_f32_avx512(blk);
        }
    }
}

// =========================================================================
// Hoisted tb4 Rate-2 TCQ64 Viterbi-GPTQ with 4-Way Backpointers (ZERO Pass 3!)
// 100% Bit-Exact parity with fast_tcq64_v24.c!
// =========================================================================
static inline void init_dp_state_tb4(int init_state, __m512 *dp0, __m512 *dp1, __m512 *dp2, __m512 *dp3) {
    const __m512 inf = _mm512_set1_ps(1e30f);
    const __m512 zero = _mm512_setzero_ps();
    const int g = init_state >> 4;
    const __mmask16 m = (__mmask16)(1u << (init_state & 15));
    *dp0 = (g == 0) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
    *dp1 = (g == 1) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
    *dp2 = (g == 2) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
    *dp3 = (g == 3) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
}

static inline void find_top4_states(const float *dp_final, int cands[4]) {
    int used[64];
    memset(used, 0, sizeof(used));
    for (int j = 0; j < 4; j++) {
        int best_s = 0;
        float best_v = 1e38f;
        for (int s = 0; s < 64; s++) {
            if (!used[s] && dp_final[s] < best_v) {
                best_v = dp_final[s];
                best_s = s;
            }
        }
        cands[j] = best_s;
        used[best_s] = 1;
    }
}

static inline void viterbi_bs64_tb4_fast_avx512(
    const float * __restrict__ yb, // 64 floats
    const float * __restrict__ se_tile, // optional sqrt(w_row[64]) where w_row = sc_t^2 / mean(sc_t^2)
    const __m512 c0, const __m512 c1, const __m512 c2, const __m512 c3,
    const __m512i perm0, const __m512i perm1, const __m512i perm2, const __m512i perm3,
    const float * __restrict__ C,
    float * __restrict__ ob,
    int32_t * __restrict__ ib
) {
    // 1) Hoist weighted residuals e[t][s] = (y[t] - C[s]) * sqrt(w[t]) AND run Pass 1 simultaneously.
    //    Pass 2 computes exact w[t]*(y[t]-C[s])^2 with ZERO extra instructions!
    float e_pre[64 * 64] __attribute__((aligned(64)));
    __m512 dp0 = _mm512_setzero_ps(), dp1 = dp0, dp2 = dp0, dp3 = dp0;

    for (int t = 0; t < 64; t++) {
        __m512 best = dp0;
        best = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dp1, best, _CMP_LT_OQ), best, dp1);
        best = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dp2, best, _CMP_LT_OQ), best, dp2);
        best = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(dp3, best, _CMP_LT_OQ), best, dp3);

        const __m512 yv = _mm512_set1_ps(yb[t]);
        __m512 e0 = _mm512_sub_ps(yv, c0);
        __m512 e1 = _mm512_sub_ps(yv, c1);
        __m512 e2 = _mm512_sub_ps(yv, c2);
        __m512 e3 = _mm512_sub_ps(yv, c3);
        if (se_tile != nullptr) {
            const __m512 vs = _mm512_set1_ps(se_tile[t]);
            e0 = _mm512_mul_ps(e0, vs);
            e1 = _mm512_mul_ps(e1, vs);
            e2 = _mm512_mul_ps(e2, vs);
            e3 = _mm512_mul_ps(e3, vs);
        }

        float * ep = e_pre + t * 64;
        _mm512_store_ps(ep + 0,  e0);
        _mm512_store_ps(ep + 16, e1);
        _mm512_store_ps(ep + 32, e2);
        _mm512_store_ps(ep + 48, e3);

        dp0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, best));
        dp1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, best));
        dp2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, best));
        dp3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, best));
    }

    float dp1_arr[64] __attribute__((aligned(64)));
    _mm512_store_ps(dp1_arr + 0,  dp0);
    _mm512_store_ps(dp1_arr + 16, dp1);
    _mm512_store_ps(dp1_arr + 32, dp2);
    _mm512_store_ps(dp1_arr + 48, dp3);

    int cands[4];
    find_top4_states(dp1_arr, cands);

    // 2) Pass 2: 4-way interleaved candidate DP WITH backpointer recording (ELIMINATES Pass 3!)
    uint16_t bp0[4][64];
    uint16_t bp1[4][64];
    __m512 a0, a1, a2, a3, b0, b1, b2, b3, d0, d1, d2, d3, f0, f1, f2, f3;
    init_dp_state_tb4(cands[0], &a0, &a1, &a2, &a3);
    init_dp_state_tb4(cands[1], &b0, &b1, &b2, &b3);
    init_dp_state_tb4(cands[2], &d0, &d1, &d2, &d3);
    init_dp_state_tb4(cands[3], &f0, &f1, &f2, &f3);

    for (int t = 0; t < 64; t++) {
        const float * ep = e_pre + t * 64;
        const __m512 e0 = _mm512_load_ps(ep + 0);
        const __m512 e1 = _mm512_load_ps(ep + 16);
        const __m512 e2 = _mm512_load_ps(ep + 32);
        const __m512 e3 = _mm512_load_ps(ep + 48);

        // Cand 0
        __m512 ba = a0;
        const __mmask16 ma1 = _mm512_cmp_ps_mask(a1, ba, _CMP_LT_OQ); ba = _mm512_mask_blend_ps(ma1, ba, a1);
        const __mmask16 ma2 = _mm512_cmp_ps_mask(a2, ba, _CMP_LT_OQ); ba = _mm512_mask_blend_ps(ma2, ba, a2);
        const __mmask16 ma3 = _mm512_cmp_ps_mask(a3, ba, _CMP_LT_OQ); ba = _mm512_mask_blend_ps(ma3, ba, a3);
        const uint16_t nma3 = (uint16_t)(~ma3);
        bp0[0][t] = (uint16_t)((ma1 & (~ma2) & nma3) | ma3);
        bp1[0][t] = (uint16_t)((ma2 & nma3) | ma3);

        // Cand 1
        __m512 bb = b0;
        const __mmask16 mb1 = _mm512_cmp_ps_mask(b1, bb, _CMP_LT_OQ); bb = _mm512_mask_blend_ps(mb1, bb, b1);
        const __mmask16 mb2 = _mm512_cmp_ps_mask(b2, bb, _CMP_LT_OQ); bb = _mm512_mask_blend_ps(mb2, bb, b2);
        const __mmask16 mb3 = _mm512_cmp_ps_mask(b3, bb, _CMP_LT_OQ); bb = _mm512_mask_blend_ps(mb3, bb, b3);
        const uint16_t nmb3 = (uint16_t)(~mb3);
        bp0[1][t] = (uint16_t)((mb1 & (~mb2) & nmb3) | mb3);
        bp1[1][t] = (uint16_t)((mb2 & nmb3) | mb3);

        // Cand 2
        __m512 bd = d0;
        const __mmask16 md1 = _mm512_cmp_ps_mask(d1, bd, _CMP_LT_OQ); bd = _mm512_mask_blend_ps(md1, bd, d1);
        const __mmask16 md2 = _mm512_cmp_ps_mask(d2, bd, _CMP_LT_OQ); bd = _mm512_mask_blend_ps(md2, bd, d2);
        const __mmask16 md3 = _mm512_cmp_ps_mask(d3, bd, _CMP_LT_OQ); bd = _mm512_mask_blend_ps(md3, bd, d3);
        const uint16_t nmd3 = (uint16_t)(~md3);
        bp0[2][t] = (uint16_t)((md1 & (~md2) & nmd3) | md3);
        bp1[2][t] = (uint16_t)((md2 & nmd3) | md3);

        // Cand 3
        __m512 bf = f0;
        const __mmask16 mf1 = _mm512_cmp_ps_mask(f1, bf, _CMP_LT_OQ); bf = _mm512_mask_blend_ps(mf1, bf, f1);
        const __mmask16 mf2 = _mm512_cmp_ps_mask(f2, bf, _CMP_LT_OQ); bf = _mm512_mask_blend_ps(mf2, bf, f2);
        const __mmask16 mf3 = _mm512_cmp_ps_mask(f3, bf, _CMP_LT_OQ); bf = _mm512_mask_blend_ps(mf3, bf, f3);
        const uint16_t nmf3 = (uint16_t)(~mf3);
        bp0[3][t] = (uint16_t)((mf1 & (~mf2) & nmf3) | mf3);
        bp1[3][t] = (uint16_t)((mf2 & nmf3) | mf3);

        a0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, ba));
        a1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, ba));
        a2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, ba));
        a3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, ba));

        b0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, bb));
        b1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, bb));
        b2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, bb));
        b3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, bb));

        d0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, bd));
        d1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, bd));
        d2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, bd));
        d3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, bd));

        f0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, bf));
        f1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, bf));
        f2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, bf));
        f3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, bf));
    }

    float tmp[64] __attribute__((aligned(64)));
    float best_cost = 1e38f;
    int best_j = 0;

    _mm512_store_ps(tmp + 0, a0); _mm512_store_ps(tmp + 16, a1);
    _mm512_store_ps(tmp + 32, a2); _mm512_store_ps(tmp + 48, a3);
    if (tmp[cands[0]] < best_cost) { best_cost = tmp[cands[0]]; best_j = 0; }

    _mm512_store_ps(tmp + 0, b0); _mm512_store_ps(tmp + 16, b1);
    _mm512_store_ps(tmp + 32, b2); _mm512_store_ps(tmp + 48, b3);
    if (tmp[cands[1]] < best_cost) { best_cost = tmp[cands[1]]; best_j = 1; }

    _mm512_store_ps(tmp + 0, d0); _mm512_store_ps(tmp + 16, d1);
    _mm512_store_ps(tmp + 32, d2); _mm512_store_ps(tmp + 48, d3);
    if (tmp[cands[2]] < best_cost) { best_cost = tmp[cands[2]]; best_j = 2; }

    _mm512_store_ps(tmp + 0, f0); _mm512_store_ps(tmp + 16, f1);
    _mm512_store_ps(tmp + 32, f2); _mm512_store_ps(tmp + 48, f3);
    if (tmp[cands[3]] < best_cost) { best_cost = tmp[cands[3]]; best_j = 3; }

    // 3) Direct traceback from winning candidate's bp0/bp1 (ZERO Pass 3!)
    int cur = cands[best_j];
    const uint16_t * wb0 = bp0[best_j];
    const uint16_t * wb1 = bp1[best_j];
    for (int t = 63; t >= 0; t--) {
        ob[t] = C[cur];
        ib[t] = cur;
        const int q = cur >> 2;
        const int k = ((wb0[t] >> q) & 1) | (((wb1[t] >> q) & 1) << 1);
        cur = (k << 4) | q;
    }
}

static inline void gptq_block_tcq64_tb4_direct(
    const float * __restrict__ W_tmp, // [N, K_full], reads col_off..col_off+127
    const float * __restrict__ H_inv_chol, // [K_full, K_full]
    const float * __restrict__ sc_v, // [N]
    const float * __restrict__ C, // [64]
    int N, int K_full, int col_off, int n_threads,
    float * __restrict__ Err1, // [N, 128]
    uint8_t * __restrict__ states_nk // [N, K_full]
) {
    const int BS = 128;
    const int n_tiles = N >> 6;
    const __m512 c0 = _mm512_loadu_ps(C + 0);
    const __m512 c1 = _mm512_loadu_ps(C + 16);
    const __m512 c2 = _mm512_loadu_ps(C + 32);
    const __m512 c3 = _mm512_loadu_ps(C + 48);
    const __m512i perm0 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i perm1 = _mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m512i perm2 = _mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m512i perm3 = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);

    // Copy 128x128 diagonal block of H_inv_chol contiguously once
    float H1[128 * 128] __attribute__((aligned(64)));
    for (int r = 0; r < 128; r++) {
        memcpy(H1 + r * 128, H_inv_chol + (size_t)(col_off + r) * K_full + col_off, 128 * sizeof(float));
    }

    #pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1 && n_tiles >= 4)
    for (int tl = 0; tl < n_tiles; tl++) {
        const int r0 = tl << 6;
        float wt[128 * 64] __attribute__((aligned(64)));
        float sc_t[64] __attribute__((aligned(64)));
        float inv_sc_t[64] __attribute__((aligned(64)));
        float se_t[64] __attribute__((aligned(64)));
        float y_buf[64] __attribute__((aligned(64)));
        float q_buf[64] __attribute__((aligned(64)));
        int32_t ix_buf[64] __attribute__((aligned(64)));

        double sum_sc2 = 0.0;
        for (int r = 0; r < 64; r++) {
            const float s = sc_v[r0 + r];
            sc_t[r] = s;
            inv_sc_t[r] = 1.0f / s;
            sum_sc2 += (double)s * (double)s;
            const float * wrow = W_tmp + (size_t)(r0 + r) * K_full + col_off;
            for (int c = 0; c < BS; c++) wt[c * 64 + r] = wrow[c];
        }
        const double mean_sc2 = std::max(sum_sc2 * (1.0 / 64.0), 1e-30);
        const float inv_rms_sc = (float)(1.0 / sqrt(mean_sc2));
        for (int r = 0; r < 64; r++) {
            se_t[r] = sc_t[r] * inv_rms_sc;
        }

        const __m512 v_inv_sc0 = _mm512_load_ps(inv_sc_t + 0);
        const __m512 v_inv_sc1 = _mm512_load_ps(inv_sc_t + 16);
        const __m512 v_inv_sc2 = _mm512_load_ps(inv_sc_t + 32);
        const __m512 v_inv_sc3 = _mm512_load_ps(inv_sc_t + 48);
        const __m512 v_sc0 = _mm512_load_ps(sc_t + 0);
        const __m512 v_sc1 = _mm512_load_ps(sc_t + 16);
        const __m512 v_sc2 = _mm512_load_ps(sc_t + 32);
        const __m512 v_sc3 = _mm512_load_ps(sc_t + 48);

        for (int jj = 0; jj < BS; jj++) {
            float * wcol = wt + jj * 64;
            const __m512 w0 = _mm512_load_ps(wcol + 0);
            const __m512 w1 = _mm512_load_ps(wcol + 16);
            const __m512 w2 = _mm512_load_ps(wcol + 32);
            const __m512 w3 = _mm512_load_ps(wcol + 48);

            _mm512_store_ps(y_buf + 0,  _mm512_mul_ps(w0, v_inv_sc0));
            _mm512_store_ps(y_buf + 16, _mm512_mul_ps(w1, v_inv_sc1));
            _mm512_store_ps(y_buf + 32, _mm512_mul_ps(w2, v_inv_sc2));
            _mm512_store_ps(y_buf + 48, _mm512_mul_ps(w3, v_inv_sc3));

            viterbi_bs64_tb4_fast_avx512(y_buf, se_t, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C, q_buf, ix_buf);

            float d_jj = H1[jj * BS + jj];
            if (d_jj < 1e-8f) d_jj = 1e-8f;
            const __m512 v_inv_d = _mm512_set1_ps(1.0f / d_jj);

            const __m512 q0 = _mm512_mul_ps(_mm512_load_ps(q_buf + 0),  v_sc0);
            const __m512 q1 = _mm512_mul_ps(_mm512_load_ps(q_buf + 16), v_sc1);
            const __m512 q2 = _mm512_mul_ps(_mm512_load_ps(q_buf + 32), v_sc2);
            const __m512 q3 = _mm512_mul_ps(_mm512_load_ps(q_buf + 48), v_sc3);

            const __m512 e0 = _mm512_mul_ps(_mm512_sub_ps(w0, q0), v_inv_d);
            const __m512 e1 = _mm512_mul_ps(_mm512_sub_ps(w1, q1), v_inv_d);
            const __m512 e2 = _mm512_mul_ps(_mm512_sub_ps(w2, q2), v_inv_d);
            const __m512 e3 = _mm512_mul_ps(_mm512_sub_ps(w3, q3), v_inv_d);

            _mm512_store_ps(wcol + 0,  e0);
            _mm512_store_ps(wcol + 16, e1);
            _mm512_store_ps(wcol + 32, e2);
            _mm512_store_ps(wcol + 48, e3);

            for (int r = 0; r < 64; r++) {
                states_nk[(size_t)(r0 + r) * K_full + (col_off + jj)] = (uint8_t)ix_buf[r];
            }

            const float * hrow = H1 + jj * BS;
            for (int j2 = jj + 1; j2 < BS; j2++) {
                const __m512 h = _mm512_set1_ps(hrow[j2]);
                float * dst = wt + j2 * 64;
                _mm512_store_ps(dst + 0,  _mm512_fnmadd_ps(e0, h, _mm512_load_ps(dst + 0)));
                _mm512_store_ps(dst + 16, _mm512_fnmadd_ps(e1, h, _mm512_load_ps(dst + 16)));
                _mm512_store_ps(dst + 32, _mm512_fnmadd_ps(e2, h, _mm512_load_ps(dst + 32)));
                _mm512_store_ps(dst + 48, _mm512_fnmadd_ps(e3, h, _mm512_load_ps(dst + 48)));
            }
        }

        for (int r = 0; r < 64; r++) {
            float * erow = Err1 + (size_t)(r0 + r) * BS;
            for (int c = 0; c < BS; c++) erow[c] = wt[c * 64 + r];
        }
    }
}

// =========================================================================
// FP16-Accelerated BCD Scale Refit (n_bcd = 1, 0 subnormals guaranteed)
// =========================================================================
static inline float fp16_u16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
static inline uint16_t f32_to_fp16_u16(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

static inline void bcd_scales_tcq64_f16_avx512(
    const float * __restrict__ W_rot,
    const uint8_t * __restrict__ states,
    const float * __restrict__ C_use,
    const float * __restrict__ H_damped,
    const PackedHForBcd & H_bcd,
    const uint16_t * __restrict__ d_in,
    int N, int K, int n_sweeps, int n_threads,
    const OpenBlasApi & blas,
    BlasScratch & scr,
    uint16_t * __restrict__ d_out,
    bool use_fp32_sgemm = false
) {
    const int nb = K >> 7;
    const size_t nnb = (size_t)N * nb;
    const float fp16_min_norm = 6.103515625e-5f;

    float * U     = scr.bcd_U;
    float * E_cur = scr.bcd_E;
    float * d_cur = scr.bcd_dcur;

    memcpy(d_out, d_in, nnb * sizeof(uint16_t));

    if (use_fp32_sgemm) {
        float * EH_c  = scr.bcd_EHc;
        float * Hu_cc = scr.bcd_Hucc;
        #pragma omp parallel for num_threads(n_threads) schedule(static)
        for (int r = 0; r < N; r++) {
            const size_t row_off = (size_t)r * K;
            const size_t d_off = (size_t)r * nb;
            const uint8_t * st_row = states + row_off;
            const float * w_row = W_rot + row_off;
            float * u_row = U + row_off;
            float * e_row = E_cur + row_off;
            for (int b = 0; b < nb; b++) {
                const float d_val = fp16_u16_to_f32(d_in[d_off + b]);
                d_cur[d_off + b] = d_val;
                const __m512 vd = _mm512_set1_ps(d_val);
                const int cs = b << 7;
                float u_blk[128] __attribute__((aligned(64)));
                for (int j = 0; j < 128; j++) u_blk[j] = C_use[st_row[cs + j]];
                for (int j = 0; j < 128; j += 16) {
                    const __m512 vu = _mm512_load_ps(u_blk + j);
                    const __m512 vw = _mm512_loadu_ps(w_row + cs + j);
                    _mm512_storeu_ps(u_row + cs + j, vu);
                    _mm512_storeu_ps(e_row + cs + j, _mm512_fnmadd_ps(vu, vd, vw));
                }
            }
        }
        const float one = 1.0f, zero = 0.0f;
        const int c_128 = 128, c_N = N, c_K = K;
        for (int sw = 0; sw < n_sweeps; sw++) {
            for (int b = 0; b < nb; b++) {
                const int cs = b << 7;
                const float * H_rows = H_damped + (size_t)cs * K;
                const float * H_cc = H_rows + cs;
                blas.sgemm("T", "N", &c_128, &c_N, &c_K, &one, H_rows, &c_K, E_cur, &c_K, &zero, EH_c, &c_128);
                blas.sgemm("N", "N", &c_128, &c_N, &c_128, &one, H_cc, &c_K, U + cs, &c_K, &zero, Hu_cc, &c_128);
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int r = 0; r < N; r++) {
                    const size_t d_idx = (size_t)r * nb + b;
                    const float d_old = d_cur[d_idx];
                    const __m512 vd_old = _mm512_set1_ps(d_old);
                    const float * ur = U + (size_t)r * K + cs;
                    const float * ehr = EH_c + (size_t)r * 128;
                    const float * hur = Hu_cc + (size_t)r * 128;
                    __m512 vnum0 = _mm512_setzero_ps(), vnum1 = vnum0, vden0 = vnum0, vden1 = vnum0;
                    for (int j = 0; j < 128; j += 32) {
                        const __m512 u0 = _mm512_loadu_ps(ur + j), e0 = _mm512_load_ps(ehr + j), h0 = _mm512_load_ps(hur + j);
                        vnum0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd_old, h0, e0), u0, vnum0);
                        vden0 = _mm512_fmadd_ps(u0, h0, vden0);
                        const __m512 u1 = _mm512_loadu_ps(ur + j + 16), e1 = _mm512_load_ps(ehr + j + 16), h1 = _mm512_load_ps(hur + j + 16);
                        vnum1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd_old, h1, e1), u1, vnum1);
                        vden1 = _mm512_fmadd_ps(u1, h1, vden1);
                    }
                    const float num = _mm512_reduce_add_ps(_mm512_add_ps(vnum0, vnum1));
                    float den = _mm512_reduce_add_ps(_mm512_add_ps(vden0, vden1));
                    if (den < 1e-12f) den = 1e-12f;
                    const float raw_star = num / den;
                    const uint16_t h_star = f32_to_fp16_u16((raw_star < fp16_min_norm) ? fp16_min_norm : raw_star);
                    float d_star = fp16_u16_to_f32(h_star);
                    const float d_old_min = (d_old < 1e-6f) ? 1e-6f : d_old;
                    if ((!std::isfinite(d_star)) || (d_star < fp16_min_norm) || (d_star > 10.0f * d_old_min)) d_star = d_old;
                    else { d_out[d_idx] = h_star; d_cur[d_idx] = d_star; }
                    const float delta_d = d_star - d_old;
                    if (delta_d != 0.0f) {
                        const __m512 vdd = _mm512_set1_ps(delta_d);
                        float * er = E_cur + (size_t)r * K + cs;
                        for (int j = 0; j < 128; j += 16)
                            _mm512_storeu_ps(er + j, _mm512_fnmadd_ps(_mm512_loadu_ps(ur + j), vdd, _mm512_loadu_ps(er + j)));
                    }
                }
            }
        }
        return;
    }

    // =========================================================================
    // Fast Pure-OpenMP Fused 6x128 FP16 BCD (SINGLE parallel region, ZERO alloc!)
    // =========================================================================
    const int n_m6 = (N + 5) / 6;
    _Float16 * E_pack6 = scr.bcd_E6;
    float e_scale[8966];
    float Hcc_lo[128 * 64] __attribute__((aligned(64)));
    float Hcc_hi[128 * 64] __attribute__((aligned(64)));
    const __m512 v_sign_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    const int KB = 128; // 128 * 128 * 2 = 32 KB -> fits in 48 KB L1d, half the flush overhead!
    constexpr int MAX_MC6 = 64;
    const int MC6 = std::min(MAX_MC6, std::max(1, (n_m6 + n_threads - 1) / n_threads));
    const int n_mblk = (n_m6 + MC6 - 1) / MC6;

    // 6-row x 64-col FP32 microkernel for Hu_cc (24 ZMM accumulators -> 6x less Hcc traffic, 3x IPC!)
    auto mul_u6_h64 = [](const float * __restrict__ U_base, int ldu, const float * __restrict__ H64, float * __restrict__ Out64) {
        __m512 c00=_mm512_setzero_ps(), c01=c00, c02=c00, c03=c00;
        __m512 c10=c00, c11=c00, c12=c00, c13=c00;
        __m512 c20=c00, c21=c00, c22=c00, c23=c00;
        __m512 c30=c00, c31=c00, c32=c00, c33=c00;
        __m512 c40=c00, c41=c00, c42=c00, c43=c00;
        __m512 c50=c00, c51=c00, c52=c00, c53=c00;
        const float * u0 = U_base + 0 * (size_t)ldu;
        const float * u1 = U_base + 1 * (size_t)ldu;
        const float * u2 = U_base + 2 * (size_t)ldu;
        const float * u3 = U_base + 3 * (size_t)ldu;
        const float * u4 = U_base + 4 * (size_t)ldu;
        const float * u5 = U_base + 5 * (size_t)ldu;
        const float * hp = H64;
        for (int k = 0; k < 128; k++) {
            const __m512 h0 = _mm512_load_ps(hp + 0);
            const __m512 h1 = _mm512_load_ps(hp + 16);
            const __m512 h2 = _mm512_load_ps(hp + 32);
            const __m512 h3 = _mm512_load_ps(hp + 48);
            __m512 a;
            a=_mm512_set1_ps(u0[k]); c00=_mm512_fmadd_ps(a,h0,c00); c01=_mm512_fmadd_ps(a,h1,c01); c02=_mm512_fmadd_ps(a,h2,c02); c03=_mm512_fmadd_ps(a,h3,c03);
            a=_mm512_set1_ps(u1[k]); c10=_mm512_fmadd_ps(a,h0,c10); c11=_mm512_fmadd_ps(a,h1,c11); c12=_mm512_fmadd_ps(a,h2,c12); c13=_mm512_fmadd_ps(a,h3,c13);
            a=_mm512_set1_ps(u2[k]); c20=_mm512_fmadd_ps(a,h0,c20); c21=_mm512_fmadd_ps(a,h1,c21); c22=_mm512_fmadd_ps(a,h2,c22); c23=_mm512_fmadd_ps(a,h3,c23);
            a=_mm512_set1_ps(u3[k]); c30=_mm512_fmadd_ps(a,h0,c30); c31=_mm512_fmadd_ps(a,h1,c31); c32=_mm512_fmadd_ps(a,h2,c32); c33=_mm512_fmadd_ps(a,h3,c33);
            a=_mm512_set1_ps(u4[k]); c40=_mm512_fmadd_ps(a,h0,c40); c41=_mm512_fmadd_ps(a,h1,c41); c42=_mm512_fmadd_ps(a,h2,c42); c43=_mm512_fmadd_ps(a,h3,c43);
            a=_mm512_set1_ps(u5[k]); c50=_mm512_fmadd_ps(a,h0,c50); c51=_mm512_fmadd_ps(a,h1,c51); c52=_mm512_fmadd_ps(a,h2,c52); c53=_mm512_fmadd_ps(a,h3,c53);
            hp += 64;
        }
        _mm512_store_ps(Out64+0*128+0,c00); _mm512_store_ps(Out64+0*128+16,c01); _mm512_store_ps(Out64+0*128+32,c02); _mm512_store_ps(Out64+0*128+48,c03);
        _mm512_store_ps(Out64+1*128+0,c10); _mm512_store_ps(Out64+1*128+16,c11); _mm512_store_ps(Out64+1*128+32,c12); _mm512_store_ps(Out64+1*128+48,c13);
        _mm512_store_ps(Out64+2*128+0,c20); _mm512_store_ps(Out64+2*128+16,c21); _mm512_store_ps(Out64+2*128+32,c22); _mm512_store_ps(Out64+2*128+48,c23);
        _mm512_store_ps(Out64+3*128+0,c30); _mm512_store_ps(Out64+3*128+16,c31); _mm512_store_ps(Out64+3*128+32,c32); _mm512_store_ps(Out64+3*128+48,c33);
        _mm512_store_ps(Out64+4*128+0,c40); _mm512_store_ps(Out64+4*128+16,c41); _mm512_store_ps(Out64+4*128+32,c42); _mm512_store_ps(Out64+4*128+48,c43);
        _mm512_store_ps(Out64+5*128+0,c50); _mm512_store_ps(Out64+5*128+16,c51); _mm512_store_ps(Out64+5*128+32,c52); _mm512_store_ps(Out64+5*128+48,c53);
    };

    #pragma omp parallel num_threads(n_threads)
    {
        // 1) Fused Build U, E_cur, e_scale, AND E_pack6[n_m6][K][6] in ONE pass!
        #pragma omp for schedule(static)
        for (int m6 = 0; m6 < n_m6; m6++) {
            const int r0 = m6 * 6;
            const int nr = (r0 + 6 <= N) ? 6 : (N - r0);
            float inv_s[6] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
            for (int rr = 0; rr < nr; rr++) {
                const int r = r0 + rr;
                const size_t row_off = (size_t)r * K;
                const size_t d_off = (size_t)r * nb;
                const uint8_t * st_row = states + row_off;
                const float * w_row = W_rot + row_off;
                float * u_row = U + row_off;
                float * e_row = E_cur + row_off;
                __m512 vmx = _mm512_set1_ps(1e-6f);
                for (int b = 0; b < nb; b++) {
                    const float d_val = fp16_u16_to_f32(d_in[d_off + b]);
                    d_cur[d_off + b] = d_val;
                    const __m512 vd = _mm512_set1_ps(d_val);
                    const int cs = b << 7;
                    float u_blk[128] __attribute__((aligned(64)));
                    for (int j = 0; j < 128; j++) u_blk[j] = C_use[st_row[cs + j]];
                    for (int j = 0; j < 128; j += 16) {
                        const __m512 vu = _mm512_load_ps(u_blk + j);
                        const __m512 vw = _mm512_loadu_ps(w_row + cs + j);
                        const __m512 ve = _mm512_fnmadd_ps(vu, vd, vw);
                        _mm512_storeu_ps(u_row + cs + j, vu);
                        _mm512_storeu_ps(e_row + cs + j, ve);
                        vmx = _mm512_max_ps(vmx, _mm512_and_ps(ve, v_sign_mask));
                    }
                }
                float mx = _mm512_reduce_max_ps(vmx);
                e_scale[r] = mx * 0.25f;
                inv_s[rr] = 4.0f / mx;
            }
            for (int rr = nr; rr < 6; rr++) e_scale[r0 + rr] = 1.0f;

            _Float16 * dst = E_pack6 + (size_t)m6 * K * 6;
            _Float16 tmp[6][16] __attribute__((aligned(64)));
            for (int k0 = 0; k0 < K; k0 += 16) {
                for (int rr = 0; rr < nr; rr++) {
                    const float * er = E_cur + (size_t)(r0 + rr) * K + k0;
                    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(er), _mm512_set1_ps(inv_s[rr]));
                    _mm256_store_si256((__m256i *)tmp[rr], _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
                }
                for (int rr = nr; rr < 6; rr++) memset(tmp[rr], 0, 32);
                for (int kk = 0; kk < 16; kk++) {
                    _Float16 * d = dst + (size_t)(k0 + kk) * 6;
                    d[0]=tmp[0][kk]; d[1]=tmp[1][kk]; d[2]=tmp[2][kk];
                    d[3]=tmp[3][kk]; d[4]=tmp[4][kk]; d[5]=tmp[5][kk];
                }
            }
        }

        // 2) Sweep over b = 0..nb-1 INSIDE THE SAME PARALLEL REGION!
        for (int sw = 0; sw < n_sweeps; sw++) {
            for (int b = 0; b < nb; b++) {
                const int cs = b << 7;
                const float * H_cc = H_damped + (size_t)cs * K + cs;
                const _Float16 * Hb = H_bcd.data + (size_t)b * K * 128;
                const float * hs = H_bcd.h_scale.data() + cs;

                #pragma omp single
                {
                    for (int i = 0; i < 128; i++) {
                        const float * src = H_cc + (size_t)i * K;
                        memcpy(Hcc_lo + i * 64, src + 0,  64 * sizeof(float));
                        memcpy(Hcc_hi + i * 64, src + 64, 64 * sizeof(float));
                    }
                }

                const __m512 hs0 = _mm512_loadu_ps(hs + 0),   hs1 = _mm512_loadu_ps(hs + 16);
                const __m512 hs2 = _mm512_loadu_ps(hs + 32),  hs3 = _mm512_loadu_ps(hs + 48);
                const __m512 hs4 = _mm512_loadu_ps(hs + 64),  hs5 = _mm512_loadu_ps(hs + 80);
                const __m512 hs6 = _mm512_loadu_ps(hs + 96),  hs7 = _mm512_loadu_ps(hs + 112);

                // MC6 up to 64 (384 rows -> EH_blk <= 196 KB in private 2MB L2; reads Hb ONCE per thread!)
                #pragma omp for schedule(static)
                for (int m_blk = 0; m_blk < n_mblk; m_blk++) {
                    const int m6_0 = m_blk * MC6;
                    const int m6_1 = (m6_0 + MC6 < n_m6) ? (m6_0 + MC6) : n_m6;
                    float EH_blk[MAX_MC6 * 6 * 128] __attribute__((aligned(64)));

                    for (int k0 = 0; k0 < K; k0 += KB) {
                        const int kb = (k0 + KB <= K) ? KB : (K - k0);
                        const int acc = (k0 > 0) ? 1 : 0;
                        const _Float16 * B_blk = Hb + (size_t)k0 * 128;
                        for (int m6 = m6_0; m6 < m6_1; m6++) {
                            const _Float16 * A_blk = E_pack6 + (size_t)m6 * K * 6 + (size_t)k0 * 6;
                            ukernel_6x128_f16_to_f32(kb, A_blk, B_blk, EH_blk + (size_t)(m6 - m6_0) * 6 * 128, 128, acc);
                        }
                    }

                    // Fuse 6-row-batched Hu_cc + d_star + E_cur/E_pack6 update while EH_blk is HOT in L2!
                    float Hu_grp[6 * 128] __attribute__((aligned(64)));
                    for (int m6 = m6_0; m6 < m6_1; m6++) {
                        const int r0 = m6 * 6;
                        const int nr = (r0 + 6 <= N) ? 6 : (N - r0);
                        if (nr == 6) {
                            const float * U_grp = U + (size_t)r0 * K + cs;
                            mul_u6_h64(U_grp, K, Hcc_lo, Hu_grp + 0);
                            mul_u6_h64(U_grp, K, Hcc_hi, Hu_grp + 64);
                        } else {
                            for (int rr = 0; rr < nr; rr++) {
                                const float * ur = U + (size_t)(r0 + rr) * K + cs;
                                __m512 h0=_mm512_setzero_ps(), h1=h0, h2=h0, h3=h0, h4=h0, h5=h0, h6=h0, h7=h0;
                                for (int k = 0; k < 128; k++) {
                                    const __m512 vu = _mm512_set1_ps(ur[k]);
                                    const float * lo = Hcc_lo + k * 64;
                                    const float * hi = Hcc_hi + k * 64;
                                    h0 = _mm512_fmadd_ps(vu, _mm512_load_ps(lo + 0),  h0);
                                    h1 = _mm512_fmadd_ps(vu, _mm512_load_ps(lo + 16), h1);
                                    h2 = _mm512_fmadd_ps(vu, _mm512_load_ps(lo + 32), h2);
                                    h3 = _mm512_fmadd_ps(vu, _mm512_load_ps(lo + 48), h3);
                                    h4 = _mm512_fmadd_ps(vu, _mm512_load_ps(hi + 0),  h4);
                                    h5 = _mm512_fmadd_ps(vu, _mm512_load_ps(hi + 16), h5);
                                    h6 = _mm512_fmadd_ps(vu, _mm512_load_ps(hi + 32), h6);
                                    h7 = _mm512_fmadd_ps(vu, _mm512_load_ps(hi + 48), h7);
                                }
                                float * dst = Hu_grp + rr * 128;
                                _mm512_store_ps(dst + 0,  h0); _mm512_store_ps(dst + 16,  h1);
                                _mm512_store_ps(dst + 32, h2); _mm512_store_ps(dst + 48,  h3);
                                _mm512_store_ps(dst + 64, h4); _mm512_store_ps(dst + 80,  h5);
                                _mm512_store_ps(dst + 96, h6); _mm512_store_ps(dst + 112, h7);
                            }
                        }

                        for (int rr = 0; rr < nr; rr++) {
                            const int r = r0 + rr;
                            const size_t d_idx = (size_t)r * nb + b;
                            const float d_old = d_cur[d_idx];
                            const float * ur = U + (size_t)r * K + cs;
                            const float * eh_raw = EH_blk + (size_t)((m6 - m6_0) * 6 + rr) * 128;
                            const float * hur = Hu_grp + rr * 128;

                            const __m512 ves = _mm512_set1_ps(e_scale[r]);
                            const __m512 vd  = _mm512_set1_ps(d_old);
                            __m512 u0=_mm512_loadu_ps(ur+0),   u1=_mm512_loadu_ps(ur+16);
                            __m512 u2=_mm512_loadu_ps(ur+32),  u3=_mm512_loadu_ps(ur+48);
                            __m512 u4=_mm512_loadu_ps(ur+64),  u5=_mm512_loadu_ps(ur+80);
                            __m512 u6=_mm512_loadu_ps(ur+96),  u7=_mm512_loadu_ps(ur+112);

                            __m512 h0=_mm512_load_ps(hur+0),   h1=_mm512_load_ps(hur+16);
                            __m512 h2=_mm512_load_ps(hur+32),  h3=_mm512_load_ps(hur+48);
                            __m512 h4=_mm512_load_ps(hur+64),  h5=_mm512_load_ps(hur+80);
                            __m512 h6=_mm512_load_ps(hur+96),  h7=_mm512_load_ps(hur+112);

                            __m512 e0=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+0),   ves), hs0);
                            __m512 e1=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+16),  ves), hs1);
                            __m512 e2=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+32),  ves), hs2);
                            __m512 e3=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+48),  ves), hs3);
                            __m512 e4=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+64),  ves), hs4);
                            __m512 e5=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+80),  ves), hs5);
                            __m512 e6=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+96),  ves), hs6);
                            __m512 e7=_mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(eh_raw+112), ves), hs7);

                            __m512 vn0 = _mm512_mul_ps(_mm512_fmadd_ps(vd, h0, e0), u0);
                            __m512 vn1 = _mm512_mul_ps(_mm512_fmadd_ps(vd, h1, e1), u1);
                            vn0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h2, e2), u2, vn0);
                            vn1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h3, e3), u3, vn1);
                            vn0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h4, e4), u4, vn0);
                            vn1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h5, e5), u5, vn1);
                            vn0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h6, e6), u6, vn0);
                            vn1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd, h7, e7), u7, vn1);

                            __m512 vd0 = _mm512_mul_ps(u0, h0);
                            __m512 vd1 = _mm512_mul_ps(u1, h1);
                            vd0 = _mm512_fmadd_ps(u2, h2, vd0); vd1 = _mm512_fmadd_ps(u3, h3, vd1);
                            vd0 = _mm512_fmadd_ps(u4, h4, vd0); vd1 = _mm512_fmadd_ps(u5, h5, vd1);
                            vd0 = _mm512_fmadd_ps(u6, h6, vd0); vd1 = _mm512_fmadd_ps(u7, h7, vd1);

                            const float num = _mm512_reduce_add_ps(_mm512_add_ps(vn0, vn1));
                            float den = _mm512_reduce_add_ps(_mm512_add_ps(vd0, vd1));
                            if (den < 1e-12f) den = 1e-12f;

                            const float raw_star = num / den;
                            const uint16_t h_star = f32_to_fp16_u16((raw_star < fp16_min_norm) ? fp16_min_norm : raw_star);
                            float d_star = fp16_u16_to_f32(h_star);
                            const float d_old_min = (d_old < 1e-6f) ? 1e-6f : d_old;
                            if ((!std::isfinite(d_star)) || (d_star < fp16_min_norm) || (d_star > 10.0f * d_old_min)) {
                                d_star = d_old;
                            } else {
                                d_out[d_idx] = h_star;
                                d_cur[d_idx] = d_star;
                            }

                            const float delta_d = d_star - d_old;
                            if (delta_d != 0.0f) {
                                const __m512 vdd = _mm512_set1_ps(delta_d);
                                float * er = E_cur + (size_t)r * K + cs;
                                _Float16 * ep_base = E_pack6 + (size_t)m6 * K * 6 + (size_t)cs * 6 + rr;
                                const float inv_es = 1.0f / e_scale[r];
                                const __m512 vies = _mm512_set1_ps(inv_es);
                                const __m512 vhi = _mm512_set1_ps(8.0f), vlo = _mm512_set1_ps(-8.0f);
                                for (int j = 0; j < 128; j += 16) {
                                    __m512 ne = _mm512_fnmadd_ps(_mm512_loadu_ps(ur + j), vdd, _mm512_loadu_ps(er + j));
                                    _mm512_storeu_ps(er + j, ne);
                                    __m512 sc = _mm512_min_ps(_mm512_max_ps(_mm512_mul_ps(ne, vies), vlo), vhi);
                                    _Float16 h16[16];
                                    _mm256_storeu_si256((__m256i *)h16, _mm512_cvtps_ph(sc, _MM_FROUND_TO_NEAREST_INT));
                                    for (int jj = 0; jj < 16; jj++) ep_base[(size_t)(j + jj) * 6] = h16[jj];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// =========================================================================
// Direct C++ Canonical GGML_TYPE_TCQ64 (51) Bit-Packer with Tail-Biting Check
// =========================================================================
static inline std::vector<uint8_t> pack_tcq64_tensor_c(
    const uint8_t * states_nk, // [N, K], values in 0..63
    const uint16_t * d_u16_nb, // [N, K/128]
    int N, int K, bool tail_biting = true
) {
    const int n_tiles = N / 64;
    const int n_sb = K / 128;
    const size_t sb_bytes = 2176;
    std::vector<uint8_t> out((size_t)n_tiles * n_sb * sb_bytes);

    for (int tl = 0; tl < n_tiles; tl++) {
        const int r0 = tl * 64;
        for (int sb = 0; sb < n_sb; sb++) {
            uint8_t * dst = out.data() + ((size_t)tl * n_sb + sb) * sb_bytes;
            const int c0 = sb * 128;

            // Pack 32 groups x 64 rows
            for (int g = 0; g < 32; g++) {
                uint8_t * cg = dst + g * 64;
                const int gc = c0 + g * 4;
                // Verify exact tail-biting bitshift closure along r = 0..63
                uint8_t s_chk[4];
                if (tail_biting) {
                    for (int c = 0; c < 4; c++) {
                        uint8_t u61 = states_nk[(size_t)(r0 + 61) * K + gc + c] & 3u;
                        uint8_t u62 = states_nk[(size_t)(r0 + 62) * K + gc + c] & 3u;
                        uint8_t u63 = states_nk[(size_t)(r0 + 63) * K + gc + c] & 3u;
                        s_chk[c] = (uint8_t)(((u61 << 4) | (u62 << 2) | u63) & 63u);
                        if (s_chk[c] != states_nk[(size_t)(r0 + 63) * K + gc + c]) {
                            fprintf(stderr, "Tail-biting closure violated at tl=%d sb=%d g=%d c=%d\n", tl, sb, g, c);
                            abort();
                        }
                    }
                } else {
                    s_chk[0] = s_chk[1] = s_chk[2] = s_chk[3] = 0;
                }
                for (int r = 0; r < 64; r++) {
                    const uint8_t * sr = states_nk + (size_t)(r0 + r) * K + gc;
                    uint8_t u0 = sr[0] & 3u, u1 = sr[1] & 3u, u2 = sr[2] & 3u, u3 = sr[3] & 3u;
                    s_chk[0] = (uint8_t)(((s_chk[0] << 2) | u0) & 63u);
                    s_chk[1] = (uint8_t)(((s_chk[1] << 2) | u1) & 63u);
                    s_chk[2] = (uint8_t)(((s_chk[2] << 2) | u2) & 63u);
                    s_chk[3] = (uint8_t)(((s_chk[3] << 2) | u3) & 63u);
                    if (s_chk[0] != sr[0] || s_chk[1] != sr[1] || s_chk[2] != sr[2] || s_chk[3] != sr[3]) {
                        fprintf(stderr, "Bitshift invariant violated at tl=%d sb=%d g=%d r=%d\n", tl, sb, g, r);
                        abort();
                    }
                    cg[r] = (uint8_t)(u0 | (u1 << 2) | (u2 << 4) | (u3 << 6));
                }
            }

            // Pack 64 x uint16_t FP16 row scales at bytes 2048..2175
            uint16_t * d_dst = (uint16_t *)(dst + 2048);
            for (int r = 0; r < 64; r++) {
                d_dst[r] = d_u16_nb[(size_t)(r0 + r) * n_sb + sb];
            }
        }
    }
    return out;
}

// Direct C++ Sasori v3.0 TCQ64-P (51, v3_packed=true, tail_biting=true) Bit-Packer
// Unpermutes permuted superblocks back to original column order using perm_blocks[pos] = orig_b.
static inline std::vector<uint8_t> pack_tcq64_v3_tensor_c(
    const uint8_t * states_nk, // [N, K] in permuted block order, values in 0..63
    const uint16_t * d_u16_nb, // [N, K/128] in permuted block order
    const int * perm_blocks,   // [K/128] perm_blocks[pos] = orig_b (or nullptr for identity)
    int N, int K
) {
    const int n_tiles = N / 64;
    const int n_sb = K / 128;
    const size_t sb_bytes = 2176;
    std::vector<uint8_t> out((size_t)n_tiles * n_sb * sb_bytes);

    for (int tl = 0; tl < n_tiles; tl++) {
        const int r0 = tl * 64;
        for (int pos = 0; pos < n_sb; pos++) {
            const int orig_b = perm_blocks ? perm_blocks[pos] : pos;
            uint8_t * dst = out.data() + ((size_t)tl * n_sb + orig_b) * sb_bytes;
            const int c0 = pos * 128;

            for (int g = 0; g < 32; g++) {
                uint8_t * cg = dst + g * 64;
                const int gc = c0 + g * 4;
                uint8_t u_buf[64][4];

                // Verify exact 64-row tail-biting bitshift closure along r = 0..63
                for (int c = 0; c < 4; c++) {
                    uint8_t u61 = states_nk[(size_t)(r0 + 61) * K + gc + c] & 3u;
                    uint8_t u62 = states_nk[(size_t)(r0 + 62) * K + gc + c] & 3u;
                    uint8_t u63 = states_nk[(size_t)(r0 + 63) * K + gc + c] & 3u;
                    uint8_t s_chk = (uint8_t)(((u61 << 4) | (u62 << 2) | u63) & 63u);
                    if (s_chk != states_nk[(size_t)(r0 + 63) * K + gc + c]) {
                        fprintf(stderr, "Tail-biting closure violated at tl=%d pos=%d g=%d c=%d\n", tl, pos, g, c);
                        abort();
                    }
                    for (int r = 0; r < 64; r++) {
                        uint8_t sr = states_nk[(size_t)(r0 + r) * K + gc + c];
                        uint8_t u = sr & 3u;
                        s_chk = (uint8_t)(((s_chk << 2) | u) & 63u);
                        if (s_chk != sr) {
                            fprintf(stderr, "Bitshift invariant violated at tl=%d pos=%d g=%d r=%d c=%d\n", tl, pos, g, r, c);
                            abort();
                        }
                        u_buf[r][c] = u;
                    }
                }

                // Pack sub-tile TCQ64-P layout: byte[64*g + 4*ri + c] = u[ri+0,c] | u[ri+16,c]<<2 | u[ri+32,c]<<4 | u[ri+48,c]<<6
                for (int ri = 0; ri < 16; ri++) {
                    for (int c = 0; c < 4; c++) {
                        cg[4 * ri + c] = (uint8_t)(
                              u_buf[ri +  0][c]
                            | (u_buf[ri + 16][c] << 2)
                            | (u_buf[ri + 32][c] << 4)
                            | (u_buf[ri + 48][c] << 6)
                        );
                    }
                }
            }

            // Pack 64 x uint16_t FP16 row scales at bytes 2048..2175
            uint16_t * d_dst = (uint16_t *)(dst + 2048);
            for (int r = 0; r < 64; r++) {
                d_dst[r] = d_u16_nb[(size_t)(r0 + r) * n_sb + pos];
            }
        }
    }
    return out;
}

} // namespace fq
