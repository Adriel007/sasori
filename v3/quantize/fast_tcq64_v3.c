#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*
 * Sasori v3.0 (Phase 16 Production) AVX-512 + OpenMP 64-state Bitshift TCQ kernels:
 *   1. Rate-2 TCQ64-P (2.125 bpw): optional per-row emission weight w_row[t] (Q1)
 *      + tail-biting top-k (tb4) + hoisted residual fast path option
 *   2. Rate-3 TCQ64_3S (3.125 bpw, sign-separated): tb4 Viterbi on |y| with positive C_mag[64]
 *      and exact sign bit b = (y < 0), optional per-row emission weight w_row[t] (Q1)
 *   3. Vectorized C/OpenMP bcd_scales_tcq64_v3_avx512 (supports 64-entry TCQ64 and
 *      128-entry sign-separated [+C_mag, -C_mag] LUTs)
 *
 * tb_mode convention:
 *   0     : zero-reset
 *   1..64 : tail-biting top-k closed cycle (k=4 -> tb4)
 *   -1    : free-init, free-end (codebook synthesis)
 */

static inline void find_topk_states(const float *dp_final, int k, int *idx_out) {
    int used[64];
    memset(used, 0, sizeof(used));
    if (k > 64) k = 64;
    for (int j = 0; j < k; j++) {
        int best_s = -1;
        float best_v = 1e38f;
        for (int s = 0; s < 64; s++) {
            if (!used[s] && dp_final[s] < best_v) {
                best_v = dp_final[s];
                best_s = s;
            }
        }
        if (best_s < 0) best_s = 0;
        idx_out[j] = best_s;
        used[best_s] = 1;
    }
}

/* ==================================================
 * RATE-2 TCQ64 / |y| TCQ64_3S CORE (optional w_row[t] >= 0)
 * ================================================== */

static inline float viterbi_bs64_w_core_avx512(
    const float *__restrict__ yb,
    const float *__restrict__ w_row, /* optional [L], NULL = unweighted */
    int L,
    const __m512 c0, const __m512 c1, const __m512 c2, const __m512 c3,
    const __m512i perm0, const __m512i perm1, const __m512i perm2, const __m512i perm3,
    const float *__restrict__ C,
    int init_state,
    int force_end_state,
    int do_traceback,
    float *dp_final_out,
    float *__restrict__ ob,
    int32_t *__restrict__ ib
) {
    uint16_t b0_stack[256];
    uint16_t b1_stack[256];
    uint16_t *b0_arr = NULL;
    uint16_t *b1_arr = NULL;
    if (do_traceback) {
        b0_arr = (L <= 256) ? b0_stack : (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
        b1_arr = (L <= 256) ? b1_stack : (uint16_t *)malloc((size_t)L * sizeof(uint16_t));
    }

    __m512 dp0, dp1, dp2, dp3;
    if (init_state < 0) {
        const __m512 zero = _mm512_setzero_ps();
        dp0 = zero; dp1 = zero; dp2 = zero; dp3 = zero;
    } else {
        const __m512 inf = _mm512_set1_ps(1e30f);
        const __m512 zero = _mm512_setzero_ps();
        const int g = init_state >> 4;
        const __mmask16 m = (__mmask16)(1u << (init_state & 15));
        dp0 = (g == 0) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
        dp1 = (g == 1) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
        dp2 = (g == 2) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
        dp3 = (g == 3) ? _mm512_mask_blend_ps(m, inf, zero) : inf;
    }

    for (int t = 0; t < L; t++) {
        __m512 best = dp0;
        const __mmask16 m1 = _mm512_cmp_ps_mask(dp1, best, _CMP_LT_OQ);
        best = _mm512_mask_blend_ps(m1, best, dp1);
        const __mmask16 m2 = _mm512_cmp_ps_mask(dp2, best, _CMP_LT_OQ);
        best = _mm512_mask_blend_ps(m2, best, dp2);
        const __mmask16 m3 = _mm512_cmp_ps_mask(dp3, best, _CMP_LT_OQ);
        best = _mm512_mask_blend_ps(m3, best, dp3);

        if (do_traceback) {
            const uint16_t nm3 = (uint16_t)(~m3);
            b0_arr[t] = (uint16_t)((m1 & (~m2) & nm3) | m3);
            b1_arr[t] = (uint16_t)((m2 & nm3) | m3);
        }

        const __m512 yv = _mm512_set1_ps(yb[t]);
        const __m512 e0 = _mm512_sub_ps(yv, c0);
        const __m512 e1 = _mm512_sub_ps(yv, c1);
        const __m512 e2 = _mm512_sub_ps(yv, c2);
        const __m512 e3 = _mm512_sub_ps(yv, c3);

        if (w_row != NULL) {
            const __m512 vw = _mm512_set1_ps(w_row[t]);
            dp0 = _mm512_fmadd_ps(_mm512_mul_ps(e0, e0), vw, _mm512_permutexvar_ps(perm0, best));
            dp1 = _mm512_fmadd_ps(_mm512_mul_ps(e1, e1), vw, _mm512_permutexvar_ps(perm1, best));
            dp2 = _mm512_fmadd_ps(_mm512_mul_ps(e2, e2), vw, _mm512_permutexvar_ps(perm2, best));
            dp3 = _mm512_fmadd_ps(_mm512_mul_ps(e3, e3), vw, _mm512_permutexvar_ps(perm3, best));
        } else {
            dp0 = _mm512_fmadd_ps(e0, e0, _mm512_permutexvar_ps(perm0, best));
            dp1 = _mm512_fmadd_ps(e1, e1, _mm512_permutexvar_ps(perm1, best));
            dp2 = _mm512_fmadd_ps(e2, e2, _mm512_permutexvar_ps(perm2, best));
            dp3 = _mm512_fmadd_ps(e3, e3, _mm512_permutexvar_ps(perm3, best));
        }
    }

    float dp_final[64] __attribute__((aligned(64)));
    _mm512_store_ps(dp_final + 0,  dp0);
    _mm512_store_ps(dp_final + 16, dp1);
    _mm512_store_ps(dp_final + 32, dp2);
    _mm512_store_ps(dp_final + 48, dp3);

    if (dp_final_out != NULL) {
        memcpy(dp_final_out, dp_final, 64 * sizeof(float));
    }

    int cur = 0;
    float best_s = dp_final[0];
    if (force_end_state >= 0) {
        cur = force_end_state;
        best_s = dp_final[cur];
    } else {
        for (int s = 1; s < 64; s++) {
            if (dp_final[s] < best_s) {
                best_s = dp_final[s];
                cur = s;
            }
        }
    }

    if (do_traceback) {
        for (int t = L - 1; t >= 0; t--) {
            if (ob) ob[t] = C[cur];
            if (ib) ib[t] = cur;
            const int q = cur >> 2;
            const int k = ((b0_arr[t] >> q) & 1) | (((b1_arr[t] >> q) & 1) << 1);
            cur = (k << 4) | q;
        }
        if (L > 256) {
            free(b0_arr);
            free(b1_arr);
        }
    }
    return best_s;
}

static inline float viterbi_bs64_w_mode_avx512(
    const float *__restrict__ yb,
    const float *__restrict__ w_row,
    int L,
    const __m512 c0, const __m512 c1, const __m512 c2, const __m512 c3,
    const __m512i perm0, const __m512i perm1, const __m512i perm2, const __m512i perm3,
    const float *__restrict__ C,
    int tb_mode,
    float *__restrict__ ob,
    int32_t *__restrict__ ib
) {
    if (tb_mode == 0) {
        return viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                                          0, -1, 1, NULL, ob, ib);
    }
    if (tb_mode < 0) {
        return viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                                          -1, -1, 1, NULL, ob, ib);
    }
    float dp1[64] __attribute__((aligned(64)));
    viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                               -1, -1, 0, dp1, NULL, NULL);
    int k = (tb_mode >= 1 && tb_mode <= 64) ? tb_mode : 1;
    if (k == 1) {
        int s_star = 0;
        float best_v = dp1[0];
        for (int s = 1; s < 64; s++) if (dp1[s] < best_v) { best_v = dp1[s]; s_star = s; }
        return viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                                          s_star, s_star, 1, NULL, ob, ib);
    }
    int cands[64];
    find_topk_states(dp1, k, cands);
    int best_s = cands[0];
    float best_cost = 1e38f;
    for (int j = 0; j < k; j++) {
        int sc = cands[j];
        float cost = viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                                                sc, sc, 0, NULL, NULL, NULL);
        if (cost < best_cost) { best_cost = cost; best_s = sc; }
    }
    return viterbi_bs64_w_core_avx512(yb, w_row, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3, C,
                                      best_s, best_s, 1, NULL, ob, ib);
}

void viterbi_bs64_w_batch(
    const float *Y, const float *W_row, int B, int L, const float *C, int tb_mode,
    float *Y_out, int32_t *idx_out, float *cost_out
) {
    const __m512 c0 = _mm512_loadu_ps(C + 0);
    const __m512 c1 = _mm512_loadu_ps(C + 16);
    const __m512 c2 = _mm512_loadu_ps(C + 32);
    const __m512 c3 = _mm512_loadu_ps(C + 48);
    const __m512i perm0 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i perm1 = _mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m512i perm2 = _mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m512i perm3 = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);

    #pragma omp parallel for schedule(static) if(B >= 16)
    for (int b = 0; b < B; b++) {
        const float *yb = Y + (size_t)b * L;
        const float *wb = W_row ? (W_row + (size_t)b * L) : NULL;
        float *ob = Y_out ? (Y_out + (size_t)b * L) : NULL;
        int32_t *ib = idx_out ? (idx_out + (size_t)b * L) : NULL;
        float c = viterbi_bs64_w_mode_avx512(yb, wb, L, c0, c1, c2, c3, perm0, perm1, perm2, perm3,
                                             C, tb_mode, ob, ib);
        if (cost_out) cost_out[b] = c;
    }
}

/* GPTQ block for TCQ64-P (2-bit) with optional per-row weight w_row_all[N] (NULL = unweighted). */
void gptq_block_tcq64_v3_avx512(
    const float *__restrict__ W1,
    const float *__restrict__ Hinv1,
    const float *__restrict__ sc_v,
    const float *__restrict__ w_row_all,
    const float *__restrict__ C,
    int N,
    int BS,
    int K_full,
    int col_off,
    int n_threads,
    int tb_mode,
    float *__restrict__ Err1,
    uint8_t *__restrict__ states_nk
) {
    const int n_tiles = N >> 6;
    const __m512 c0 = _mm512_loadu_ps(C + 0);
    const __m512 c1 = _mm512_loadu_ps(C + 16);
    const __m512 c2 = _mm512_loadu_ps(C + 32);
    const __m512 c3 = _mm512_loadu_ps(C + 48);
    const __m512i perm0 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i perm1 = _mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m512i perm2 = _mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m512i perm3 = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);

    #pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1 && n_tiles >= 4)
    for (int tl = 0; tl < n_tiles; tl++) {
        const int r0 = tl << 6;
        float wt[128 * 64] __attribute__((aligned(64)));
        float sc_t[64] __attribute__((aligned(64)));
        float inv_sc_t[64] __attribute__((aligned(64)));
        float y_buf[64] __attribute__((aligned(64)));
        float q_buf[64] __attribute__((aligned(64)));
        int32_t ix_buf[64] __attribute__((aligned(64)));
        const float *w_tile = w_row_all ? (w_row_all + r0) : NULL;

        for (int r = 0; r < 64; r++) {
            const float s = sc_v[r0 + r];
            sc_t[r] = s;
            inv_sc_t[r] = 1.0f / s;
            const float *wrow = W1 + (size_t)(r0 + r) * BS;
            for (int c = 0; c < BS; c++) wt[c * 64 + r] = wrow[c];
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
            float *wcol = wt + jj * 64;
            const __m512 w0 = _mm512_load_ps(wcol + 0);
            const __m512 w1 = _mm512_load_ps(wcol + 16);
            const __m512 w2 = _mm512_load_ps(wcol + 32);
            const __m512 w3 = _mm512_load_ps(wcol + 48);

            _mm512_store_ps(y_buf + 0,  _mm512_mul_ps(w0, v_inv_sc0));
            _mm512_store_ps(y_buf + 16, _mm512_mul_ps(w1, v_inv_sc1));
            _mm512_store_ps(y_buf + 32, _mm512_mul_ps(w2, v_inv_sc2));
            _mm512_store_ps(y_buf + 48, _mm512_mul_ps(w3, v_inv_sc3));

            viterbi_bs64_w_mode_avx512(y_buf, w_tile, 64, c0, c1, c2, c3, perm0, perm1, perm2, perm3,
                                       C, tb_mode, q_buf, ix_buf);

            float d_jj = Hinv1[jj * BS + jj];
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

            for (int r = 0; r < 64; r++) states_nk[(size_t)(r0 + r) * K_full + (col_off + jj)] = (uint8_t)ix_buf[r];

            const float *hrow = Hinv1 + jj * BS;
            for (int j2 = jj + 1; j2 < BS; j2++) {
                const __m512 h = _mm512_set1_ps(hrow[j2]);
                float *dst = wt + j2 * 64;
                _mm512_store_ps(dst + 0,  _mm512_fnmadd_ps(e0, h, _mm512_load_ps(dst + 0)));
                _mm512_store_ps(dst + 16, _mm512_fnmadd_ps(e1, h, _mm512_load_ps(dst + 16)));
                _mm512_store_ps(dst + 32, _mm512_fnmadd_ps(e2, h, _mm512_load_ps(dst + 32)));
                _mm512_store_ps(dst + 48, _mm512_fnmadd_ps(e3, h, _mm512_load_ps(dst + 48)));
            }
        }
        for (int r = 0; r < 64; r++) {
            float *erow = Err1 + (size_t)(r0 + r) * BS;
            for (int c = 0; c < BS; c++) erow[c] = wt[c * 64 + r];
        }
    }
}

/* ==================================================================
 * RATE-3 TCQ64_3S (sign-separated: positive C_mag[64] + exact sign)
 * Combined index: code_idx = state (0..63) | (sign_bit << 6)
 * where sign_bit = (y[t] < 0.0f) ? 1 : 0.
 * ================================================================== */

void gptq_block_tcq64_3s_avx512(
    const float *__restrict__ W1,
    const float *__restrict__ Hinv1,
    const float *__restrict__ sc_v,
    const float *__restrict__ w_row_all,
    const float *__restrict__ C_mag,
    int N,
    int BS,
    int K_full,
    int col_off,
    int n_threads,
    int tb_mode,
    float *__restrict__ Err1,
    uint8_t *__restrict__ states128_nk
) {
    const int n_tiles = N >> 6;
    const __m512 c0 = _mm512_loadu_ps(C_mag + 0);
    const __m512 c1 = _mm512_loadu_ps(C_mag + 16);
    const __m512 c2 = _mm512_loadu_ps(C_mag + 32);
    const __m512 c3 = _mm512_loadu_ps(C_mag + 48);
    const __m512i perm0 = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i perm1 = _mm512_setr_epi32(4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7);
    const __m512i perm2 = _mm512_setr_epi32(8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11);
    const __m512i perm3 = _mm512_setr_epi32(12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15);
    const __m512 absm = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));

    #pragma omp parallel for num_threads(n_threads) schedule(static) if(n_threads > 1 && n_tiles >= 4)
    for (int tl = 0; tl < n_tiles; tl++) {
        const int r0 = tl << 6;
        float wt[128 * 64] __attribute__((aligned(64)));
        float sc_t[64] __attribute__((aligned(64)));
        float inv_sc_t[64] __attribute__((aligned(64)));
        float y_abs[64] __attribute__((aligned(64)));
        float y_sgn[64] __attribute__((aligned(64)));
        float q_buf[64] __attribute__((aligned(64)));
        int32_t ix_buf[64] __attribute__((aligned(64)));
        const float *w_tile = w_row_all ? (w_row_all + r0) : NULL;

        for (int r = 0; r < 64; r++) {
            const float s = sc_v[r0 + r];
            sc_t[r] = s;
            inv_sc_t[r] = 1.0f / s;
            const float *wrow = W1 + (size_t)(r0 + r) * BS;
            for (int c = 0; c < BS; c++) wt[c * 64 + r] = wrow[c];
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
            float *wcol = wt + jj * 64;
            const __m512 w0 = _mm512_load_ps(wcol + 0);
            const __m512 w1 = _mm512_load_ps(wcol + 16);
            const __m512 w2 = _mm512_load_ps(wcol + 32);
            const __m512 w3 = _mm512_load_ps(wcol + 48);

            const __m512 y0 = _mm512_mul_ps(w0, v_inv_sc0);
            const __m512 y1 = _mm512_mul_ps(w1, v_inv_sc1);
            const __m512 y2 = _mm512_mul_ps(w2, v_inv_sc2);
            const __m512 y3 = _mm512_mul_ps(w3, v_inv_sc3);

            _mm512_store_ps(y_sgn + 0,  y0);
            _mm512_store_ps(y_sgn + 16, y1);
            _mm512_store_ps(y_sgn + 32, y2);
            _mm512_store_ps(y_sgn + 48, y3);

            _mm512_store_ps(y_abs + 0,  _mm512_and_ps(y0, absm));
            _mm512_store_ps(y_abs + 16, _mm512_and_ps(y1, absm));
            _mm512_store_ps(y_abs + 32, _mm512_and_ps(y2, absm));
            _mm512_store_ps(y_abs + 48, _mm512_and_ps(y3, absm));

            viterbi_bs64_w_mode_avx512(y_abs, w_tile, 64, c0, c1, c2, c3, perm0, perm1, perm2, perm3,
                                       C_mag, tb_mode, q_buf, ix_buf);

            for (int r = 0; r < 64; r++) {
                const int neg = (y_sgn[r] < 0.0f) ? 1 : 0;
                const float mag = q_buf[r];
                q_buf[r] = neg ? -mag : mag;
                states128_nk[(size_t)(r0 + r) * K_full + (col_off + jj)] = (uint8_t)(ix_buf[r] | (neg << 6));
            }

            float d_jj = Hinv1[jj * BS + jj];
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

            const float *hrow = Hinv1 + jj * BS;
            for (int j2 = jj + 1; j2 < BS; j2++) {
                const __m512 h = _mm512_set1_ps(hrow[j2]);
                float *dst = wt + j2 * 64;
                _mm512_store_ps(dst + 0,  _mm512_fnmadd_ps(e0, h, _mm512_load_ps(dst + 0)));
                _mm512_store_ps(dst + 16, _mm512_fnmadd_ps(e1, h, _mm512_load_ps(dst + 16)));
                _mm512_store_ps(dst + 32, _mm512_fnmadd_ps(e2, h, _mm512_load_ps(dst + 32)));
                _mm512_store_ps(dst + 48, _mm512_fnmadd_ps(e3, h, _mm512_load_ps(dst + 48)));
            }
        }
        for (int r = 0; r < 64; r++) {
            float *erow = Err1 + (size_t)(r0 + r) * BS;
            for (int c = 0; c < BS; c++) erow[c] = wt[c * 64 + r];
        }
    }
}

/* ===================================================
 * Vectorized C/OpenMP AVX-512 BCD scale refit (v3)
 * Works for 64-entry TCQ64 and 128-entry TCQ64_3S ([+C_mag, -C_mag])
 * =================================================== */

static inline float tcq64_fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline uint16_t tcq64_f32_to_fp16_rne(float f) {
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

typedef void (*mkl_sgemm_fn)(
    const char *transa, const char *transb,
    const int *m, const int *n, const int *k,
    const float *alpha,
    const float *a, const int *lda,
    const float *b, const int *ldb,
    const float *beta,
    float *c, const int *ldc
);

int bcd_scales_tcq64_v3_avx512(
    const float *__restrict__ W_rot,
    const uint8_t *__restrict__ states,
    const float *__restrict__ C_use,
    const float *__restrict__ H_damped,
    const uint16_t *__restrict__ d_in,
    int N,
    int K,
    int n_sweeps,
    int n_threads,
    void *sgemm_ptr,
    uint16_t *__restrict__ d_out
) {
    if (K <= 0 || (K & 127) != 0 || N <= 0) {
        return -1;
    }
    const int nb = K >> 7;
    const size_t nk = (size_t)N * (size_t)K;
    const size_t nnb = (size_t)N * (size_t)nb;
    const float fp16_min_norm = 6.103515625e-5f;

    float *U = NULL;
    float *E_cur = NULL;
    float *d_cur = NULL;
    float *EH_c = NULL;
    float *Hu_cc = NULL;

    if (posix_memalign((void **)&U, 64, nk * sizeof(float)) != 0 ||
        posix_memalign((void **)&E_cur, 64, nk * sizeof(float)) != 0 ||
        posix_memalign((void **)&d_cur, 64, nnb * sizeof(float)) != 0 ||
        posix_memalign((void **)&EH_c, 64, (size_t)N * 128u * sizeof(float)) != 0 ||
        posix_memalign((void **)&Hu_cc, 64, (size_t)N * 128u * sizeof(float)) != 0) {
        free(U); free(E_cur); free(d_cur); free(EH_c); free(Hu_cc);
        return -1;
    }

    memcpy(d_out, d_in, nnb * sizeof(uint16_t));

    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int r = 0; r < N; r++) {
        const size_t row_off = (size_t)r * K;
        const size_t d_off = (size_t)r * nb;
        const uint8_t *st_row = states + row_off;
        const float *w_row = W_rot + row_off;
        float *u_row = U + row_off;
        float *e_row = E_cur + row_off;
        for (int b = 0; b < nb; b++) {
            const float d_val = tcq64_fp16_to_f32(d_in[d_off + b]);
            d_cur[d_off + b] = d_val;
            const __m512 vd = _mm512_set1_ps(d_val);
            const int cs = b << 7;
            float u_blk[128] __attribute__((aligned(64)));
            for (int j = 0; j < 128; j++) {
                u_blk[j] = C_use[st_row[cs + j]];
            }
            for (int j = 0; j < 128; j += 16) {
                const __m512 vu = _mm512_load_ps(u_blk + j);
                const __m512 vw = _mm512_loadu_ps(w_row + cs + j);
                _mm512_storeu_ps(u_row + cs + j, vu);
                _mm512_storeu_ps(e_row + cs + j, _mm512_fnmadd_ps(vu, vd, vw));
            }
        }
    }

    mkl_sgemm_fn sgemm = (mkl_sgemm_fn)sgemm_ptr;
    const float one = 1.0f;
    const float zero = 0.0f;
    const int c_128 = 128;
    const int c_N = N;
    const int c_K = K;

    for (int sw = 0; sw < n_sweeps; sw++) {
        for (int b = 0; b < nb; b++) {
            const int cs = b << 7;
            const float *H_rows = H_damped + (size_t)cs * K;
            const float *H_cc   = H_rows + cs;

            if (sgemm != NULL) {
                sgemm("T", "N", &c_128, &c_N, &c_K, &one,
                      H_rows, &c_K, E_cur, &c_K, &zero, EH_c, &c_128);
                sgemm("N", "N", &c_128, &c_N, &c_128, &one,
                      H_cc, &c_K, U + cs, &c_K, &zero, Hu_cc, &c_128);
            } else {
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int r = 0; r < N; r++) {
                    const float *er = E_cur + (size_t)r * K;
                    const float *ur = U + (size_t)r * K + cs;
                    float *ehr = EH_c + (size_t)r * 128u;
                    float *hur = Hu_cc + (size_t)r * 128u;
                    for (int j = 0; j < 128; j++) {
                        const float *hrow = H_rows + (size_t)j * K;
                        __m512 acc = _mm512_setzero_ps();
                        for (int k = 0; k < K; k += 16) {
                            acc = _mm512_fmadd_ps(_mm512_loadu_ps(er + k), _mm512_loadu_ps(hrow + k), acc);
                        }
                        ehr[j] = _mm512_reduce_add_ps(acc);
                        __m512 hacc = _mm512_setzero_ps();
                        for (int k = 0; k < 128; k += 16) {
                            hacc = _mm512_fmadd_ps(_mm512_loadu_ps(ur + k), _mm512_loadu_ps(hrow + cs + k), hacc);
                        }
                        hur[j] = _mm512_reduce_add_ps(hacc);
                    }
                }
            }

            #pragma omp parallel for num_threads(n_threads) schedule(static)
            for (int r = 0; r < N; r++) {
                const size_t d_idx = (size_t)r * nb + b;
                const float d_old = d_cur[d_idx];
                const __m512 vd_old = _mm512_set1_ps(d_old);
                const float *ur = U + (size_t)r * K + cs;
                const float *ehr = EH_c + (size_t)r * 128u;
                const float *hur = Hu_cc + (size_t)r * 128u;

                __m512 vnum0 = _mm512_setzero_ps();
                __m512 vnum1 = _mm512_setzero_ps();
                __m512 vden0 = _mm512_setzero_ps();
                __m512 vden1 = _mm512_setzero_ps();

                for (int j = 0; j < 128; j += 32) {
                    const __m512 u0 = _mm512_loadu_ps(ur + j);
                    const __m512 e0 = _mm512_load_ps(ehr + j);
                    const __m512 h0 = _mm512_load_ps(hur + j);
                    vnum0 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd_old, h0, e0), u0, vnum0);
                    vden0 = _mm512_fmadd_ps(u0, h0, vden0);

                    const __m512 u1 = _mm512_loadu_ps(ur + j + 16);
                    const __m512 e1 = _mm512_load_ps(ehr + j + 16);
                    const __m512 h1 = _mm512_load_ps(hur + j + 16);
                    vnum1 = _mm512_fmadd_ps(_mm512_fmadd_ps(vd_old, h1, e1), u1, vnum1);
                    vden1 = _mm512_fmadd_ps(u1, h1, vden1);
                }

                const float num = _mm512_reduce_add_ps(_mm512_add_ps(vnum0, vnum1));
                float den = _mm512_reduce_add_ps(_mm512_add_ps(vden0, vden1));
                if (den < 1e-12f) den = 1e-12f;

                const float raw_star = num / den;
                const float clamped = (raw_star < fp16_min_norm) ? fp16_min_norm : raw_star;
                const uint16_t h_star = tcq64_f32_to_fp16_rne(clamped);
                float d_star = tcq64_fp16_to_f32(h_star);

                const float d_old_min = (d_old < 1e-6f) ? 1e-6f : d_old;
                const int bad = (!isfinite(d_star)) || (d_star < fp16_min_norm) || (d_star > 10.0f * d_old_min);
                if (bad) {
                    d_star = d_old;
                } else {
                    d_out[d_idx] = h_star;
                    d_cur[d_idx] = d_star;
                }

                const float delta_d = d_star - d_old;
                if (delta_d != 0.0f) {
                    const __m512 vdd = _mm512_set1_ps(delta_d);
                    float *er = E_cur + (size_t)r * K + cs;
                    for (int j = 0; j < 128; j += 16) {
                        const __m512 ve = _mm512_loadu_ps(er + j);
                        const __m512 vu = _mm512_loadu_ps(ur + j);
                        _mm512_storeu_ps(er + j, _mm512_fnmadd_ps(vu, vdd, ve));
                    }
                }
            }
        }
    }

    free(U);
    free(E_cur);
    free(d_cur);
    free(EH_c);
    free(Hu_cc);
    return 0;
}
