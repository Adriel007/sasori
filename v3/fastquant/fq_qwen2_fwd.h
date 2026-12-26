#pragma once

#include "fq_f16_blas.h"
#include "fq_gguf.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <string>
#include <vector>

namespace fq {

static inline double wall_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

struct Qwen2Config {
    int n_layers = 28;
    int hidden = 1536;
    int inter = 8960;
    int n_heads = 12;
    int n_kv_heads = 2;
    int head_dim = 128;
    float rms_eps = 1e-6f;
    double rope_theta = 1000000.0;
};

struct RopeTable {
    int seq_len = 512;
    int half_dim = 64;
    std::vector<float> cos_tab; // [seq_len][half_dim]
    std::vector<float> sin_tab; // [seq_len][half_dim]

    void init(int seq_len_, int head_dim_, double theta) {
        seq_len = seq_len_;
        half_dim = head_dim_ / 2;
        cos_tab.resize((size_t)seq_len * half_dim);
        sin_tab.resize((size_t)seq_len * half_dim);
        std::vector<double> inv_freq(half_dim);
        for (int i = 0; i < half_dim; i++) {
            inv_freq[i] = 1.0 / pow(theta, (2.0 * i) / (double)head_dim_);
        }
        for (int p = 0; p < seq_len; p++) {
            for (int i = 0; i < half_dim; i++) {
                double ang = (double)p * inv_freq[i];
                cos_tab[(size_t)p * half_dim + i] = (float)cos(ang);
                sin_tab[(size_t)p * half_dim + i] = (float)sin(ang);
            }
        }
    }
};

static inline void embed_tokens_f16_to_f32(
    const GgufReader & gguf, const int32_t * tokens, int n_tok, int hidden,
    float * hs_out, int n_threads
) {
    const _Float16 * emb = (const _Float16 *)gguf.tensor_data("token_embd.weight");
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < n_tok; t++) {
        const _Float16 * src = emb + (size_t)tokens[t] * hidden;
        float * dst = hs_out + (size_t)t * hidden;
        for (int i = 0; i < hidden; i += 16) {
            __m256i h = _mm256_loadu_si256((const __m256i *)(src + i));
            _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
        }
    }
}

static inline void rmsnorm_f32(
    const float * __restrict__ x, const float * __restrict__ w,
    float * __restrict__ out, int M, int D, float eps, int n_threads
) {
    const float inv_d = 1.0f / (float)D;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int m = 0; m < M; m++) {
        const float * xr = x + (size_t)m * D;
        float * yr = out + (size_t)m * D;
        __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
        for (int i = 0; i < D; i += 32) {
            __m512 v0 = _mm512_loadu_ps(xr + i);
            __m512 v1 = _mm512_loadu_ps(xr + i + 16);
            s0 = _mm512_fmadd_ps(v0, v0, s0);
            s1 = _mm512_fmadd_ps(v1, v1, s1);
        }
        float ms = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * inv_d;
        const __m512 vinv = _mm512_set1_ps(1.0f / sqrtf(ms + eps));
        for (int i = 0; i < D; i += 16) {
            __m512 vx = _mm512_loadu_ps(xr + i);
            __m512 vw = _mm512_loadu_ps(w + i);
            _mm512_storeu_ps(yr + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
        }
    }
}

static inline void apply_rope_neox_inplace(
    float * __restrict__ X, int n_chunks, int seq_len, int n_heads, int head_dim,
    const RopeTable & rope, int n_threads
) {
    const int half = head_dim / 2;
    const int row_stride = n_heads * head_dim;
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int idx = 0; idx < n_chunks * seq_len; idx++) {
        const int pos = idx % seq_len;
        const float * ct = rope.cos_tab.data() + (size_t)pos * half;
        const float * st = rope.sin_tab.data() + (size_t)pos * half;
        float * row = X + (size_t)idx * row_stride;
        for (int h = 0; h < n_heads; h++) {
            float * v = row + h * head_dim;
            for (int i = 0; i < half; i += 16) {
                __m512 a = _mm512_loadu_ps(v + i);
                __m512 b = _mm512_loadu_ps(v + half + i);
                __m512 vc = _mm512_loadu_ps(ct + i);
                __m512 vs = _mm512_loadu_ps(st + i);
                _mm512_storeu_ps(v + i,        _mm512_fnmadd_ps(b, vs, _mm512_mul_ps(a, vc)));
                _mm512_storeu_ps(v + half + i, _mm512_fmadd_ps(a, vs, _mm512_mul_ps(b, vc)));
            }
        }
    }
}

static inline void causal_gqa_attention_f32(
    const float * __restrict__ Q, // [n_chunks, seq, n_heads * 128]
    const float * __restrict__ K, // [n_chunks, seq, n_kv_heads * 128]
    const float * __restrict__ V, // [n_chunks, seq, n_kv_heads * 128]
    float * __restrict__ O,       // [n_chunks, seq, n_heads * 128]
    int n_chunks, int seq_len, int n_heads, int n_kv_heads, int head_dim, int n_threads
) {
    const int kv_group = n_heads / n_kv_heads;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int q_stride = n_heads * head_dim;
    const int kv_stride = n_kv_heads * head_dim;

    #pragma omp parallel for num_threads(n_threads) schedule(static) collapse(2)
    for (int c = 0; c < n_chunks; c++) {
        for (int kvh = 0; kvh < n_kv_heads; kvh++) {
            const float * K_base = K + (size_t)c * seq_len * kv_stride + kvh * head_dim;
            const float * V_base = V + (size_t)c * seq_len * kv_stride + kvh * head_dim;

            // Gather K_h and V_h ONCE per KV head (shared across all 6 query heads!)
            float Kh[512 * 128] __attribute__((aligned(64)));
            float Vh[512 * 128] __attribute__((aligned(64)));
            for (int s = 0; s < seq_len; s++) {
                memcpy(Kh + s * 128, K_base + (size_t)s * kv_stride, 128 * sizeof(float));
                memcpy(Vh + s * 128, V_base + (size_t)s * kv_stride, 128 * sizeof(float));
            }

            float scores[512] __attribute__((aligned(64)));
            for (int g = 0; g < kv_group; g++) {
                const int h = kvh * kv_group + g;
                const float * Q_base = Q + (size_t)c * seq_len * q_stride + h * head_dim;
                float * O_base = O + (size_t)c * seq_len * q_stride + h * head_dim;
                for (int t = 0; t < seq_len; t++) {
                const float * qt = Q_base + (size_t)t * q_stride;
                const __m512 q0 = _mm512_loadu_ps(qt + 0),   q1 = _mm512_loadu_ps(qt + 16);
                const __m512 q2 = _mm512_loadu_ps(qt + 32),  q3 = _mm512_loadu_ps(qt + 48);
                const __m512 q4 = _mm512_loadu_ps(qt + 64),  q5 = _mm512_loadu_ps(qt + 80);
                const __m512 q6 = _mm512_loadu_ps(qt + 96),  q7 = _mm512_loadu_ps(qt + 112);

                float mx = -1e38f;
                int s = 0;
                for (; s + 4 <= t + 1; s += 4) {
                    const float * k0p = Kh + (s + 0) * 128;
                    const float * k1p = Kh + (s + 1) * 128;
                    const float * k2p = Kh + (s + 2) * 128;
                    const float * k3p = Kh + (s + 3) * 128;
                    __m512 a0 = _mm512_mul_ps(q0, _mm512_load_ps(k0p + 0));
                    __m512 a1 = _mm512_mul_ps(q0, _mm512_load_ps(k1p + 0));
                    __m512 a2 = _mm512_mul_ps(q0, _mm512_load_ps(k2p + 0));
                    __m512 a3 = _mm512_mul_ps(q0, _mm512_load_ps(k3p + 0));
                    a0 = _mm512_fmadd_ps(q1, _mm512_load_ps(k0p + 16), a0);
                    a1 = _mm512_fmadd_ps(q1, _mm512_load_ps(k1p + 16), a1);
                    a2 = _mm512_fmadd_ps(q1, _mm512_load_ps(k2p + 16), a2);
                    a3 = _mm512_fmadd_ps(q1, _mm512_load_ps(k3p + 16), a3);
                    a0 = _mm512_fmadd_ps(q2, _mm512_load_ps(k0p + 32), a0);
                    a1 = _mm512_fmadd_ps(q2, _mm512_load_ps(k1p + 32), a1);
                    a2 = _mm512_fmadd_ps(q2, _mm512_load_ps(k2p + 32), a2);
                    a3 = _mm512_fmadd_ps(q2, _mm512_load_ps(k3p + 32), a3);
                    a0 = _mm512_fmadd_ps(q3, _mm512_load_ps(k0p + 48), a0);
                    a1 = _mm512_fmadd_ps(q3, _mm512_load_ps(k1p + 48), a1);
                    a2 = _mm512_fmadd_ps(q3, _mm512_load_ps(k2p + 48), a2);
                    a3 = _mm512_fmadd_ps(q3, _mm512_load_ps(k3p + 48), a3);
                    a0 = _mm512_fmadd_ps(q4, _mm512_load_ps(k0p + 64), a0);
                    a1 = _mm512_fmadd_ps(q4, _mm512_load_ps(k1p + 64), a1);
                    a2 = _mm512_fmadd_ps(q4, _mm512_load_ps(k2p + 64), a2);
                    a3 = _mm512_fmadd_ps(q4, _mm512_load_ps(k3p + 64), a3);
                    a0 = _mm512_fmadd_ps(q5, _mm512_load_ps(k0p + 80), a0);
                    a1 = _mm512_fmadd_ps(q5, _mm512_load_ps(k1p + 80), a1);
                    a2 = _mm512_fmadd_ps(q5, _mm512_load_ps(k2p + 80), a2);
                    a3 = _mm512_fmadd_ps(q5, _mm512_load_ps(k3p + 80), a3);
                    a0 = _mm512_fmadd_ps(q6, _mm512_load_ps(k0p + 96), a0);
                    a1 = _mm512_fmadd_ps(q6, _mm512_load_ps(k1p + 96), a1);
                    a2 = _mm512_fmadd_ps(q6, _mm512_load_ps(k2p + 96), a2);
                    a3 = _mm512_fmadd_ps(q6, _mm512_load_ps(k3p + 96), a3);
                    a0 = _mm512_fmadd_ps(q7, _mm512_load_ps(k0p + 112), a0);
                    a1 = _mm512_fmadd_ps(q7, _mm512_load_ps(k1p + 112), a1);
                    a2 = _mm512_fmadd_ps(q7, _mm512_load_ps(k2p + 112), a2);
                    a3 = _mm512_fmadd_ps(q7, _mm512_load_ps(k3p + 112), a3);
                    float sc0 = _mm512_reduce_add_ps(a0) * scale;
                    float sc1 = _mm512_reduce_add_ps(a1) * scale;
                    float sc2 = _mm512_reduce_add_ps(a2) * scale;
                    float sc3 = _mm512_reduce_add_ps(a3) * scale;
                    scores[s+0] = sc0; scores[s+1] = sc1; scores[s+2] = sc2; scores[s+3] = sc3;
                    if (sc0 > mx) mx = sc0; if (sc1 > mx) mx = sc1;
                    if (sc2 > mx) mx = sc2; if (sc3 > mx) mx = sc3;
                }
                for (; s <= t; s++) {
                    const float * ks = Kh + s * 128;
                    __m512 acc0 = _mm512_mul_ps(q0, _mm512_load_ps(ks + 0));
                    __m512 acc1 = _mm512_mul_ps(q1, _mm512_load_ps(ks + 16));
                    acc0 = _mm512_fmadd_ps(q2, _mm512_load_ps(ks + 32), acc0);
                    acc1 = _mm512_fmadd_ps(q3, _mm512_load_ps(ks + 48), acc1);
                    acc0 = _mm512_fmadd_ps(q4, _mm512_load_ps(ks + 64), acc0);
                    acc1 = _mm512_fmadd_ps(q5, _mm512_load_ps(ks + 80), acc1);
                    acc0 = _mm512_fmadd_ps(q6, _mm512_load_ps(ks + 96), acc0);
                    acc1 = _mm512_fmadd_ps(q7, _mm512_load_ps(ks + 112), acc1);
                    float sc = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) * scale;
                    scores[s] = sc;
                    if (sc > mx) mx = sc;
                }

                // Softmax over 0..t
                float sum_p = 0.0f;
                s = 0;
                const __m512 vmx = _mm512_set1_ps(mx);
                for (; s + 16 <= t + 1; s += 16) {
                    __m512 p = fast_exp_ps_avx512(_mm512_sub_ps(_mm512_load_ps(scores + s), vmx));
                    _mm512_store_ps(scores + s, p);
                    sum_p += _mm512_reduce_add_ps(p);
                }
                for (; s <= t; s++) {
                    float p = expf(scores[s] - mx);
                    scores[s] = p;
                    sum_p += p;
                }
                const float inv_sum = 1.0f / sum_p;

                // Weighted sum of Vh[0..t] into 8 ZMM registers
                __m512 o0=_mm512_setzero_ps(), o1=o0, o2=o0, o3=o0, o4=o0, o5=o0, o6=o0, o7=o0;
                for (int j = 0; j <= t; j++) {
                    const __m512 vp = _mm512_set1_ps(scores[j] * inv_sum);
                    const float * vs = Vh + j * 128;
                    o0 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 0),   o0);
                    o1 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 16),  o1);
                    o2 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 32),  o2);
                    o3 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 48),  o3);
                    o4 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 64),  o4);
                    o5 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 80),  o5);
                    o6 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 96),  o6);
                    o7 = _mm512_fmadd_ps(vp, _mm512_load_ps(vs + 112), o7);
                }
                float * ot = O_base + (size_t)t * q_stride;
                _mm512_storeu_ps(ot + 0,   o0); _mm512_storeu_ps(ot + 16,  o1);
                _mm512_storeu_ps(ot + 32,  o2); _mm512_storeu_ps(ot + 48,  o3);
                _mm512_storeu_ps(ot + 64,  o4); _mm512_storeu_ps(ot + 80,  o5);
                    _mm512_storeu_ps(ot + 96,  o6); _mm512_storeu_ps(ot + 112, o7);
                }
            }
        }
    }
}

static inline void add_inplace_f32(float * __restrict__ dst, const float * __restrict__ src, size_t n, int n_threads) {
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (size_t i = 0; i < n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
}

static inline void finalize_hessian_sym(float * __restrict__ H, int K, float inv_n_tok, int n_threads) {
    const int TB = 32;
    #pragma omp parallel for num_threads(n_threads) schedule(dynamic, 4)
    for (int bi = 0; bi < K; bi += TB) {
        for (int i = bi; i < bi + TB && i < K; i++) {
            H[(size_t)i * K + i] *= inv_n_tok;
            for (int j = i + 1; j < bi + TB && j < K; j++) {
                float v = H[(size_t)i * K + j] * inv_n_tok;
                H[(size_t)i * K + j] = v;
                H[(size_t)j * K + i] = v;
            }
        }
        for (int bj = bi + TB; bj < K; bj += TB) {
            for (int i = bi; i < bi + TB && i < K; i++) {
                for (int j = bj; j < bj + TB && j < K; j++) {
                    float v = H[(size_t)i * K + j] * inv_n_tok;
                    H[(size_t)i * K + j] = v;
                    H[(size_t)j * K + i] = v;
                }
            }
        }
    }
}

struct LayerHessians {
    float * H_attn_in = nullptr;
    float * H_o_in    = nullptr;
    float * H_mlp_in  = nullptr;
    float * H_down_in = nullptr;

    void alloc(int hidden, int inter) {
        H_attn_in = (float *)alloc64((size_t)hidden * hidden * sizeof(float));
        H_o_in    = (float *)alloc64((size_t)hidden * hidden * sizeof(float));
        H_mlp_in  = (float *)alloc64((size_t)hidden * hidden * sizeof(float));
        H_down_in = (float *)alloc64((size_t)inter  * inter  * sizeof(float));
    }
    void release() {
        free(H_attn_in); free(H_o_in); free(H_mlp_in); free(H_down_in);
        H_attn_in = H_o_in = H_mlp_in = H_down_in = nullptr;
    }
};

struct FwdWorkspace {
    int max_m = 4096, hidden = 1536, inter = 8960, kv_dim = 256;
    float * x_norm = nullptr, * q_buf = nullptr, * k_buf = nullptr, * v_buf = nullptr;
    float * attn_out = nullptr, * gate_buf = nullptr;
    _Float16 * A_pack = nullptr;
    std::vector<float> a_scale;
    // Persistent packed weight buffers (ZERO per-layer mmap/munmap!)
    _Float16 * Wq_p = nullptr, * Wk_p = nullptr, * Wv_p = nullptr, * Wo_p = nullptr;
    _Float16 * Wg_p = nullptr, * Wu_p = nullptr, * Wd_p = nullptr;

    void alloc(int max_m_, int hidden_, int inter_, int kv_dim_) {
        max_m = max_m_; hidden = hidden_; inter = inter_; kv_dim = kv_dim_;
        x_norm   = (float *)alloc64((size_t)max_m * hidden * sizeof(float));
        q_buf    = (float *)alloc64((size_t)max_m * hidden * sizeof(float));
        k_buf    = (float *)alloc64((size_t)max_m * kv_dim * sizeof(float));
        v_buf    = (float *)alloc64((size_t)max_m * kv_dim * sizeof(float));
        attn_out = (float *)alloc64((size_t)max_m * hidden * sizeof(float));
        gate_buf = (float *)alloc64((size_t)max_m * inter  * sizeof(float));
        A_pack   = (_Float16 *)alloc64((size_t)max_m * inter * sizeof(_Float16));
        a_scale.resize(max_m);
        Wq_p = (_Float16 *)alloc64((size_t)((hidden + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wk_p = (_Float16 *)alloc64((size_t)((kv_dim + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wv_p = (_Float16 *)alloc64((size_t)((kv_dim + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wo_p = (_Float16 *)alloc64((size_t)((hidden + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wg_p = (_Float16 *)alloc64((size_t)((inter  + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wu_p = (_Float16 *)alloc64((size_t)((inter  + 95) / 96) * hidden * 96 * sizeof(_Float16));
        Wd_p = (_Float16 *)alloc64((size_t)((hidden + 95) / 96) * inter  * 96 * sizeof(_Float16));
    }
    void release() {
        free(x_norm); free(q_buf); free(k_buf); free(v_buf); free(attn_out);
        free(gate_buf); free(A_pack);
        free(Wq_p); free(Wk_p); free(Wv_p); free(Wo_p); free(Wg_p); free(Wu_p); free(Wd_p);
        x_norm = q_buf = k_buf = v_buf = attn_out = gate_buf = nullptr;
        A_pack = Wq_p = Wk_p = Wv_p = Wo_p = Wg_p = Wu_p = Wd_p = nullptr;
    }
    ~FwdWorkspace() { release(); }
};

static inline void run_qwen2_layer_fwd_and_syrk(
    int li,
    const GgufReader & gguf,
    const Qwen2Config & cfg,
    const RopeTable & rope,
    float * hs,
    int n_chunks, int seq_len, int batch_chunks,
    FwdWorkspace & ws,
    BlasScratch & scr,
    LayerHessians & H,
    int n_threads,
    double & t_fwd_accum,
    double & t_syrk_accum
) {
    const std::string pfx = "blk." + std::to_string(li) + ".";
    const float * w_anorm = (const float *)gguf.tensor_data(pfx + "attn_norm.weight");
    const float * w_fnorm = (const float *)gguf.tensor_data(pfx + "ffn_norm.weight");
    const uint16_t * w_q  = (const uint16_t *)gguf.tensor_data(pfx + "attn_q.weight");
    const float * b_q     = (const float *)gguf.tensor_data(pfx + "attn_q.bias");
    const uint16_t * w_k  = (const uint16_t *)gguf.tensor_data(pfx + "attn_k.weight");
    const float * b_k     = (const float *)gguf.tensor_data(pfx + "attn_k.bias");
    const uint16_t * w_v  = (const uint16_t *)gguf.tensor_data(pfx + "attn_v.weight");
    const float * b_v     = (const float *)gguf.tensor_data(pfx + "attn_v.bias");
    const uint16_t * w_o  = (const uint16_t *)gguf.tensor_data(pfx + "attn_output.weight");
    const uint16_t * w_g  = (const uint16_t *)gguf.tensor_data(pfx + "ffn_gate.weight");
    const uint16_t * w_u  = (const uint16_t *)gguf.tensor_data(pfx + "ffn_up.weight");
    const uint16_t * w_d  = (const uint16_t *)gguf.tensor_data(pfx + "ffn_down.weight");

    const int hdim = cfg.hidden;
    const int idim = cfg.inter;
    const int kvdim = cfg.n_kv_heads * cfg.head_dim;

    double tf0 = wall_s();
    pack_w_f16_to_p96_raw(w_q, hdim,  hdim, ws.Wq_p, n_threads);
    pack_w_f16_to_p96_raw(w_k, kvdim, hdim, ws.Wk_p, n_threads);
    pack_w_f16_to_p96_raw(w_v, kvdim, hdim, ws.Wv_p, n_threads);
    pack_w_f16_to_p96_raw(w_o, hdim,  hdim, ws.Wo_p, n_threads);
    pack_w_f16_to_p96_raw(w_g, idim,  hdim, ws.Wg_p, n_threads);
    pack_w_f16_to_p96_raw(w_u, idim,  hdim, ws.Wu_p, n_threads);
    if (li + 1 < cfg.n_layers) {
        pack_w_f16_to_p96_raw(w_d, hdim, idim, ws.Wd_p, n_threads);
    }
    t_fwd_accum += wall_s() - tf0;

    for (int c0 = 0; c0 < n_chunks; c0 += batch_chunks) {
        const int bc = std::min(batch_chunks, n_chunks - c0);
        const int M = bc * seq_len;
        const int acc = (c0 > 0) ? 1 : 0;
        float * hs_b = hs + (size_t)c0 * seq_len * hdim;

        tf0 = wall_s();
        rmsnorm_f32(hs_b, w_anorm, ws.x_norm, M, hdim, cfg.rms_eps, n_threads);
        t_fwd_accum += wall_s() - tf0;

        double ts0 = wall_s();
        syrk_f16_tiled96_accum(ws.x_norm, M, hdim, H.H_attn_in, acc, scr.P_syrk, n_threads);
        t_syrk_accum += wall_s() - ts0;

        tf0 = wall_s();
        pack_a_f32_to_p8(ws.x_norm, M, hdim, ws.A_pack, ws.a_scale.data(), n_threads);
        gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wq_p, b_q, ws.q_buf, M, hdim,  hdim, n_threads);
        gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wk_p, b_k, ws.k_buf, M, kvdim, hdim, n_threads);
        gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wv_p, b_v, ws.v_buf, M, kvdim, hdim, n_threads);

        apply_rope_neox_inplace(ws.q_buf, bc, seq_len, cfg.n_heads,    cfg.head_dim, rope, n_threads);
        apply_rope_neox_inplace(ws.k_buf, bc, seq_len, cfg.n_kv_heads, cfg.head_dim, rope, n_threads);
        causal_gqa_attention_f32(ws.q_buf, ws.k_buf, ws.v_buf, ws.attn_out,
                                 bc, seq_len, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, n_threads);
        t_fwd_accum += wall_s() - tf0;

        ts0 = wall_s();
        syrk_f16_tiled96_accum(ws.attn_out, M, hdim, H.H_o_in, acc, scr.P_syrk, n_threads);
        t_syrk_accum += wall_s() - ts0;

        tf0 = wall_s();
        pack_a_f32_to_p8(ws.attn_out, M, hdim, ws.A_pack, ws.a_scale.data(), n_threads);
        gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wo_p, nullptr, ws.q_buf, M, hdim, hdim, n_threads);
        add_inplace_f32(hs_b, ws.q_buf, (size_t)M * hdim, n_threads);

        rmsnorm_f32(hs_b, w_fnorm, ws.x_norm, M, hdim, cfg.rms_eps, n_threads);
        t_fwd_accum += wall_s() - tf0;

        ts0 = wall_s();
        syrk_f16_tiled96_accum(ws.x_norm, M, hdim, H.H_mlp_in, acc, scr.P_syrk, n_threads);
        t_syrk_accum += wall_s() - ts0;

        tf0 = wall_s();
        pack_a_f32_to_p8(ws.x_norm, M, hdim, ws.A_pack, ws.a_scale.data(), n_threads);
        gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wg_p, nullptr, ws.gate_buf, M, idim, hdim, n_threads);
        gemm_packed_p8_p96_swiglu_fuse_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wu_p, ws.gate_buf, M, idim, hdim, n_threads);
        t_fwd_accum += wall_s() - tf0;

        ts0 = wall_s();
        syrk_f16_tiled96_accum(ws.gate_buf, M, idim, H.H_down_in, acc, scr.P_syrk, n_threads);
        t_syrk_accum += wall_s() - ts0;

        tf0 = wall_s();
        if (li + 1 < cfg.n_layers) {
            pack_a_f32_to_p8(ws.gate_buf, M, idim, ws.A_pack, ws.a_scale.data(), n_threads);
            gemm_packed_p8_p96_to_f32(ws.A_pack, ws.a_scale.data(), ws.Wd_p, nullptr, ws.q_buf, M, hdim, idim, n_threads);
            add_inplace_f32(hs_b, ws.q_buf, (size_t)M * hdim, n_threads);
        }
        t_fwd_accum += wall_s() - tf0;
    }

    double ts_fin = wall_s();
    const float inv_n = 1.0f / (float)(n_chunks * seq_len);
    finalize_hessian_sym(H.H_attn_in, hdim, inv_n, n_threads);
    finalize_hessian_sym(H.H_o_in,    hdim, inv_n, n_threads);
    finalize_hessian_sym(H.H_mlp_in,  hdim, inv_n, n_threads);
    finalize_hessian_sym(H.H_down_in, idim, inv_n, n_threads);
    t_syrk_accum += wall_s() - ts_fin;
}

} // namespace fq
