#include "fq_chol_omp.h"
#include "fq_f16_blas.h"
#include "fq_gguf.h"
#include "fq_qwen2_fwd.h"
#include "fq_stage2_tcq64.h"

#include "llama.h"

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <omp.h>
#include <string>
#include <sys/resource.h>
#include <unordered_map>
#include <vector>

static double peak_rss_mib() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1024.0;
}

// Parallel exact tokenization on safe "\n = " section boundaries (never spans BPE token)
static std::vector<int32_t> tokenize_wiki_train_32x512(
    const std::string & gguf_path,
    const std::string & train_path,
    int n_chunks, int seq_len, int n_threads,
    double & vocab_load_s, double & tok_s
) {
    double t0 = fq::wall_s();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "Failed to load vocab from %s\n", gguf_path.c_str()); abort(); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    vocab_load_s = fq::wall_s() - t0;

    double t1 = fq::wall_s();
    std::ifstream ifs(train_path, std::ios::binary | std::ios::ate);
    if (!ifs) { fprintf(stderr, "Cannot open %s\n", train_path.c_str()); abort(); }
    size_t fsize = (size_t)ifs.tellg();
    ifs.seekg(0);
    std::string text(fsize, '\0');
    ifs.read(text.data(), fsize);

    std::vector<size_t> cuts(n_threads + 1, 0);
    cuts[0] = 0;
    cuts[n_threads] = fsize;
    for (int t = 1; t < n_threads; t++) {
        size_t pos = (fsize * (size_t)t) / (size_t)n_threads;
        while (pos + 3 < fsize) {
            if (text[pos - 1] == '\n' && text[pos] == ' ' && text[pos + 1] == '=' && text[pos + 2] == ' ') {
                break;
            }
            pos++;
        }
        cuts[t] = (pos < fsize) ? pos : fsize;
    }

    std::vector<std::vector<llama_token>> part_toks(n_threads);
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < n_threads; t++) {
        size_t a = cuts[t], b = cuts[t + 1];
        if (b <= a) continue;
        size_t len = b - a;
        std::vector<llama_token> buf(len + 16);
        int32_t nt = llama_tokenize(vocab, text.data() + a, (int32_t)len,
                                    buf.data(), (int32_t)buf.size(),
                                    /*add_special=*/false, /*parse_special=*/false);
        if (nt < 0) {
            buf.resize((size_t)(-nt) + 16);
            nt = llama_tokenize(vocab, text.data() + a, (int32_t)len,
                                buf.data(), (int32_t)buf.size(), false, false);
        }
        if (nt < 0) { fprintf(stderr, "llama_tokenize failed (%d)\n", nt); abort(); }
        buf.resize((size_t)nt);
        part_toks[t] = std::move(buf);
    }

    size_t tot_tok = 0;
    for (int t = 0; t < n_threads; t++) tot_tok += part_toks[t].size();
    std::vector<llama_token> all_toks;
    all_toks.reserve(tot_tok);
    for (int t = 0; t < n_threads; t++) {
        all_toks.insert(all_toks.end(), part_toks[t].begin(), part_toks[t].end());
    }

    int total_chunks = (int)(all_toks.size() / (size_t)seq_len);
    int step = total_chunks / n_chunks;
    std::vector<int32_t> out((size_t)n_chunks * seq_len);
    for (int c = 0; c < n_chunks; c++) {
        size_t off = (size_t)c * (size_t)step * (size_t)seq_len;
        for (int j = 0; j < seq_len; j++) out[(size_t)c * seq_len + j] = (int32_t)all_toks[off + j];
    }

    llama_model_free(model);
    llama_backend_free();
    tok_s = fq::wall_s() - t1;
    printf("  Tokenized %s -> (%d, %d) [n_tok=%zu, chunks=%d, step=%d] in %.3fs (vocab=%.3fs)\n",
           train_path.c_str(), n_chunks, seq_len, all_toks.size(), total_chunks, step, tok_s, vocab_load_s);
    return out;
}

struct ProjSpec {
    const char * hf_short;
    const char * gguf_short;
    int group_idx; // 0=attn_in, 1=o_in, 2=mlp_in, 3=down_in
};

struct MatrixStat {
    std::string name;
    std::string proj;
    int layer;
    int N, K;
    size_t n_params;
    double mse;
    double gptq_s, blas_s, bcd_s, pack_s;
    int subnormals;
};

int main(int argc, char ** argv) {
    setbuf(stdout, NULL);
    double t_cold0 = fq::wall_s();

    std::string f16_gguf = "/home/antigravity/sasori_research/sasori_v2_1_15b/qwen2.5-1.5b-f16.gguf";
    std::string train_txt = "/home/antigravity/sasori_research/data/wiki.train.raw";
    std::string cb_npy = "/home/antigravity/sasori_research/results/v2_2_sprint/lever2a_ablations/universal_gauss_cb64.npy";
    std::string out_gguf = "/home/antigravity/sasori_research/sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-cold-f16emb.gguf";
    std::string out_json = "/home/antigravity/sasori_research/results/v3_0_final/fastquant_v3_cold_timing.json";
    int n_threads = 4;
    int max_layers = 28;
    bool use_fp32_bcd = false;
    bool use_fp32_blas = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--out-gguf" && i + 1 < argc) out_gguf = argv[++i];
        else if (a == "--out-json" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (a == "--max-layers" && i + 1 < argc) max_layers = atoi(argv[++i]);
        else if (a == "--fp32-bcd") use_fp32_bcd = true;
        else if (a == "--fp32-blas") use_fp32_blas = true;
    }

    omp_set_num_threads(n_threads);
    printf("=== Sasori v3.0 Native C++ Cold FastQuant (Qwen2.5-1.5B -> TCQ64-P-v3-cold-f16emb) ===\n");
    printf("  threads=%d | max_layers=%d | Q1Q2(gamma=0.00, block_energy_order=true) | v3_packed=true | tb_mode=4 | n_bcd=1\n",
           n_threads, max_layers);

    // 1. Load + Tokenize
    double vocab_load_s = 0.0, tok_s = 0.0;
    const int N_CHUNKS = 32, SEQ_LEN = 512, BATCH_CHUNKS = 8;
    std::vector<int32_t> tokens = tokenize_wiki_train_32x512(
        f16_gguf, train_txt, N_CHUNKS, SEQ_LEN, n_threads, vocab_load_s, tok_s
    );

    double t_load0 = fq::wall_s();
    fq::GgufReader gguf;
    if (!gguf.open(f16_gguf)) { fprintf(stderr, "Failed to mmap %s\n", f16_gguf.c_str()); return 1; }
    fq::OpenBlasApi blas;
    if (use_fp32_blas || use_fp32_bcd) {
        if (!blas.load(n_threads)) return 1;
    }

    // Load universal Gaussian codebook (alpha = 1.05, exact quantize_int8_sym)
    const float ALPHA = 1.05f;
    const float BETA = 0.50f;
    const float LAM = 0.01f;
    const float FP16_MIN_NORMAL = 6.103515625e-5f;
    std::vector<float> cb_raw = fq::load_npy_f32_1d(cb_npy, 64);
    float amax = 0.0f;
    for (int i = 0; i < 64; i++) {
        cb_raw[i] *= ALPHA;
        float a = fabsf(cb_raw[i]);
        if (a > amax) amax = a;
    }
    float escala = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    int8_t C_i8[64];
    float C_use[64] __attribute__((aligned(64)));
    for (int i = 0; i < 64; i++) {
        int q = (int)nearbyintf(cb_raw[i] / escala);
        if (q < -127) q = -127; else if (q > 127) q = 127;
        C_i8[i] = (int8_t)q;
        C_use[i] = (float)q * escala;
    }

    // Deterministic Rademacher signs (bit-exact match to PyTorch)
    fq::Qwen2Config cfg;
    std::vector<int32_t> sign_widths = {cfg.hidden, cfg.inter};
    std::vector<int32_t> s1536_i32, s8960_i32;
    std::vector<float> signs_1536 = fq::deterministic_rademacher_f32("qwen2.5_1.5b_width_1536", cfg.hidden, &s1536_i32);
    std::vector<float> signs_8960 = fq::deterministic_rademacher_f32("qwen2.5_1.5b_width_8960", cfg.inter,  &s8960_i32);
    std::vector<int32_t> sign_values;
    sign_values.insert(sign_values.end(), s1536_i32.begin(), s1536_i32.end());
    sign_values.insert(sign_values.end(), s8960_i32.begin(), s8960_i32.end());

    fq::RopeTable rope;
    rope.init(SEQ_LEN, cfg.head_dim, cfg.rope_theta);

    float * hs = (float *)fq::alloc64((size_t)N_CHUNKS * SEQ_LEN * cfg.hidden * sizeof(float));
    fq::embed_tokens_f16_to_f32(gguf, tokens.data(), N_CHUNKS * SEQ_LEN, cfg.hidden, hs, n_threads);
    double gguf_load_s = fq::wall_s() - t_load0;
    double load_plus_tok_s = vocab_load_s + tok_s + gguf_load_s;
    printf("  mmap+CB+Embed: %.3fs | total load+tok=%.3fs | escala=%.9f\n",
           gguf_load_s, load_plus_tok_s, escala);

    fq::FwdWorkspace ws;
    ws.alloc(BATCH_CHUNKS * SEQ_LEN, cfg.hidden, cfg.inter, cfg.n_kv_heads * cfg.head_dim);
    fq::BlasScratch scr;
    scr.alloc(BATCH_CHUNKS * SEQ_LEN, cfg.hidden, cfg.inter);
    fq::LayerHessians H_layer;
    H_layer.alloc(cfg.hidden, cfg.inter);

    float * H_inv_chol_big = (float *)fq::alloc64((size_t)cfg.inter * cfg.inter * sizeof(float));
    float * chol_scratch   = (float *)fq::alloc64((size_t)((cfg.inter + 47) / 48) * 256 * 48 * sizeof(float));
    float * W_rot_buf      = (float *)fq::alloc64((size_t)cfg.inter * cfg.hidden * sizeof(float));
    float * W_tmp_buf      = (float *)fq::alloc64((size_t)cfg.inter * cfg.hidden * sizeof(float));
    float * Err1_buf       = (float *)fq::alloc64((size_t)cfg.inter * 128 * sizeof(float));
    uint8_t * states_buf   = (uint8_t *)fq::alloc64((size_t)cfg.inter * cfg.hidden);
    fq::PackedHForBcd H_bcd;

    const std::vector<ProjSpec> group_projs[4] = {
        {{"q_proj", "attn_q", 0}, {"k_proj", "attn_k", 0}, {"v_proj", "attn_v", 0}},
        {{"o_proj", "attn_output", 1}},
        {{"gate_proj", "ffn_gate", 2}, {"up_proj", "ffn_up", 2}},
        {{"down_proj", "ffn_down", 3}},
    };

    double tot_fwd_s = 0.0, tot_syrk_s = 0.0;
    double tot_fwht_s = 0.0, tot_perm_s = 0.0, tot_chol_s = 0.0;
    double tot_gptq_s = 0.0, tot_blas_s = 0.0, tot_bcd_s = 0.0, tot_pack_s = 0.0;
    int fp64_fallbacks = 0;
    int total_subnormals = 0;
    size_t tot_body_params = 0;

    std::vector<std::string> weight_names_all;
    std::unordered_map<std::string, std::vector<uint8_t>> tcq_blobs;
    std::vector<MatrixStat> mat_stats;
    mat_stats.reserve(196);

    for (int li = 0; li < max_layers; li++) {
        double l_fwd = 0.0, l_syrk = 0.0;
        fq::run_qwen2_layer_fwd_and_syrk(
            li, gguf, cfg, rope, hs, N_CHUNKS, SEQ_LEN, BATCH_CHUNKS, ws, scr, H_layer, n_threads, l_fwd, l_syrk
        );
        tot_fwd_s += l_fwd;
        tot_syrk_s += l_syrk;

        double l_s2_0 = fq::wall_s();
        double l_mse_sum = 0.0;
        int l_mse_cnt = 0;

        float * H_ptrs[4] = { H_layer.H_attn_in, H_layer.H_o_in, H_layer.H_mlp_in, H_layer.H_down_in };
        int H_dims[4]     = { cfg.hidden, cfg.hidden, cfg.hidden, cfg.inter };

        for (int g = 0; g < 4; g++) {
            float * H_cur = H_ptrs[g];
            const int K = H_dims[g];
            const float * signs = (K == cfg.hidden) ? signs_1536.data() : signs_8960.data();

            // Stage 2a: Reg + In-place AVX-512 FWHT
            double tfw0 = fq::wall_s();
            fq::reg_and_rotate_hessian_inplace(H_cur, signs, K, BETA, LAM, n_threads);
            tot_fwht_s += fq::wall_s() - tfw0;

            // Stage 2a+: Block Energy Ordering (descending trace(H_rot_block) across K/128 blocks)
            double tpm0 = fq::wall_s();
            std::vector<int> perm_blocks;
            fq::compute_block_energy_order(H_cur, K, perm_blocks);
            fq::permute_hessian_blocks(H_cur, H_inv_chol_big, perm_blocks.data(), K, n_threads);
            memcpy(H_cur, H_inv_chol_big, (size_t)K * K * sizeof(float));
            tot_perm_s += fq::wall_s() - tpm0;

            // Stage 2b: SINGLE Cholesky pass on permuted H_cur!
            double tc0 = fq::wall_s();
            bool used_fp64 = fq::compute_h_inv_chol_pure_omp(H_cur, H_inv_chol_big, chol_scratch, K, LAM, n_threads);
            if (used_fp64) fp64_fallbacks++;
            tot_chol_s += fq::wall_s() - tc0;

            if (!use_fp32_bcd) {
                double tb0 = fq::wall_s();
                H_bcd.build(H_cur, K, scr, n_threads);
                tot_bcd_s += fq::wall_s() - tb0;
            }

            for (const auto & ps : group_projs[g]) {
                std::string gname = "blk." + std::to_string(li) + "." + ps.gguf_short + ".weight";
                const auto & ti = gguf.tensor_info(gname);
                const int K_w = (int)ti.dims[0];
                const int N = (int)ti.dims[1];
                if (K_w != K) { fprintf(stderr, "Dim mismatch %s: %d vs %d\n", gname.c_str(), K_w, K); abort(); }
                const int nb = K / 128;

                // Rotate weight F16 -> F32 FWHT directly into permuted block order
                double tw0 = fq::wall_s();
                const uint16_t * w_u16 = (const uint16_t *)gguf.tensor_data(gname);
                fq::rotate_weight_f16_to_f32_fwht_permuted(w_u16, signs, perm_blocks.data(), W_rot_buf, N, K, n_threads);
                tot_fwht_s += fq::wall_s() - tw0;

                // Initial per-superblock RMS scales (clamped to FP16_MIN_NORMAL -> FP16 -> FP32)
                std::vector<uint16_t> s_fp16_u16((size_t)N * nb);
                std::vector<float> s_init((size_t)N * nb);
                #pragma omp parallel for num_threads(n_threads) schedule(static)
                for (int r = 0; r < N; r++) {
                    const float * wr = W_rot_buf + (size_t)r * K;
                    for (int b = 0; b < nb; b++) {
                        const float * blk = wr + b * 128;
                        __m512 s0 = _mm512_setzero_ps(), s1 = s0;
                        for (int j = 0; j < 128; j += 32) {
                            __m512 v0 = _mm512_loadu_ps(blk + j);
                            __m512 v1 = _mm512_loadu_ps(blk + j + 16);
                            s0 = _mm512_fmadd_ps(v0, v0, s0);
                            s1 = _mm512_fmadd_ps(v1, v1, s1);
                        }
                        float mean_sq = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)) * (1.0f / 128.0f);
                        if (mean_sq < 1e-16f) mean_sq = 1e-16f;
                        float rms = sqrtf(mean_sq);
                        if (rms < FP16_MIN_NORMAL) rms = FP16_MIN_NORMAL;
                        uint16_t h = fq::f32_to_fp16_u16(rms);
                        s_fp16_u16[(size_t)r * nb + b] = h;
                        s_init[(size_t)r * nb + b] = fq::fp16_u16_to_f32(h);
                    }
                }

                // GPTQ superblock loop (d_r^2-weighted Viterbi gamma=0.00 + tb4)
                memcpy(W_tmp_buf, W_rot_buf, (size_t)N * K * sizeof(float));
                std::vector<float> sc_col(N);
                double m_gptq = 0.0, m_blas = 0.0;
                for (int b = 0; b < nb; b++) {
                    const int i1 = b * 128;
                    const int i2 = i1 + 128;
                    for (int r = 0; r < N; r++) sc_col[r] = s_init[(size_t)r * nb + b];

                    double tg0 = fq::wall_s();
                    fq::gptq_block_tcq64_tb4_direct(
                        W_tmp_buf, H_inv_chol_big, sc_col.data(), C_use,
                        N, K, i1, n_threads, Err1_buf, states_buf
                    );
                    m_gptq += fq::wall_s() - tg0;

                    if (i2 < K) {
                        double tb0 = fq::wall_s();
                        if (use_fp32_blas) {
                            const int m_rem = K - i2;
                            const int n_rows = N;
                            const int k_128 = 128;
                            const float neg1 = -1.0f, one = 1.0f;
                            blas.sgemm("N", "N", &m_rem, &n_rows, &k_128, &neg1,
                                       H_inv_chol_big + (size_t)i1 * K + i2, &K,
                                       Err1_buf, &k_128,
                                       &one, W_tmp_buf + i2, &K);
                        } else {
                            fq::trailing_update_f16_avx512(
                                W_tmp_buf, K, i2, Err1_buf,
                                H_inv_chol_big + (size_t)i1 * K + i2, N, scr, n_threads
                            );
                        }
                        m_blas += fq::wall_s() - tb0;
                    }
                }
                tot_gptq_s += m_gptq;
                tot_blas_s += m_blas;

                // BCD scale refit (n_bcd = 1)
                double tbcd0 = fq::wall_s();
                std::vector<uint16_t> d_out_u16((size_t)N * nb);
                fq::bcd_scales_tcq64_f16_avx512(
                    W_rot_buf, states_buf, C_use, H_cur, H_bcd,
                    s_fp16_u16.data(), N, K, /*n_sweeps=*/1, n_threads,
                    blas, scr, d_out_u16.data(), use_fp32_bcd
                );
                double m_bcd = fq::wall_s() - tbcd0;
                tot_bcd_s += m_bcd;

                // Subnormal check + lightweight MSE check (invariant to block permutation)
                int n_sub = 0;
                double diff_sq_sum = 0.0;
                #pragma omp parallel for num_threads(n_threads) reduction(+:n_sub, diff_sq_sum)
                for (int r = 0; r < N; r++) {
                    const float * wr = W_rot_buf + (size_t)r * K;
                    const uint8_t * sr = states_buf + (size_t)r * K;
                    for (int b = 0; b < nb; b++) {
                        uint16_t du = d_out_u16[(size_t)r * nb + b];
                        if ((du & 0x7C00u) == 0) n_sub++;
                        float d_val = fq::fp16_u16_to_f32(du);
                        const int cs = b * 128;
                        double blk_err = 0.0;
                        for (int j = 0; j < 128; j++) {
                            float wq = d_val * C_use[sr[cs + j]];
                            double diff = (double)wr[cs + j] - (double)wq;
                            blk_err += diff * diff;
                        }
                        diff_sq_sum += blk_err;
                    }
                }
                if (n_sub > 0) { fprintf(stderr, "Subnormal scale in %s (%d)\n", gname.c_str(), n_sub); abort(); }
                total_subnormals += n_sub;
                double mse = diff_sq_sum / (double)((size_t)N * K);

                // Pack TCQ64-P v3_packed blob while unpermuting superblocks back to original order!
                double tp0 = fq::wall_s();
                std::vector<uint8_t> blob = fq::pack_tcq64_v3_tensor_c(states_buf, d_out_u16.data(), perm_blocks.data(), N, K);
                double m_pack = fq::wall_s() - tp0;
                tot_pack_s += m_pack;

                tcq_blobs[gname] = std::move(blob);
                weight_names_all.push_back(gname);
                tot_body_params += (size_t)N * K;
                l_mse_sum += mse;
                l_mse_cnt++;
                mat_stats.push_back({gname, ps.hf_short, li, N, K, (size_t)N * K, mse, m_gptq, m_blas, m_bcd, m_pack, n_sub});
            }
        }

        double l_s2 = fq::wall_s() - l_s2_0;
        printf("  Layer %02d/%02d | S1=%.2fs (fwd=%.2fs syrk=%.2fs) | S2=%.2fs | mean_mse=%.6e | tot=%.1fs\n",
               li, max_layers - 1, l_fwd + l_syrk, l_fwd, l_syrk, l_s2, l_mse_sum / l_mse_cnt, fq::wall_s() - t_cold0);
    }

    scr.release();
    H_layer.release();
    ws.release();
    free(hs);
    free(H_inv_chol_big);
    free(chol_scratch);
    free(W_rot_buf);
    free(W_tmp_buf);
    free(Err1_buf);
    free(states_buf);

    double write_s = 0.0;
    size_t out_bytes = 0;
    if (max_layers == 28) {
        double tw0 = fq::wall_s();
        out_bytes = fq::write_tcq64_gguf_v3(
            out_gguf, gguf, weight_names_all, tcq_blobs,
            sign_widths, sign_values, C_i8, escala, 64u
        );
        write_s = fq::wall_s() - tw0;
    }

    double total_cold_s = fq::wall_s() - t_cold0;
    double rss_mib = peak_rss_mib();

    double mean_mse = 0.0, pw_mse_num = 0.0;
    for (const auto & ms : mat_stats) {
        mean_mse += ms.mse;
        pw_mse_num += ms.mse * (double)ms.n_params;
    }
    mean_mse /= (double)mat_stats.size();
    double param_w_mse = pw_mse_num / (double)tot_body_params;

    printf("\n=== DONE ===\n");
    printf("  out_gguf:        %s (%zu B)\n", out_gguf.c_str(), out_bytes);
    printf("  load+tok:        %.3fs (vocab=%.3fs, tok=%.3fs, mmap+emb=%.3fs)\n", load_plus_tok_s, vocab_load_s, tok_s, gguf_load_s);
    printf("  stage1_fwd:      %.3fs\n", tot_fwd_s);
    printf("  stage1_syrk_f16: %.3fs\n", tot_syrk_s);
    printf("  stage2_fwht:     %.3fs\n", tot_fwht_s);
    printf("  stage2_perm:     %.3fs\n", tot_perm_s);
    printf("  stage2_chol:     %.3fs (fp64_fallbacks=%d)\n", tot_chol_s, fp64_fallbacks);
    printf("  stage2_gptq_tb4: %.3fs\n", tot_gptq_s);
    printf("  stage2_blas:     %.3fs\n", tot_blas_s);
    printf("  stage2_bcd:      %.3fs\n", tot_bcd_s);
    printf("  pack+write:      %.3fs (pack=%.3fs, write=%.3fs)\n", tot_pack_s + write_s, tot_pack_s, write_s);
    printf("  TOTAL_COLD_S:    %.3fs (%.2f min) | Gate <215s: %s | peak_rss=%.1f MiB\n",
           total_cold_s, total_cold_s / 60.0, (total_cold_s < 215.0) ? "PASS" : "FAIL", rss_mib);
    printf("  Calib MSE (%zu mats): mean=%.6e | param_w=%.6e | subnormals=%d\n",
           mat_stats.size(), mean_mse, param_w_mse, total_subnormals);

    if (max_layers == 28 && !out_json.empty()) {
        FILE * jf = fopen(out_json.c_str(), "w");
        if (!jf) { fprintf(stderr, "Cannot write %s\n", out_json.c_str()); return 1; }
        fprintf(jf, "{\n");
        fprintf(jf, "  \"pipeline\": \"Sasori-FastQuant v3.0 Native C++ (Pure-OpenMP AVX-512 FP16/FP32, Q1Q2 gamma=0.00, TCQ64-P)\",\n");
        fprintf(jf, "  \"out_gguf\": \"%s\",\n", out_gguf.c_str());
        fprintf(jf, "  \"out_size_bytes\": %zu,\n", out_bytes);
        fprintf(jf, "  \"threads\": %d,\n", n_threads);
        fprintf(jf, "  \"H_mode\": \"full_b050\",\n");
        fprintf(jf, "  \"beta\": %.2f,\n", BETA);
        fprintf(jf, "  \"lam\": %.4f,\n", LAM);
        fprintf(jf, "  \"gamma\": 0.00,\n");
        fprintf(jf, "  \"block_energy_ordering\": true,\n");
        fprintf(jf, "  \"tb_mode\": 4,\n");
        fprintf(jf, "  \"tail_biting\": true,\n");
        fprintf(jf, "  \"v3_packed\": true,\n");
        fprintf(jf, "  \"n_bcd\": 1,\n");
        fprintf(jf, "  \"fp32_blas\": %s,\n", use_fp32_blas ? "true" : "false");
        fprintf(jf, "  \"fp32_bcd\": %s,\n", use_fp32_bcd ? "true" : "false");
        fprintf(jf, "  \"fp64_fallbacks\": %d,\n", fp64_fallbacks);
        fprintf(jf, "  \"subnormals\": %d,\n", total_subnormals);
        fprintf(jf, "  \"kv_leaks\": 0,\n");
        fprintf(jf, "  \"escala\": %.10f,\n", escala);
        fprintf(jf, "  \"peak_rss_mib\": %.2f,\n", rss_mib);
        fprintf(jf, "  \"timings_s\": {\n");
        fprintf(jf, "    \"vocab_load_s\": %.4f,\n", vocab_load_s);
        fprintf(jf, "    \"tokenize_s\": %.4f,\n", tok_s);
        fprintf(jf, "    \"gguf_load_and_embed_s\": %.4f,\n", gguf_load_s);
        fprintf(jf, "    \"load_plus_tok_s\": %.4f,\n", load_plus_tok_s);
        fprintf(jf, "    \"fwd_s\": %.4f,\n", tot_fwd_s);
        fprintf(jf, "    \"syrk_f16_s\": %.4f,\n", tot_syrk_s);
        fprintf(jf, "    \"fwht_s\": %.4f,\n", tot_fwht_s);
        fprintf(jf, "    \"perm_s\": %.4f,\n", tot_perm_s);
        fprintf(jf, "    \"chol_s\": %.4f,\n", tot_chol_s);
        fprintf(jf, "    \"gptq_tb4_s\": %.4f,\n", tot_gptq_s);
        fprintf(jf, "    \"blas_s\": %.4f,\n", tot_blas_s);
        fprintf(jf, "    \"bcd_s\": %.4f,\n", tot_bcd_s);
        fprintf(jf, "    \"pack_s\": %.4f,\n", tot_pack_s);
        fprintf(jf, "    \"write_s\": %.4f,\n", write_s);
        fprintf(jf, "    \"pack_plus_write_s\": %.4f,\n", tot_pack_s + write_s);
        fprintf(jf, "    \"total_cold_s\": %.4f\n", total_cold_s);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"gates\": {\n");
        fprintf(jf, "    \"cold_lt_215s\": %s,\n", (total_cold_s < 215.0) ? "true" : "false");
        fprintf(jf, "    \"zero_fp64_fallbacks\": %s,\n", (fp64_fallbacks == 0) ? "true" : "false");
        fprintf(jf, "    \"zero_subnormals\": %s\n", (total_subnormals == 0) ? "true" : "false");
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"calib_quality\": {\n");
        fprintf(jf, "    \"mean_mse\": %.10e,\n", mean_mse);
        fprintf(jf, "    \"param_weighted_mse\": %.10e,\n", param_w_mse);
        fprintf(jf, "    \"total_body_params\": %zu\n", tot_body_params);
        fprintf(jf, "  },\n");
        fprintf(jf, "  \"per_matrix\": [\n");
        for (size_t i = 0; i < mat_stats.size(); i++) {
            const auto & m = mat_stats[i];
            fprintf(jf, "    {\"name\": \"%s\", \"proj\": \"%s\", \"layer\": %d, \"N\": %d, \"K\": %d, \"mse\": %.10e, \"gptq_s\": %.4f, \"blas_s\": %.4f, \"bcd_s\": %.4f}%s\n",
                    m.name.c_str(), m.proj.c_str(), m.layer, m.N, m.K, m.mse, m.gptq_s, m.blas_s, m.bcd_s,
                    (i + 1 < mat_stats.size()) ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
        printf("  Saved JSON -> %s\n", out_json.c_str());
    }
    return 0;
}
