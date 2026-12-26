#include "fq_qwen2_fwd.h"
#include <cstdio>

int main() {
    setbuf(stdout, NULL);
    fq::GgufReader gguf;
    if (!gguf.open("/home/antigravity/sasori_research/sasori_v2_1_15b/qwen2.5-1.5b-f16.gguf")) {
        fprintf(stderr, "Failed to open GGUF\n"); return 1;
    }
    // Read already-verified 32x512 llama tokens
    std::vector<int32_t> tokens(32 * 512);
    FILE * ft = fopen("/home/antigravity/sasori_research/sasori_v2_4_15b/fastquant_c/llama_tok_32x512.bin", "rb");
    if (!ft || fread(tokens.data(), sizeof(int32_t), 32 * 512, ft) != 32 * 512) return 1;
    fclose(ft);

    fq::Qwen2Config cfg;
    fq::RopeTable rope;
    rope.init(512, cfg.head_dim, cfg.rope_theta);

    float * hs = (float *)fq::alloc64((size_t)32 * 512 * cfg.hidden * sizeof(float));
    double te0 = fq::wall_s();
    fq::embed_tokens_f16_to_f32(gguf, tokens.data(), 32 * 512, cfg.hidden, hs, 4);
    printf("Embed 16384 tokens: %.3fs\n", fq::wall_s() - te0);

    fq::FwdWorkspace ws;
    ws.alloc(8 * 512, cfg.hidden, cfg.inter, cfg.n_kv_heads * cfg.head_dim);
    fq::LayerHessians H;
    H.alloc(cfg.hidden, cfg.inter);

    for (int li = 0; li < 2; li++) {
        double tf = 0.0, ts = 0.0;
        double t0 = fq::wall_s();
        fq::run_qwen2_layer_fwd_and_syrk(li, gguf, cfg, rope, hs, 32, 512, 8, ws, H, 4, tf, ts);
        double dt = fq::wall_s() - t0;
        printf("Layer %02d: total=%.3fs (fwd=%.3fs, syrk=%.3fs) | 28L proj: fwd=%.1fs syrk=%.1fs tot=%.1fs\n",
               li, dt, tf, ts, 28.0 * tf, 28.0 * ts, 28.0 * dt);
        char fname[256];
        snprintf(fname, sizeof(fname), "/home/antigravity/sasori_research/sasori_v2_4_15b/fastquant_c/H_chk_L%02d.bin", li);
        FILE * fp = fopen(fname, "wb");
        fwrite(H.H_attn_in, sizeof(float), (size_t)cfg.hidden * cfg.hidden, fp);
        fwrite(H.H_o_in,    sizeof(float), (size_t)cfg.hidden * cfg.hidden, fp);
        fwrite(H.H_mlp_in,  sizeof(float), (size_t)cfg.hidden * cfg.hidden, fp);
        fwrite(H.H_down_in, sizeof(float), (size_t)cfg.inter  * cfg.inter,  fp);
        fclose(fp);
    }
    H.release();
    free(hs);
    return 0;
}
