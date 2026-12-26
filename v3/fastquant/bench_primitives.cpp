#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include <cmath>
#include <immintrin.h>
#include <omp.h>

#include "llama.h"

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int main() { setbuf(stdout, NULL);
    const char * gguf_path = "/home/antigravity/sasori_research/sasori_v2_1_15b/qwen2.5-1.5b-f16.gguf";
    const char * train_path = "/home/antigravity/sasori_research/data/wiki.train.raw";

    // 1. Test llama vocab_only load + tokenize
    double t0 = now_s();
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(gguf_path, mparams);
    double t1 = now_s();
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::ifstream ifs(train_path, std::ios::binary | std::ios::ate);
    size_t fsize = ifs.tellg();
    ifs.seekg(0);
    std::string text(fsize, '\0');
    ifs.read(text.data(), fsize);

    std::vector<llama_token> tokens(fsize + 16);
    int32_t n_tok = llama_tokenize(vocab, text.data(), (int32_t)text.size(),
                                   tokens.data(), (int32_t)tokens.size(),
                                   /*add_special=*/false, /*parse_special=*/false);
    double t2 = now_s();
    tokens.resize(n_tok);
    int total_chunks = n_tok / 512;
    int step = total_chunks / 32;
    printf("[TOK] vocab_load=%.3fs tokenize=%.3fs n_tok=%d total_chunks=%d step=%d\n",
           t1 - t0, t2 - t1, n_tok, total_chunks, step);
    printf("  chunk0[:12]:");
    for (int i = 0; i < 12; i++) printf(" %d", tokens[i]);
    printf("\n  chunk31[-8:]:");
    int off31 = 31 * step * 512;
    for (int i = 504; i < 512; i++) printf(" %d", tokens[off31 + i]);
    printf("\n");

    // Save tokens to /tmp/llama_tok_check.bin for exact comparison with calib_tokens_32x512.pt
    {
        FILE * fp = fopen("/home/antigravity/sasori_research/sasori_v2_4_15b/fastquant_c/llama_tok_32x512.bin", "wb");
        for (int c = 0; c < 32; c++) {
            fwrite(tokens.data() + (size_t)c * step * 512, sizeof(int32_t), 512, fp);
        }
        fclose(fp);
    }

    llama_model_free(model);
    llama_backend_free();

    // 2. Benchmark OpenBLAS vs MKL on 8960x8960 spotrf+strtri and BF16/FP32 GEMM
    const int N = 8960;
    std::vector<float> H_base((size_t)N * N, 0.0f);
    // Make well-conditioned SPD matrix
    #pragma omp parallel for num_threads(4) schedule(static)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            H_base[(size_t)i * N + j] = (i == j) ? 10.0f : (0.0001f * ((i + j) % 7 - 3));
        }
    }

    // 2a. OpenBLAS (scipy)
    {
        double td0 = now_s();
        void * h_ob = dlopen("/home/antigravity/sasori_research/.venv/lib/python3.12/site-packages/scipy.libs/libscipy_openblas-5f890258.so", RTLD_NOW);
        double td1 = now_s();
        if (!h_ob) { printf("dlopen openblas failed: %s\n", dlerror()); }
        else {
            using set_thr_fn = void (*)(int);
            using spotrf_fn = void (*)(const char*, const int*, float*, const int*, int*);
            using strtri_fn = void (*)(const char*, const char*, const int*, float*, const int*, int*);
            using sgemm_fn = void (*)(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*, const float*, const int*, const float*, float*, const int*);
            auto set_thr = (set_thr_fn)dlsym(h_ob, "scipy_openblas_set_num_threads");
            auto spotrf = (spotrf_fn)dlsym(h_ob, "scipy_spotrf_");
            auto strtri = (strtri_fn)dlsym(h_ob, "scipy_strtri_");
            auto sgemm = (sgemm_fn)dlsym(h_ob, "scipy_sgemm_");
            if (set_thr) set_thr(4);
            std::vector<float> A = H_base;
            int n = N, info = 0;
            double ts0 = now_s();
            spotrf("U", &n, A.data(), &n, &info);
            double ts1 = now_s();
            strtri("U", "N", &n, A.data(), &n, &info);
            double ts2 = now_s();
            printf("[OpenBLAS] dlopen=%.3fs | 8960 spotrf=%.3fs strtri=%.3fs total=%.3fs (28L=%.1fs) info=%d\n",
                   td1 - td0, ts1 - ts0, ts2 - ts1, ts2 - ts0, 28.0 * (ts2 - ts0), info);

            // SGEMM benchmark M=4096, N=8960, K=1536
            int bm = 8960, bn = 4096, bk = 1536;
            std::vector<float> X((size_t)bn * bk, 0.1f), W((size_t)bm * bk, 0.1f), Y((size_t)bn * bm, 0.0f);
            float alpha = 1.0f, beta = 0.0f;
            double tg0 = now_s();
            sgemm("T", "N", &bm, &bn, &bk, &alpha, W.data(), &bk, X.data(), &bk, &beta, Y.data(), &bm);
            double tg1 = now_s();
            double gflops = 2.0 * bm * bn * bk / 1e9;
            printf("[OpenBLAS] SGEMM 4096x8960x1536: %.3fs (%.1f GFLOP/s)\n", tg1 - tg0, gflops / (tg1 - tg0));
            dlclose(h_ob);
        }
    }

    // 2b. MKL (from libtorch_cpu.so)
    {
        double td0 = now_s();
        void * h_mkl = dlopen("/home/antigravity/sasori_research/.venv/lib/python3.12/site-packages/torch/lib/libtorch_cpu.so", RTLD_LAZY);
        double td1 = now_s();
        if (!h_mkl) { printf("dlopen libtorch_cpu failed: %s\n", dlerror()); }
        else {
            using set_thr_fn = void (*)(int);
            using spotrf_fn = void (*)(const char*, const int*, float*, const int*, int*);
            using strtri_fn = void (*)(const char*, const char*, const int*, float*, const int*, int*);
            using sgemm_fn = void (*)(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*, const float*, const int*, const float*, float*, const int*);
            using bf16_gemm_fn = void (*)(int, int, int, int, int, int, float, const uint16_t*, int, const uint16_t*, int, float, float*, int);
            auto set_thr = (set_thr_fn)dlsym(h_mkl, "mkl_set_num_threads_local");
            auto spotrf = (spotrf_fn)dlsym(h_mkl, "mkl_lapack_spotrf");
            auto strtri = (strtri_fn)dlsym(h_mkl, "mkl_lapack_strtri");
            auto sgemm = (sgemm_fn)dlsym(h_mkl, "sgemm_");
            auto bf16_gemm = (bf16_gemm_fn)dlsym(h_mkl, "cblas_gemm_bf16bf16f32");
            if (set_thr) set_thr(4);
            std::vector<float> A = H_base;
            int n = N, info = 0;
            double ts0 = now_s();
            spotrf("U", &n, A.data(), &n, &info);
            double ts1 = now_s();
            strtri("U", "N", &n, A.data(), &n, &info);
            double ts2 = now_s();
            printf("[MKL] dlopen=%.3fs | 8960 spotrf=%.3fs strtri=%.3fs total=%.3fs (28L=%.1fs) info=%d\n",
                   td1 - td0, ts1 - ts0, ts2 - ts1, ts2 - ts0, 28.0 * (ts2 - ts0), info);

            int bm = 8960, bn = 4096, bk = 1536;
            std::vector<float> X((size_t)bn * bk, 0.1f), W((size_t)bm * bk, 0.1f), Y((size_t)bn * bm, 0.0f);
            float alpha = 1.0f, beta = 0.0f;
            double tg0 = now_s();
            sgemm("T", "N", &bm, &bn, &bk, &alpha, W.data(), &bk, X.data(), &bk, &beta, Y.data(), &bm);
            double tg1 = now_s();
            double gflops = 2.0 * bm * bn * bk / 1e9;
            printf("[MKL] SGEMM 4096x8960x1536: %.3fs (%.1f GFLOP/s)\n", tg1 - tg0, gflops / (tg1 - tg0));

            if (bf16_gemm) {
                // CblasRowMajor=101, CblasNoTrans=111, CblasTrans=112
                std::vector<uint16_t> Xb((size_t)bn * bk, 0x3dcc), Wb((size_t)bm * bk, 0x3dcc);
                // warmup
                bf16_gemm(101, 111, 112, bn, bm, bk, 1.0f, Xb.data(), bk, Wb.data(), bk, 0.0f, Y.data(), bm);
                double tb0 = now_s();
                bf16_gemm(101, 111, 112, bn, bm, bk, 1.0f, Xb.data(), bk, Wb.data(), bk, 0.0f, Y.data(), bm);
                double tb1 = now_s();
                printf("[MKL] BF16 GEMM 4096x8960x1536: %.3fs (%.1f GFLOP/s) Y[0]=%.4f\n",
                       tb1 - tb0, gflops / (tb1 - tb0), Y[0]);

                // Also test SYRK-like BF16 GEMM (full 8960x8960 from 4096x8960 x4)
                std::vector<uint16_t> Xd((size_t)4096 * 8960, 0x3dcc);
                double th0 = now_s();
                bf16_gemm(101, 112, 111, 8960, 8960, 4096, 1.0f, Xd.data(), 8960, Xd.data(), 8960, 0.0f, A.data(), 8960);
                double th1 = now_s();
                double hflops = 2.0 * 8960.0 * 8960.0 * 4096.0 / 1e9;
                printf("[MKL] BF16 full XtX (4096x8960): %.3fs (%.1f GFLOP/s, x4=%.2fs)\n",
                       th1 - th0, hflops / (th1 - th0), 4.0 * (th1 - th0));
            }
        }
    }
    return 0;
}
