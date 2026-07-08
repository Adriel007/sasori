/* Real-SIMD microbench: FUSED TQ2P (1 mul_mat, activation quantized to q8_K once, K maddubs) vs
 * the split route (K stock TQ2_0 mul_mats summed -> activation re-quantized q8_K K times + K
 * kernel launches). Measures the cost of NOT sharing the activation across planes, at real AVX2,
 * for a decode-shaped mul_mat (M=1).
 *
 * Values are random: these AVX2 dot kernels are data-independent (no data-dependent branches), so
 * random packed bytes give the correct throughput; this isolates the per-plane activation-quant +
 * launch overhead.
 *
 *   ./microbench94 <in> <out> <K> <iters> <nth>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "ggml.h"
#include "ggml-cpu.h"

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static void fill_rand(void *p, size_t n) {
    uint8_t *b = (uint8_t *)p;
    for (size_t i = 0; i < n; i++) b[i] = (uint8_t)(rand() & 0xff);
}

int main(int argc, char **argv) {
    const int in    = argc > 1 ? atoi(argv[1]) : 2048;
    const int out   = argc > 2 ? atoi(argv[2]) : 6144;
    const int K     = argc > 3 ? atoi(argv[3]) : 2;
    const int iters = argc > 4 ? atoi(argv[4]) : 2000;
    const int nth   = argc > 5 ? atoi(argv[5]) : 1;
    srand(1234);

    struct ggml_init_params ip = { (size_t)512 * 1024 * 1024, NULL, false };
    struct ggml_context *ctx = ggml_init(ip);

    /* activation X [in, 1] (decode M=1) */
    struct ggml_tensor *X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, in, 1);
    for (int i = 0; i < in; i++) ((float *)X->data)[i] = (float)(rand() % 1000 - 500) / 500.0f;

    /* FUSED: one K-plane weight [in,out] (TQ2P for K=2, TQ3P for K=3) */
    const enum ggml_type FT = (K >= 3) ? GGML_TYPE_TQ3P : GGML_TYPE_TQ2P;
    struct ggml_tensor *Wf = ggml_new_tensor_2d(ctx, FT, in, out);
    fill_rand(Wf->data, ggml_nbytes(Wf));
    struct ggml_tensor *Yf = ggml_mul_mat(ctx, Wf, X);
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Yf);

    /* split route: K stock TQ2_0 weights, summed */
    struct ggml_tensor *Y94 = NULL;
    for (int k = 0; k < K; k++) {
        struct ggml_tensor *Wk = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ2_0, in, out);
        fill_rand(Wk->data, ggml_nbytes(Wk));
        struct ggml_tensor *yk = ggml_mul_mat(ctx, Wk, X);
        Y94 = Y94 ? ggml_add(ctx, Y94, yk) : yk;
    }
    struct ggml_cgraph *g94 = ggml_new_graph(ctx);
    ggml_build_forward_expand(g94, Y94);

    /* warmup */
    for (int w = 0; w < 20; w++) {
        ggml_graph_compute_with_ctx(ctx, gf,  nth);
        ggml_graph_compute_with_ctx(ctx, g94, nth);
    }
    double t0 = now_s();
    for (int it = 0; it < iters; it++) ggml_graph_compute_with_ctx(ctx, gf, nth);
    double tf = now_s() - t0;
    t0 = now_s();
    for (int it = 0; it < iters; it++) ggml_graph_compute_with_ctx(ctx, g94, nth);
    double t94 = now_s() - t0;

    double us_f  = tf  / iters * 1e6;
    double us_94 = t94 / iters * 1e6;
    printf("shape in=%d out=%d K=%d iters=%d nth=%d\n", in, out, K, iters, nth);
    printf("  FUSED  %s (1 mul_mat, q8_K once)   : %.2f us/iter\n",
           FT == GGML_TYPE_TQ3P ? "TQ3P" : "TQ2P", us_f);
    printf("  #94    %dxTQ2_0 summed (q8_K x%d)     : %.2f us/iter\n", K, K, us_94);
    printf("  PENALTY #94/fused                    : %.3fx\n", us_94 / us_f);
    printf("TQ2P_row_bytes=%zu  TQ2_0_row_bytes=%zu (x%d=%zu)\n",
           ggml_row_size(GGML_TYPE_TQ2P, in), ggml_row_size(GGML_TYPE_TQ2_0, in), K,
           (size_t)K * ggml_row_size(GGML_TYPE_TQ2_0, in));
    ggml_free(ctx);
    return 0;
}
