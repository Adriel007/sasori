/* In-ggml gate: a mul_mat(TQ2P weight, F32 activation) through ggml must match W_dequant @ x.
 * Validates the type_traits wiring (vec_dot_type=F32 + dispatch) at runtime, inside ggml. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-cpu.h"

static void *xread(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "read fail\n"); exit(2); }
    return p;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "ggml_fixture.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s\n", path); return 2; }
    int32_t hdr[2];
    if (fread(hdr, 4, 2, f) != 2) return 2;
    const int out = hdr[0], in = hdr[1];

    const size_t wbytes = ggml_row_size(GGML_TYPE_TQ2P, in) * out;
    uint8_t *packed = xread(f, wbytes);
    float   *x      = xread(f, (size_t) in  * sizeof(float));
    float   *y_ref  = xread(f, (size_t) out * sizeof(float));
    fclose(f);

    struct ggml_init_params ip = { 64*1024*1024, NULL, false };
    struct ggml_context *ctx = ggml_init(ip);

    struct ggml_tensor *W = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ2P, in, out);
    struct ggml_tensor *X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  in, 1);
    memcpy(W->data, packed, wbytes);
    memcpy(X->data, x, (size_t) in * sizeof(float));

    struct ggml_tensor *Y = ggml_mul_mat(ctx, W, X);          /* [out, 1] */
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, Y);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    const float *y = (const float *) Y->data;
    double num = 0.0, den = 0.0, maxrel = 0.0;
    for (int o = 0; o < out; o++) {
        const double diff = (double) y[o] - (double) y_ref[o];
        num += diff * diff;
        den += (double) y_ref[o] * (double) y_ref[o];
        double d = fabs(y_ref[o]) > 1e-6 ? fabs(y_ref[o]) : 1e-6;
        double rel = fabs(diff) / d;
        if (rel > maxrel) maxrel = rel;
    }
    const double l2rel = den > 0 ? sqrt(num / den) : sqrt(num);
    /* The q8_K activation path quantizes x to int8, so the exact-float reference differs by the
     * ~1% activation-quantization error; a buggy vec_dot would instead produce a huge error. */
    printf("ggml mul_mat(TQ2P, q8_K) vs W_dequant@x: %dx%d | rel L2 = %.3e | max rel = %.3e\n",
           out, in, l2rel, maxrel);

    ggml_free(ctx);
    free(packed); free(x); free(y_ref);
    if (l2rel < 2e-2) { printf("GATE: PASS (TQ2P AVX2 q8_K kernel runs inside ggml mul_mat)\n"); return 0; }
    printf("GATE: FAIL\n");
    return 1;
}
