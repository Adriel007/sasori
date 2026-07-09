/* Standalone gate: the C TQ{K}P dequant + additive vec_dot must match the sasori Python reference
 * (fixture_k*.bin, strided g=256 layout). Build: gcc -O2 -o test_tqkp test_tqkp.c; run per fixture:
 *   for K in 1 2 3 4; do ./test_tqkp fixture_k$K.bin; done   (no llama.cpp, no GPU). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "tqkp.h"

static void *xread(FILE *f, size_t n) {
    void *p = malloc(n);
    if (!p || fread(p, 1, n, f) != n) { fprintf(stderr, "read fail\n"); exit(2); }
    return p;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "fixture_k2.bin";
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s failed\n", path); return 2; }

    int32_t hdr[4];
    if (fread(hdr, sizeof(int32_t), 4, f) != 4) { fprintf(stderr, "hdr\n"); return 2; }
    const int out = hdr[0], in = hdr[1], g = hdr[2], K = hdr[3];
    const int nb = in / g;
    const size_t packed_n = (size_t)out * nb * tqkp_bytes_per_block(g, K);
    const size_t nelem = (size_t)out * in;

    uint8_t *packed = (uint8_t *)xread(f, packed_n);
    float *ref = (float *)xread(f, nelem * sizeof(float));
    fclose(f);

    float *W = (float *)malloc(nelem * sizeof(float));
    tqkp_dequantize(packed, out, in, g, K, W);

    double maxabs = 0.0;
    long nmism = 0;
    for (size_t i = 0; i < nelem; i++) {
        double d = fabs((double)W[i] - (double)ref[i]);
        if (d > maxabs) maxabs = d;
        if (d > 0.0) nmism++;
    }
    printf("TQ%dP C-dequant vs sasori ref: %dx%d g%d | max|delta|=%.3e | mismatched=%ld/%zu\n",
           K, out, in, g, maxabs, nmism, nelem);

    /* --- vec_dot gate: the multiplication-free additive matmul must match dequant-then-dot --- */
    const size_t bpb = tqkp_bytes_per_block(g, K);
    float *x = (float *)malloc((size_t)in * sizeof(float));
    for (int j = 0; j < in; j++) x[j] = (float)((j * 2654435761u) % 1000) / 500.0f - 1.0f;  /* det. */

    double vmax_rel = 0.0;
    for (int r = 0; r < out; r++) {
        double yref = 0.0;
        for (int j = 0; j < in; j++) yref += (double)W[(size_t)r * in + j] * (double)x[j];
        float yvec = tqkp_vec_dot_row(packed + (size_t)r * nb * bpb, in, g, K, x);
        double denom = fabs(yref) > 1e-6 ? fabs(yref) : 1e-6;
        double rel = fabs((double)yvec - yref) / denom;
        if (rel > vmax_rel) vmax_rel = rel;
    }
    printf("TQ%dP additive vec_dot vs dequant-then-dot: max rel err = %.3e\n", K, vmax_rel);

    free(packed); free(ref); free(W); free(x);
    int ok_dequant = (maxabs == 0.0);
    int ok_vecdot = (vmax_rel < 1e-4);            /* same value, different summation order -> float tol */
    if (ok_dequant && ok_vecdot) { printf("GATE: PASS (dequant bit-exact + vec_dot within tol)\n"); return 0; }
    printf("GATE: FAIL (dequant_exact=%d vecdot_ok=%d)\n", ok_dequant, ok_vecdot);
    return 1;
}
