/* test_tq3p_lut.c — validate the LUT kernel against an exact maddubs-equivalent reference.
 * Gate: the LUT must match the exact A8 dot up to the documented ~1% table-quant error (NOT more).
 * Build: gcc -O3 -march=native -mavx2 -mfma -mbmi2 -o test_tq3p_lut test_tq3p_lut.c -lm && ./test_tq3p_lut */
#include "tq3p_lut.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define K 3
static double now_s(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

int main(void) {
    int OUT = 2048, IN = 2048, NB = IN / TQ3P_LUT_G;
    srand(5);
    int8_t *trit[K]; const int8_t *ctrit[K];
    for (int k = 0; k < K; k++) {
        trit[k] = malloc((size_t)OUT * IN);
        for (size_t i = 0; i < (size_t)OUT * IN; i++) trit[k][i] = (rand() % 3) - 1;
        ctrit[k] = trit[k];
    }
    float *alpha = malloc((size_t)K * OUT * NB * sizeof(float));
    for (size_t i = 0; i < (size_t)K * OUT * NB; i++) alpha[i] = 0.02f + 0.2f * ((float)rand() / RAND_MAX);
    float *x = malloc(IN * sizeof(float));
    for (int j = 0; j < IN; j++) x[j] = (float)rand() / RAND_MAX * 2 - 1;
    float amax = 0; for (int j = 0; j < IN; j++) { float a = x[j] < 0 ? -x[j] : x[j]; if (a > amax) amax = a; }
    float xs = amax / 127.0f;
    int8_t *xq = malloc(IN);
    for (int j = 0; j < IN; j++) { int q = (int)lrintf(x[j] / xs); xq[j] = q > 127 ? 127 : q < -128 ? -128 : q; }
    #define AL(k,r,b) alpha[((size_t)(k)*OUT+(r))*NB+(b)]

    /* exact reference: y[r] = sum_k sum_b alpha * xs * sum_t trit*xq  (== what maddubs computes) */
    float *ref = malloc(OUT * sizeof(float));
    for (int r = 0; r < OUT; r++) {
        double acc = 0;
        for (int k = 0; k < K; k++) for (int b = 0; b < NB; b++) {
            long s = 0;
            for (int t = 0; t < TQ3P_LUT_G; t++) s += (long)trit[k][(size_t)r*IN + b*TQ3P_LUT_G + t] * xq[b*TQ3P_LUT_G + t];
            acc += (double)AL(k,r,b) * xs * s;
        }
        ref[r] = acc;
    }

    /* LUT path */
    tq3p_lut_weight w; w.idx = malloc(tq3p_lut_idx_size(K, OUT, IN));
    tq3p_lut_pack(ctrit, K, OUT, IN, &w);
    int8_t *lut = malloc((size_t)(IN / TQ3P_LUT_GL) * 16);
    float lscale = tq3p_lut_build_table(xq, IN, lut);
    float *y = malloc(OUT * sizeof(float));
    double t0 = now_s(); tq3p_lut_matvec(&w, lut, lscale, xs, alpha, y); double dt = now_s() - t0;

    double num = 0, den = 0;
    for (int r = 0; r < OUT; r++) { double d = y[r] - ref[r]; num += d*d; den += (double)ref[r]*ref[r]; }
    double rel = sqrt(num / den);
    printf("TQ3P-LUT vs exact A8: rel-L2 = %.3e   (matvec %.2f ms)\n", rel, dt*1e3);
    int pass = rel < 2e-2;   /* allow up to 2%; measured ~1% table-quant */
    printf("GATE: %s (expect ~1%% table-quant, must be < 2%%)\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
