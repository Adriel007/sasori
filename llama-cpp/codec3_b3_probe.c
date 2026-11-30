// Minimal exactness probe for the codec3 CPU type.
// Build inside the patched llama.cpp tree; argv[1]/argv[2] are matching
// sequences of 148-byte TQ2P-q4k6 and 124-byte base-3 blocks, respectively.

#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"
#include "ggml-quants.h"

#include <math.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int read_blocks(const char * path, void * dst, size_t block_bytes, int blocks) {
    FILE * f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    const size_t bytes = block_bytes * (size_t) blocks;
    const size_t got = fread(dst, 1, bytes, f);
    const int extra = fgetc(f) != EOF;
    fclose(f);
    if (got != bytes || extra) {
        fprintf(stderr, "%s: expected exactly %zu bytes, got %zu%s\n", path, bytes, got, extra ? "+" : "");
        return 0;
    }
    return 1;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s tq2p-blocks.bin b3-blocks.bin count\n", argv[0]);
        return 2;
    }
    const int blocks = atoi(argv[3]);
    if (blocks <= 0 || blocks > INT_MAX/256) return 2;
    const int n = blocks * 256;
    unsigned char * source = malloc((size_t) blocks * 148);
    unsigned char * base3 = malloc((size_t) blocks * 124);
    float * reference = malloc((size_t) n * sizeof(float));
    float * decoded = malloc((size_t) n * sizeof(float));
    float * activation = malloc((size_t) n * sizeof(float));
    block_q8_K * q8 = malloc((size_t) blocks * sizeof(*q8));
    if (!source || !base3 || !reference || !decoded || !activation || !q8) return 2;
    if (!read_blocks(argv[1], source, 148, blocks) || !read_blocks(argv[2], base3, 124, blocks)) return 2;

    ggml_cpu_init();
    dequantize_row_tq2p_q4k6(source, reference, n);
    dequantize_row_tq2p_q4k6_b3(base3, decoded, n);
    float max_abs = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float delta = fabsf(reference[i] - decoded[i]);
        if (delta > max_abs) max_abs = delta;
    }

    for (int i = 0; i < n; ++i) activation[i] = ((float) ((i * 37) % 29) - 14.0f) / 7.0f;
    quantize_row_q8_K(activation, q8, n);
    float dot_generic = 0.0f, dot_avx2 = 0.0f, dot_base3 = 0.0f;
    ggml_vec_dot_tq2p_q4k6_q8_K_generic(n, &dot_generic, 0, source, 0, q8, 0, 1);
    ggml_vec_dot_tq2p_q4k6_q8_K(n, &dot_avx2, 0, source, 0, q8, 0, 1);
    ggml_vec_dot_tq2p_q4k6_b3_q8_K(n, &dot_base3, 0, base3, 0, q8, 0, 1);
    const float generic_abs = fabsf(dot_generic - dot_base3);
    const float avx2_abs = fabsf(dot_avx2 - dot_base3);
    const float avx2_tolerance = 1e-6f * fmaxf(1.0f, fabsf(dot_avx2));
    printf("blocks=%d dequant_max_abs=%.9g dot_generic=%.9g dot_avx2=%.9g dot_base3=%.9g generic_abs=%.9g avx2_abs=%.9g avx2_tolerance=%.9g\n",
           blocks, max_abs, dot_generic, dot_avx2, dot_base3, generic_abs, avx2_abs, avx2_tolerance);
    free(source); free(base3); free(reference); free(decoded); free(activation); free(q8);
    return max_abs == 0.0f && generic_abs == 0.0f && avx2_abs <= avx2_tolerance ? 0 : 1;
}
