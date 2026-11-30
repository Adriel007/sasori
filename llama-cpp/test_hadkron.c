// test_hadkron.c -- bit-exact C<->python validation of GGML_OP_HADAMARD_KRON (FASE1 §3.2).
//
// Feeds the fixed vectors from hadkron_oracle.h into ggml_hadamard_kron (op GGML_OP_HADAMARD_KRON,
// added by add_hadamard_kron.py) and compares the result to apply_hadamard_kron(x, inn, seed,
// transpose=True) == R^T x, computed by sasori.rotate. PASS iff max|Δ| <= 1e-4 (fp32) for every case
// (inn in {2048 r=1, 768 r=3, 14336 r=7}). This closes "the R^T x of the kernel == the R^T x of the
// writer" before spending any e2e compute.
//
// BUILD (on a pod, against the ggml already built from the patched b9509 fork):
//   1. cd <llamacpp-b9509>                          # the tree add_hadamard_kron.py patched
//   2. cmake -B build -DGGML_NATIVE=ON && cmake --build build -j --target ggml ggml-base ggml-cpu
//   3. python3 <sasori>/llama-cpp/gen_hadkron_oracle.py hadkron_oracle.h   # needs sasori on PYTHONPATH
//   4. cc -O2 -std=c11 -I ggml/include \
//        test_hadkron.c -o /tmp/test_hadkron \
//        -L build/bin -lggml -lggml-base -lggml-cpu -lm && /tmp/test_hadkron
//   (exact lib names/dir depend on the build; ggml is split base/cpu. If linking the shared libs is
//    awkward, add this .c as an executable target next to tests/test-backend-ops in the CMake tree.)
//
// The kernel is CPU-only by design; this test uses ggml_graph_compute_with_ctx (ggml-cpu.h).

#include "ggml.h"
#include "ggml-cpu.h"
#include "hadkron_oracle.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int run_case(const hk_case_t * c) {
    const int inn = c->inn;

    struct ggml_init_params ip = {
        /*.mem_size   =*/ (size_t) 64 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ false,
    };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return 1; }

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inn, 1); // one token column
    struct ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inn);    // signs +-1
    memcpy(a->data, c->x,     (size_t) inn * sizeof(float));
    memcpy(s->data, c->signs, (size_t) inn * sizeof(float));

    struct ggml_tensor * b = ggml_hadamard_kron(ctx, a, s);                  // R^T x (online direction)

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, b);
    ggml_graph_compute_with_ctx(ctx, gf, 4);

    const float * out = (const float *) b->data;
    double maxd = 0.0;
    for (int i = 0; i < inn; ++i) {
        const double d = fabs((double) out[i] - (double) c->expect[i]);
        if (d > maxd) maxd = d;
    }
    const int ok = maxd <= 1e-4;
    printf("  %-3s inn=%5d  max|Δ|=%.3e  %s\n", c->name, inn, maxd, ok ? "PASS" : "FAIL");

    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main(void) {
    printf("test_hadkron: GGML_OP_HADAMARD_KRON vs sasori.rotate.apply_hadamard_kron (R^T x, tol 1e-4)\n");
    int rc = 0;
    for (int i = 0; i < HK_NCASES; ++i) {
        rc |= run_case(&HK_CASES[i]);
    }
    printf(rc == 0 ? "ALL PASS\n" : "FAILED\n");
    return rc;
}
