// test_hadkron_cuda.c -- G2-CUDA: the CUDA backend of GGML_OP_HADAMARD_KRON must agree with the CPU
// backend AND with the python oracle, on the same fixed vectors test_hadkron.c uses.
//
// Why a second test. test_hadkron.c proves the CPU kernel == sasori.rotate.apply_hadamard_kron. The CUDA
// kernel (added by add_hadamard_kron_cuda.py) recomputes the same transform with a completely different
// parallel decomposition: the CPU walks the FWHT butterflies with nested loops, CUDA flattens them onto a
// strided thread grid. A wrong flattening yields a DIFFERENT orthogonal transform -- the model still emits
// fluent text, just wrong text, and no shape check or assert fires. sasori/tests/test_hadkron_cuda.py
// simulates that indexing off-GPU; this file is the on-hardware counterpart, and it is the one that also
// proves the .cu compiles and that the scheduler actually routes the op to CUDA.
//
// It reports THREE deltas per case:
//   CPU  vs oracle   -- regression guard on the pre-existing kernel
//   CUDA vs oracle   -- absolute correctness of the new kernel
//   CUDA vs CPU      -- the tight one: same input, same op, two backends. FMA contraction only.
// PASS iff every delta <= 1e-4 (fp32), the same tolerance test_hadkron.c uses.
//
// BUILD (on a pod, against the patched b9509 fork built WITH GGML_CUDA=ON):
//   1. python3 <sasori>/llama-cpp/gen_hadkron_oracle.py hadkron_oracle.h   # needs sasori on PYTHONPATH
//   2. cc -O2 -std=c11 -I <fork>/ggml/include -I . \
//        test_hadkron_cuda.c -o /tmp/test_hadkron_cuda \
//        -L <fork>/build/bin -lggml -lggml-base -lggml-cpu -lggml-cuda -lm
//   3. /tmp/test_hadkron_cuda
//
// A NON-ZERO exit means: do NOT run the MoE eval with -ngl 99. Fall back to -ngl 0 (the pre-existing
// path) and fix the kernel -- never ship a rotation that only ALMOST matches.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "hadkron_oracle.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HK_OK            0
#define HK_ERR           1
#define HK_UNSUPPORTED   2   // backend declined the op -> the scheduler would run it on CPU

// Run one case on `backend`, writing inn floats into `out`.
// `backend == NULL` means the plain CPU path (ggml_graph_compute_with_ctx), i.e. exactly what
// test_hadkron.c does, so the CPU column here is directly comparable to the existing gate.
//
// Returns HK_UNSUPPORTED when the backend's supports_op declines the tensor. That is NOT a failure:
// ggml_backend_graph_compute executes whatever it is handed, while it is ggml_backend_sched that
// consults supports_op and routes declined ops to CPU. Forcing the op onto CUDA without asking first
// tests a path llama.cpp never takes, and turns a by-design CPU fallback into a spurious abort.
static int run_backend(const hk_case_t * c, ggml_backend_t backend, float * out) {
    const int inn = c->inn;
    const size_t nb = (size_t) inn * sizeof(float);

    struct ggml_init_params ip = {
        /*.mem_size   =*/ (size_t) 64 * 1024 * 1024,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ backend != NULL,   // backend path allocates through the buffer
    };
    struct ggml_context * ctx = ggml_init(ip);
    if (!ctx) { fprintf(stderr, "ggml_init failed\n"); return 1; }

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, inn, 1); // one token column
    struct ggml_tensor * s = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, inn);    // signs +-1
    struct ggml_tensor * b = ggml_hadamard_kron(ctx, a, s);                  // R^T x (online direction)

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, b);

    if (backend == NULL) {
        memcpy(a->data, c->x,     nb);
        memcpy(s->data, c->signs, nb);
        ggml_graph_compute_with_ctx(ctx, gf, 4);
        memcpy(out, b->data, nb);
        ggml_free(ctx);
        return HK_OK;
    }

    if (!ggml_backend_supports_op(backend, b)) {
        ggml_free(ctx);
        return HK_UNSUPPORTED;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { fprintf(stderr, "ggml_backend_alloc_ctx_tensors failed\n"); ggml_free(ctx); return HK_ERR; }

    ggml_backend_tensor_set(a, c->x,     0, nb);
    ggml_backend_tensor_set(s, c->signs, 0, nb);

    const enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "ggml_backend_graph_compute failed (status %d)\n", (int) st);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return HK_ERR;
    }
    ggml_backend_tensor_get(b, out, 0, nb);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return HK_OK;
}

static double maxdiff(const float * u, const float * v, int n) {
    double m = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = fabs((double) u[i] - (double) v[i]);
        if (d > m) m = d;
    }
    return m;
}

int main(void) {
    printf("test_hadkron_cuda: GGML_OP_HADAMARD_KRON on the CUDA backend (tol 1e-4)\n");

    ggml_backend_t cuda = ggml_backend_cuda_init(0);
    if (!cuda) {
        // Refuse loudly: a silent skip here would let a broken/absent CUDA kernel reach the eval.
        fprintf(stderr, "FATAL: ggml_backend_cuda_init(0) returned NULL -- no CUDA device, or the fork\n"
                        "       was not built with GGML_CUDA=ON. This test cannot be skipped: run it on\n"
                        "       a GPU pod against a CUDA build, or do not use -ngl 99 for the MoE eval.\n");
        return 2;
    }

    int rc = 0;
    for (int i = 0; i < HK_NCASES; ++i) {
        const hk_case_t * c = &HK_CASES[i];
        const int inn = c->inn;

        float * out_cpu  = (float *) malloc((size_t) inn * sizeof(float));
        float * out_cuda = (float *) malloc((size_t) inn * sizeof(float));
        if (!out_cpu || !out_cuda) { fprintf(stderr, "OOM\n"); return 1; }

        if (run_backend(c, NULL, out_cpu) != HK_OK) { rc = 1; free(out_cpu); free(out_cuda); continue; }

        const int st = run_backend(c, cuda, out_cuda);
        if (st == HK_UNSUPPORTED) {
            // By design: rows above the shared-memory bound are declined so the scheduler keeps them on
            // CPU. Still verify the CPU result, and report the fallback instead of pretending it ran.
            const double d = maxdiff(out_cpu, c->expect, inn);
            const int ok = d <= 1e-4;
            rc |= !ok;
            printf("  %-3s inn=%5d  cpu-vs-oracle=%.3e  cuda=DECLINED(shared-mem bound) -> CPU fallback  %s\n",
                   c->name, inn, d, ok ? "PASS" : "FAIL");
            free(out_cpu); free(out_cuda);
            continue;
        }
        if (st != HK_OK) { rc = 1; free(out_cpu); free(out_cuda); continue; }

        const double d_cpu_or  = maxdiff(out_cpu,  c->expect, inn);
        const double d_cuda_or = maxdiff(out_cuda, c->expect, inn);
        const double d_cuda_cpu = maxdiff(out_cuda, out_cpu,  inn);

        const int ok = (d_cpu_or <= 1e-4) && (d_cuda_or <= 1e-4) && (d_cuda_cpu <= 1e-4);
        rc |= !ok;
        printf("  %-3s inn=%5d  cpu-vs-oracle=%.3e  cuda-vs-oracle=%.3e  cuda-vs-cpu=%.3e  %s\n",
               c->name, inn, d_cpu_or, d_cuda_or, d_cuda_cpu, ok ? "PASS" : "FAIL");

        free(out_cpu);
        free(out_cuda);
    }

    ggml_backend_free(cuda);
    printf(rc == 0 ? "ALL PASS\n" : "FAILED\n");
    return rc;
}
