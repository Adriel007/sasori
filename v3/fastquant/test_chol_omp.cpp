#include "fq_chol_omp.h"
#include "fq_stage2_tcq64.h"
#include <chrono>
#include <cstdio>

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int main() {
    setbuf(stdout, NULL);
    const int K = 8960;
    float * H = (float *)fq::alloc64((size_t)K * K * sizeof(float));
    float * U_omp = (float *)fq::alloc64((size_t)K * K * sizeof(float));
    float * U_ref = (float *)fq::alloc64((size_t)K * K * sizeof(float));
    float * scr = (float *)fq::alloc64((size_t)((K + 47) / 48) * 256 * 48 * sizeof(float));

    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < K; j++) {
            float v = (i == j) ? 10.0f : (0.0005f * sinf(0.01f * (float)((i + 1) * (j + 1) % 997)));
            H[(size_t)i * K + j] = v;
        }
    }
    // Warmup on 1536
    {
        float * Hs = (float *)fq::alloc64(1536 * 1536 * sizeof(float));
        float * Us = (float *)fq::alloc64(1536 * 1536 * sizeof(float));
        for (int i = 0; i < 1536; i++) for (int j = 0; j < 1536; j++) Hs[i*1536+j] = (i==j)?5.0f:0.001f;
        fq::compute_h_inv_chol_pure_omp(Hs, Us, scr, 1536, 0.01f, 4);
        free(Hs); free(Us);
    }

    double t0 = now_s();
    bool fb = fq::compute_h_inv_chol_pure_omp(H, U_omp, scr, K, 0.01f, 4);
    double t1 = now_s();
    printf("[Pure-OMP AVX512 Cholesky+TriInv] 8960x8960: %.3fs (28L = %.1fs!) fp64_fb=%d\n",
           t1 - t0, 28.0 * (t1 - t0), (int)fb);

    // Compare against OpenBLAS reference (load AFTER timing pure-OMP!)
    fq::OpenBlasApi blas;
    blas.load(4);
    fq::compute_h_inv_chol_openblas(blas, H, U_ref, K, 0.01f, 4);
    double err_sq = 0.0, ref_sq = 0.0;
    double max_abs = 0.0;
    #pragma omp parallel for num_threads(4) reduction(+:err_sq, ref_sq) reduction(max:max_abs)
    for (size_t idx = 0; idx < (size_t)K * K; idx++) {
        double d = (double)U_omp[idx] - (double)U_ref[idx];
        err_sq += d * d;
        ref_sq += (double)U_ref[idx] * (double)U_ref[idx];
        if (fabs(d) > max_abs) max_abs = fabs(d);
    }
    printf("  Parity vs OpenBLAS: rel_fro = %.3e | max_abs = %.3e\n", sqrt(err_sq / ref_sq), max_abs);
    free(H); free(U_omp); free(U_ref); free(scr);
    return 0;
}
