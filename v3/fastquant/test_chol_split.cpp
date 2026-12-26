#include "fq_chol_omp.h"
#include <chrono>
#include <cstdio>
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() {
    setbuf(stdout, NULL);
    const int K = 8960;
    float * H = (float *)fq::alloc64((size_t)K * K * sizeof(float));
    float * U = (float *)fq::alloc64((size_t)K * K * sizeof(float));
    float * scr = (float *)fq::alloc64((size_t)((K + 47) / 48) * 256 * 48 * sizeof(float));
    #pragma omp parallel for num_threads(4)
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
            H[(size_t)i * K + j] = (i == j) ? 10.0f : (0.0005f * sinf(0.01f * (float)((i + 1) * (j + 1) % 997)));
    memcpy(U, H, (size_t)K * K * sizeof(float));
    double t0 = now_s();
    int i1 = fq::spotrf_lower_omp_avx512(U, K, scr, 4);
    double t1 = now_s();
    int i2 = fq::strtri_lower_omp_avx512(U, K, scr, 4);
    double t2 = now_s();
    printf("spotrf=%.3fs (%.1f GFLOP/s) | strtri=%.3fs (%.1f GFLOP/s) | sum=%.3fs (28L=%.1fs) info=%d,%d\n",
           t1-t0, (K/1e3)*(K/1e3)*(K/1e3)/3.0/(t1-t0),
           t2-t1, (K/1e3)*(K/1e3)*(K/1e3)/3.0/(t2-t1),
           t2-t0, 28.0*(t2-t0), i1, i2);
    free(H); free(U); free(scr);
    return 0;
}
