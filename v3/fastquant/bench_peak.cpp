#include <chrono>
#include <cstdio>
#include <immintrin.h>
#include <initializer_list>
#include <omp.h>
#include <stdint.h>

static double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

int main() {
    setbuf(stdout, NULL);
    const long long ITERS = 10000000LL; // 10M iters x 16 insts = 160M insts per thread
    volatile float va = 1.0000001f, vb = 0.9999999f;

    for (int nt : {1, 2, 4}) {
        // 1. FP32 VFMADD231PS
        double t0 = now_s();
        float sink_f32 = 0;
        #pragma omp parallel num_threads(nt) reduction(+:sink_f32)
        {
            __m512 a = _mm512_set1_ps(va), b = _mm512_set1_ps(vb);
            __m512 c0=_mm512_set1_ps(1), c1=_mm512_set1_ps(2), c2=_mm512_set1_ps(3), c3=_mm512_set1_ps(4);
            __m512 c4=_mm512_set1_ps(5), c5=_mm512_set1_ps(6), c6=_mm512_set1_ps(7), c7=_mm512_set1_ps(8);
            __m512 c8=_mm512_set1_ps(9), c9=_mm512_set1_ps(10), c10=_mm512_set1_ps(11), c11=_mm512_set1_ps(12);
            __m512 c12=_mm512_set1_ps(13), c13=_mm512_set1_ps(14), c14=_mm512_set1_ps(15), c15=_mm512_set1_ps(16);
            for (long long i = 0; i < ITERS; i++) {
                asm volatile("" : "+v"(a), "+v"(b));
                c0 = _mm512_fmadd_ps(a, b, c0); c1 = _mm512_fmadd_ps(a, b, c1);
                c2 = _mm512_fmadd_ps(a, b, c2); c3 = _mm512_fmadd_ps(a, b, c3);
                c4 = _mm512_fmadd_ps(a, b, c4); c5 = _mm512_fmadd_ps(a, b, c5);
                c6 = _mm512_fmadd_ps(a, b, c6); c7 = _mm512_fmadd_ps(a, b, c7);
                c8 = _mm512_fmadd_ps(a, b, c8); c9 = _mm512_fmadd_ps(a, b, c9);
                c10 = _mm512_fmadd_ps(a, b, c10); c11 = _mm512_fmadd_ps(a, b, c11);
                c12 = _mm512_fmadd_ps(a, b, c12); c13 = _mm512_fmadd_ps(a, b, c13);
                c14 = _mm512_fmadd_ps(a, b, c14); c15 = _mm512_fmadd_ps(a, b, c15);
            }
            __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0,c1),_mm512_add_ps(c2,c3)),
                                     _mm512_add_ps(_mm512_add_ps(c4,c5),_mm512_add_ps(c6,c7)));
            s = _mm512_add_ps(s, _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c8,c9),_mm512_add_ps(c10,c11)),
                                               _mm512_add_ps(_mm512_add_ps(c12,c13),_mm512_add_ps(c14,c15))));
            sink_f32 += _mm512_reduce_add_ps(s);
        }
        double dt_f32 = now_s() - t0;
        double gflops_f32 = (double)nt * ITERS * 16.0 * 32.0 / 1e9 / dt_f32;

        // 2. BF16 VDPBF16PS
        t0 = now_s();
        float sink_bf16 = 0;
        #pragma omp parallel num_threads(nt) reduction(+:sink_bf16)
        {
            __m512bh a = (__m512bh)_mm512_set1_epi16(0x3f80), b = (__m512bh)_mm512_set1_epi16(0x3f80);
            __m512 c0=_mm512_set1_ps(1), c1=_mm512_set1_ps(2), c2=_mm512_set1_ps(3), c3=_mm512_set1_ps(4);
            __m512 c4=_mm512_set1_ps(5), c5=_mm512_set1_ps(6), c6=_mm512_set1_ps(7), c7=_mm512_set1_ps(8);
            __m512 c8=_mm512_set1_ps(9), c9=_mm512_set1_ps(10), c10=_mm512_set1_ps(11), c11=_mm512_set1_ps(12);
            __m512 c12=_mm512_set1_ps(13), c13=_mm512_set1_ps(14), c14=_mm512_set1_ps(15), c15=_mm512_set1_ps(16);
            for (long long i = 0; i < ITERS; i++) {
                asm volatile("" : "+v"(a), "+v"(b));
                c0 = _mm512_dpbf16_ps(c0, a, b); c1 = _mm512_dpbf16_ps(c1, a, b);
                c2 = _mm512_dpbf16_ps(c2, a, b); c3 = _mm512_dpbf16_ps(c3, a, b);
                c4 = _mm512_dpbf16_ps(c4, a, b); c5 = _mm512_dpbf16_ps(c5, a, b);
                c6 = _mm512_dpbf16_ps(c6, a, b); c7 = _mm512_dpbf16_ps(c7, a, b);
                c8 = _mm512_dpbf16_ps(c8, a, b); c9 = _mm512_dpbf16_ps(c9, a, b);
                c10 = _mm512_dpbf16_ps(c10, a, b); c11 = _mm512_dpbf16_ps(c11, a, b);
                c12 = _mm512_dpbf16_ps(c12, a, b); c13 = _mm512_dpbf16_ps(c13, a, b);
                c14 = _mm512_dpbf16_ps(c14, a, b); c15 = _mm512_dpbf16_ps(c15, a, b);
            }
            __m512 s = _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c0,c1),_mm512_add_ps(c2,c3)),
                                     _mm512_add_ps(_mm512_add_ps(c4,c5),_mm512_add_ps(c6,c7)));
            s = _mm512_add_ps(s, _mm512_add_ps(_mm512_add_ps(_mm512_add_ps(c8,c9),_mm512_add_ps(c10,c11)),
                                               _mm512_add_ps(_mm512_add_ps(c12,c13),_mm512_add_ps(c14,c15))));
            sink_bf16 += _mm512_reduce_add_ps(s);
        }
        double dt_bf16 = now_s() - t0;
        double gflops_bf16 = (double)nt * ITERS * 16.0 * 64.0 / 1e9 / dt_bf16;

        // 3. FP16 VFMADD231PH
        t0 = now_s();
        float sink_f16 = 0;
        #pragma omp parallel num_threads(nt) reduction(+:sink_f16)
        {
            __m512h a = _mm512_set1_ph((_Float16)0.001f), b = _mm512_set1_ph((_Float16)0.001f);
            __m512h c0=_mm512_set1_ph((_Float16)1), c1=_mm512_set1_ph((_Float16)2), c2=_mm512_set1_ph((_Float16)3), c3=_mm512_set1_ph((_Float16)4);
            __m512h c4=_mm512_set1_ph((_Float16)5), c5=_mm512_set1_ph((_Float16)6), c6=_mm512_set1_ph((_Float16)7), c7=_mm512_set1_ph((_Float16)8);
            __m512h c8=_mm512_set1_ph((_Float16)9), c9=_mm512_set1_ph((_Float16)10), c10=_mm512_set1_ph((_Float16)11), c11=_mm512_set1_ph((_Float16)12);
            __m512h c12=_mm512_set1_ph((_Float16)13), c13=_mm512_set1_ph((_Float16)14), c14=_mm512_set1_ph((_Float16)15), c15=_mm512_set1_ph((_Float16)16);
            for (long long i = 0; i < ITERS; i++) {
                asm volatile("" : "+v"(a), "+v"(b));
                c0 = _mm512_fmadd_ph(a, b, c0); c1 = _mm512_fmadd_ph(a, b, c1);
                c2 = _mm512_fmadd_ph(a, b, c2); c3 = _mm512_fmadd_ph(a, b, c3);
                c4 = _mm512_fmadd_ph(a, b, c4); c5 = _mm512_fmadd_ph(a, b, c5);
                c6 = _mm512_fmadd_ph(a, b, c6); c7 = _mm512_fmadd_ph(a, b, c7);
                c8 = _mm512_fmadd_ph(a, b, c8); c9 = _mm512_fmadd_ph(a, b, c9);
                c10 = _mm512_fmadd_ph(a, b, c10); c11 = _mm512_fmadd_ph(a, b, c11);
                c12 = _mm512_fmadd_ph(a, b, c12); c13 = _mm512_fmadd_ph(a, b, c13);
                c14 = _mm512_fmadd_ph(a, b, c14); c15 = _mm512_fmadd_ph(a, b, c15);
            }
            __m512h s = _mm512_add_ph(_mm512_add_ph(_mm512_add_ph(c0,c1),_mm512_add_ph(c2,c3)),
                                      _mm512_add_ph(_mm512_add_ph(c4,c5),_mm512_add_ph(c6,c7)));
            s = _mm512_add_ph(s, _mm512_add_ph(_mm512_add_ph(_mm512_add_ph(c8,c9),_mm512_add_ph(c10,c11)),
                                               _mm512_add_ph(_mm512_add_ph(c12,c13),_mm512_add_ph(c14,c15))));
            sink_f16 += (float)_mm512_reduce_add_ph(s);
        }
        double dt_f16 = now_s() - t0;
        double gflops_f16 = (double)nt * ITERS * 16.0 * 64.0 / 1e9 / dt_f16;

        // 4. VNNI VPDPBUSD
        t0 = now_s();
        long long sink_i8 = 0;
        #pragma omp parallel num_threads(nt) reduction(+:sink_i8)
        {
            __m512i a = _mm512_set1_epi8(1), b = _mm512_set1_epi8(1);
            __m512i c0=_mm512_set1_epi32(1), c1=_mm512_set1_epi32(2), c2=_mm512_set1_epi32(3), c3=_mm512_set1_epi32(4);
            __m512i c4=_mm512_set1_epi32(5), c5=_mm512_set1_epi32(6), c6=_mm512_set1_epi32(7), c7=_mm512_set1_epi32(8);
            __m512i c8=_mm512_set1_epi32(9), c9=_mm512_set1_epi32(10), c10=_mm512_set1_epi32(11), c11=_mm512_set1_epi32(12);
            __m512i c12=_mm512_set1_epi32(13), c13=_mm512_set1_epi32(14), c14=_mm512_set1_epi32(15), c15=_mm512_set1_epi32(16);
            for (long long i = 0; i < ITERS; i++) {
                asm volatile("" : "+v"(a), "+v"(b));
                c0 = _mm512_dpbusd_epi32(c0, a, b); c1 = _mm512_dpbusd_epi32(c1, a, b);
                c2 = _mm512_dpbusd_epi32(c2, a, b); c3 = _mm512_dpbusd_epi32(c3, a, b);
                c4 = _mm512_dpbusd_epi32(c4, a, b); c5 = _mm512_dpbusd_epi32(c5, a, b);
                c6 = _mm512_dpbusd_epi32(c6, a, b); c7 = _mm512_dpbusd_epi32(c7, a, b);
                c8 = _mm512_dpbusd_epi32(c8, a, b); c9 = _mm512_dpbusd_epi32(c9, a, b);
                c10 = _mm512_dpbusd_epi32(c10, a, b); c11 = _mm512_dpbusd_epi32(c11, a, b);
                c12 = _mm512_dpbusd_epi32(c12, a, b); c13 = _mm512_dpbusd_epi32(c13, a, b);
                c14 = _mm512_dpbusd_epi32(c14, a, b); c15 = _mm512_dpbusd_epi32(c15, a, b);
            }
            __m512i s = _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(c0,c1),_mm512_add_epi32(c2,c3)),
                                         _mm512_add_epi32(_mm512_add_epi32(c4,c5),_mm512_add_epi32(c6,c7)));
            s = _mm512_add_epi32(s, _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(c8,c9),_mm512_add_epi32(c10,c11)),
                                                     _mm512_add_epi32(_mm512_add_epi32(c12,c13),_mm512_add_epi32(c14,c15))));
            sink_i8 += _mm512_reduce_add_epi32(s);
        }
        double dt_i8 = now_s() - t0;
        double gops_i8 = (double)nt * ITERS * 16.0 * 128.0 / 1e9 / dt_i8;

        printf("nt=%d | FP32_FMA=%.1f GFLOP/s | BF16_DP=%.1f GFLOP/s | FP16_FMA=%.1f GFLOP/s | VNNI_I8=%.1f GOP/s\n",
               nt, gflops_f32, gflops_bf16, gflops_f16, gops_i8);
    }
    return 0;
}
