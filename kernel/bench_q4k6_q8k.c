/* bench_q4k6_q8k — R7-4 / R7-4b microbench for the q4k6 (K-trit-plane + 6-bit sub + fp16 super)
 * vec_dot on the DEPLOY path (q8_K int8 activations). Answers three measurable questions and gates
 * correctness before any speed number is trusted:
 *
 *   (1) CORRECTNESS GATE (blocking): scalar == AVX2 (== VNNI, if built+host) to a tight rel tol, and
 *       all paths == a float64 dequant-then-dot oracle relative to the term L1 norm. The trit-dot is
 *       integer-exact; only the per-sub-group scale multiply is float. A layout/scale bug shows up as
 *       O(1) here. NO ratio below is reported as valid unless GATE=PASS.
 *   (2) PACKING DECISION (R7-4): q4k6 dot throughput for the 3 layouts under decision, with bytes/bpw:
 *         BYTE_PP   148 B/256 = 4.625  bpw  (byte-aligned sub incl. sign; the R6-2-validated layout)
 *         DENSE6_PP 144 B/256 = 4.5    bpw  (dense 6-bit u6, sign dropped; per-plane super)
 *         DENSE6_SH 142 B/256 = 4.4375 bpw  (dense 6-bit u6 + one super SHARED across planes)
 *       Rule: fastest wins; if within `TIE_PCT` -> pick the smaller bpw. CAVEAT printed: DENSE6_SH
 *       (4.4375) also changes NUMERICS (planes share one super) => a QUALITY check in fake-quant is
 *       REQUIRED before adopting it; this bench measures SPEED/bytes only, not SQNR. The sub-scale
 *       COST is isolated vs a single-scale ternary proxy (TQ2_0-style, one f16/256, no sub-scales).
 *   (3) AVX-512/VNNI GATE (R7-4b): if the host has avx512_vnni AND the binary was built with it, run
 *       the vpdpbusd path vs AVX2 and print the speedup. Bar: >=1.50x => documented kernel upgrade;
 *       <1.20x => AVX2 is the ship and the lane closes with data. Host CPU flags are ALWAYS recorded;
 *       if VNNI is absent (host or build) the leg is SKIPPED gracefully with the reason.
 *
 * This is a KERNEL microbench (per-row GEMV), the honest speed proxy for CPU decode (memory-bound,
 * dominated by the weight-format bytes/throughput). The FULL e2e (real 14B decode tok/s + process
 * RSS + quality) is rd7_q4k6_e2e.py on real GGUFs. Both are reported so nothing is over-claimed.
 *
 * BUILD (pod CPU; needs q4k6_q8k.h + tqkp.h next to it; do NOT build locally):
 *   AVX2 (always):
 *     gcc -O3 -mavx2 -mfma -march=native bench_q4k6_q8k.c -o bench_q4k6_q8k -lm
 *   AVX-512 VNNI (only where the host has it; adds the R7-4b leg):
 *     gcc -O3 -mavx2 -mfma -mavx512f -mavx512bw -mavx512vl -mavx512vnni -march=native \
 *         bench_q4k6_q8k.c -o bench_q4k6_q8k_vnni -lm
 *   (-march=native is fine on the pod; the VNNI PATH is additionally gated at RUNTIME on
 *    /proc/cpuinfo so a VNNI-built binary on a non-VNNI host skips instead of SIGILL.)
 * RUN:
 *   ./bench_q4k6_q8k                 # default shapes, prints RESULT lines + a JSON blob
 *   ./bench_q4k6_q8k <in> <out> <iters>   # override one shape (in must be a multiple of 256)
 */
#define _POSIX_C_SOURCE 199309L   /* CLOCK_MONOTONIC */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "q4k6_q8k.h"

#define TIE_PCT 3.0   /* layouts within this % of the fastest count as a tie -> smaller bpw wins */

/* ---------------- host flags (recorded ALWAYS) ---------------- */
typedef struct { int avx2, fma, avx512f, avx512bw, avx512vl, avx512vnni; char raw[256]; } host_flags;
static host_flags read_host_flags(void) {
    host_flags h; memset(&h, 0, sizeof h);
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[8192];
        while (fgets(line, sizeof line, f)) {
            if (strncmp(line, "flags", 5) == 0 || strncmp(line, "Features", 8) == 0) {
                h.avx2       = strstr(line, " avx2") != NULL;
                h.fma        = strstr(line, " fma") != NULL;
                h.avx512f    = strstr(line, " avx512f") != NULL;
                h.avx512bw   = strstr(line, " avx512bw") != NULL;
                h.avx512vl   = strstr(line, " avx512vl") != NULL;
                h.avx512vnni = strstr(line, "avx512_vnni") != NULL || strstr(line, " avx512vnni") != NULL;
                snprintf(h.raw, sizeof h.raw, "avx2=%d fma=%d avx512f=%d avx512bw=%d avx512vl=%d avx512_vnni=%d",
                         h.avx2, h.fma, h.avx512f, h.avx512bw, h.avx512vl, h.avx512vnni);
                break;
            }
        }
        fclose(f);
    } else {
        snprintf(h.raw, sizeof h.raw, "cpuinfo_unavailable");
    }
    return h;
}

/* ---------------- rng ---------------- */
static uint64_t g_rng = 0x243F6A8885A308D3ull;
static inline uint32_t xr(void) { uint64_t x=g_rng; x^=x>>12; x^=x<<25; x^=x>>27; g_rng=x; return (uint32_t)((x*0x2545F4914F6CDD1Dull)>>32); }

/* ---------------- q4k6 trit-plane packer (matches tqkp_trit's 256-super stride) ---------------- */
static void pack_plane_trits(uint8_t *qs64, const int8_t *trit256) {
    memset(qs64, 0, 64);
    for (int p = 0; p < Q4K6_QK_SUPER; ++p) {
        const int byte = (p/128)*32 + (p%32), bp = (p/32)%4;
        qs64[byte] |= (uint8_t)(((int)trit256[p] + 1) << (bp*2));
    }
}

/* Build one q4k6 weight matrix [out,in] in layout `lay`, plus a float64 shadow W64[out*in] for the
 * oracle (dequantized weights). Non-negative sub-scales (production regime). */
static uint8_t *build_q4k6(int out, int in, int K, q4k6_layout lay, double **W64_out) {
    const int nsblk = in / Q4K6_QK_SUPER, nsub = q4k6_nsub();
    const size_t sb = q4k6_super_bytes(K, lay), rb = (size_t)nsblk * sb;
    uint8_t *W = (uint8_t *)calloc((size_t)out * rb, 1);
    double *W64 = (double *)malloc((size_t)out * in * sizeof(double));
    int8_t trit[Q4K6_QK_SUPER]; uint8_t sign[8], u6[8]; float scales[8];
    for (int r = 0; r < out; ++r) {
        uint8_t *row = W + (size_t)r * rb;
        for (int i = 0; i < nsblk; ++i) {
            uint8_t *blk = row + (size_t)i * sb;
            uint8_t *scale_region = blk + (size_t)K * (Q4K6_QK_SUPER/4);
            for (int k = 0; k < K; ++k) {
                for (int p = 0; p < Q4K6_QK_SUPER; ++p) trit[p] = (int8_t)((int)(xr()%3) - 1);
                pack_plane_trits(blk + (size_t)k*(Q4K6_QK_SUPER/4), trit);
                for (int j = 0; j < nsub; ++j) { sign[j] = 0; u6[j] = (uint8_t)(xr()%64); }
                /* super ~ small positive fp16 (exp 5..10) so scale*u6 stays in a sane range */
                const uint16_t superf16 = (uint16_t)(((xr()%6 + 5) << 10) | (xr() & 0x3FF));
                q4k6_pack_plane_scales(scale_region, K, k, lay, sign, u6, superf16);
            }
            /* oracle shadow: dequant this super-block into W64 */
            for (int k = 0; k < K; ++k) {
                const uint8_t *qs = blk + (size_t)k*(Q4K6_QK_SUPER/4);
                q4k6_decode_plane_scales(scale_region, K, k, lay, scales);
                for (int p = 0; p < Q4K6_QK_SUPER; ++p) {
                    const double contrib = (double)scales[p/Q4K6_G] * (double)tqkp_trit(qs, p);
                    const size_t idx = (size_t)r*in + (size_t)i*Q4K6_QK_SUPER + p;
                    if (k == 0) W64[idx] = contrib; else W64[idx] += contrib;
                }
            }
        }
    }
    *W64_out = W64;
    return W;
}

/* q8_K activation buffer for `in` weights = in/256 blocks. */
static q4k6_block_q8_K *build_q8k(int in) {
    const int nb = in / Q4K6_QK_SUPER;
    q4k6_block_q8_K *y = (q4k6_block_q8_K *)malloc((size_t)nb * sizeof(q4k6_block_q8_K));
    for (int i = 0; i < nb; ++i) {
        y[i].d = (float)((int)(xr()%1000) + 1) / 4000.0f;
        for (int p = 0; p < 256; ++p) y[i].qs[p] = (int8_t)((int)(xr()%255) - 127);
        for (int g = 0; g < 16; ++g) { int s=0; for (int t=0;t<16;++t) s += y[i].qs[g*16+t]; y[i].bsums[g] = (int16_t)s; }
    }
    return y;
}

static double oracle_dot(const double *W64_row, const q4k6_block_q8_K *y, int in, double *l1_out) {
    double acc = 0.0, l1 = 0.0;
    const int nb = in / Q4K6_QK_SUPER;
    for (int i = 0; i < nb; ++i)
        for (int p = 0; p < 256; ++p) {
            const double a = (double)y[i].qs[p] * (double)y[i].d;
            const double t = W64_row[(size_t)i*256 + p] * a;
            acc += t; l1 += (t < 0 ? -t : t);
        }
    *l1_out = l1;
    return acc;
}

static inline double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

/* time a dot kernel over all rows, `iters` passes; returns seconds and writes a checksum */
typedef float (*dotfn)(const uint8_t*, int, int, q4k6_layout, const q4k6_block_q8_K*);
static double time_dot(dotfn fn, const uint8_t *W, size_t rb, int out, int in, int K, q4k6_layout lay,
                       const q4k6_block_q8_K *y, int iters, double *checksum) {
    volatile double cs = 0.0;
    const double t0 = now_s();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < out; ++r) cs += fn(W + (size_t)r*rb, in, K, lay, y);
    const double dt = now_s() - t0;
    *checksum = cs;
    return dt;
}

int main(int argc, char **argv) {
    const host_flags H = read_host_flags();
    printf("RESULT host_flags %s\n", H.raw);
#if Q4K6_HAVE_AVX2
    const int built_avx2 = 1;
#else
    const int built_avx2 = 0;
#endif
#if Q4K6_HAVE_VNNI
    const int built_vnni = 1;
#else
    const int built_vnni = 0;
#endif
    printf("RESULT build avx2=%d vnni=%d\n", built_avx2, built_vnni);
    if (!built_avx2) printf("RESULT WARN=no_avx2_build (throughput below is scalar; ratios are meaningless)\n");

    const int K = 2;
    /* shapes: (in,out). in must be a multiple of 256. defaults span a small hot matrix + big shapes
     * near the Qwen 14B linear layers. argv overrides to a single shape. */
    int shapes[][3] = { {4096, 4096, 200}, {5120, 13824, 40}, {13824, 5120, 40} };
    int nshapes = 3;
    if (argc >= 4) { shapes[0][0]=atoi(argv[1]); shapes[0][1]=atoi(argv[2]); shapes[0][2]=atoi(argv[3]); nshapes=1; }

    int gate_fail = 0;
    /* ---- correctness gate + throughput on the first (representative) shape ---- */
    const int in0 = shapes[0][0], out0 = 512;  /* smaller out for the gate; full out for timing below */
    if (in0 % 256) { fprintf(stderr, "in must be a multiple of 256\n"); return 2; }

    const q4k6_layout LAYS[3] = { Q4K6_BYTE_PP, Q4K6_DENSE6_PP, Q4K6_DENSE6_SH };
    const char *LNAME[3] = { "BYTE_PP_4.625", "DENSE6_PP_4.5", "DENSE6_SH_4.4375" };

    for (int li = 0; li < 3; ++li) {
        const q4k6_layout lay = LAYS[li];
        double *W64; uint8_t *W = build_q4k6(out0, in0, K, lay, &W64);
        q4k6_block_q8_K *y = build_q8k(in0);
        const size_t rb = (size_t)(in0/256) * q4k6_super_bytes(K, lay);
        double worst_rel_vs_oracle = 0.0, worst_rel_scal_avx = 0.0, worst_rel_avx_vnni = 0.0;
        long vnni_checked = 0;
        for (int r = 0; r < out0; ++r) {
            const uint8_t *row = W + (size_t)r*rb;
            const float ys = q4k6_dot_scalar_q8k(row, in0, K, lay, y);
            const float ya = q4k6_dot_avx2_q8k(row, in0, K, lay, y);
            double l1; const double yo = oracle_dot(W64 + (size_t)r*in0, y, in0, &l1);
            const double rel_o = (l1 > 0) ? fabs((double)ya - yo)/l1 : 0.0;
            if (rel_o > worst_rel_vs_oracle) worst_rel_vs_oracle = rel_o;
            const double denom = fabs((double)ys) + 1e-6;
            const double rel_sa = fabs((double)ys - (double)ya)/denom;
            if (rel_sa > worst_rel_scal_avx) worst_rel_scal_avx = rel_sa;
#if Q4K6_HAVE_VNNI
            if (built_vnni && H.avx512vnni) {
                const float yv = q4k6_dot_vnni_q8k(row, in0, K, lay, y);
                const double rel_av = fabs((double)ya - (double)yv)/(fabs((double)ya)+1e-6);
                if (rel_av > worst_rel_avx_vnni) worst_rel_avx_vnni = rel_av;
                vnni_checked++;
            }
#endif
        }
        const int ok = (worst_rel_vs_oracle < 1e-4) && (worst_rel_scal_avx < 1e-4)
                    && (vnni_checked == 0 || worst_rel_avx_vnni < 1e-4);
        if (!ok) gate_fail = 1;
        printf("RESULT gate %s bpw=%.4f rowbytes=%zu oracle_maxrel_L1=%.3e scalar_vs_avx2=%.3e "
               "avx2_vs_vnni=%.3e(n=%ld) %s\n",
               LNAME[li], q4k6_bpw(K, lay), rb, worst_rel_vs_oracle, worst_rel_scal_avx,
               worst_rel_avx_vnni, vnni_checked, ok ? "PASS" : "FAIL");
        free(W); free(W64); free(y);
    }

    /* ---- throughput: streaming (bandwidth-bound, = decode) over full shapes ---- */
    printf("RESULT --- throughput (per row-dot; GBps=weight bytes/s; large shapes are bandwidth-bound=decode-representative, small may be hot) ---\n");
    double best_ns[3]; for (int i=0;i<3;++i) best_ns[i]=1e30;
    for (int si = 0; si < nshapes; ++si) {
        const int in = shapes[si][0], out = shapes[si][1], iters = shapes[si][2];
        if (in % 256) { fprintf(stderr, "shape in=%d not mult of 256, skip\n", in); continue; }
        q4k6_block_q8_K *y = build_q8k(in);
        /* q4k6, three layouts */
        for (int li = 0; li < 3; ++li) {
            const q4k6_layout lay = LAYS[li];
            double *W64; uint8_t *W = build_q4k6(out, in, K, lay, &W64); free(W64);
            const size_t rb = (size_t)(in/256) * q4k6_super_bytes(K, lay);
            double cs; const double dt = time_dot(q4k6_dot_avx2_q8k, W, rb, out, in, K, lay, y, iters, &cs);
            const double nsrow = dt/(double)iters/(double)out*1e9;
            const double gbps = (double)out*rb*(double)iters/dt/1e9;
            if (nsrow < best_ns[li]) best_ns[li] = nsrow;
            printf("RESULT tput shape=%dx%d q4k6_%s ns_row=%.1f GBps=%.2f bpw=%.4f cs=%.3e\n",
                   in, out, LNAME[li], nsrow, gbps, q4k6_bpw(K, lay), cs);
            free(W);
        }
        /* single-scale ternary proxy (TQ2_0-style, one f16/256, no sub-scales) — sub-scale-cost isolation */
        {
            double *W64; uint8_t *W = build_q4k6(out, in, K, Q4K6_BYTE_PP, &W64); free(W64);
            /* reuse BYTE_PP trit bytes; the proxy reads only K f16/256 after trits => build a matching buf */
            const size_t rb1 = (size_t)(in/256)*((size_t)K*64 + (size_t)K*2);
            uint8_t *W1 = (uint8_t*)malloc((size_t)out*rb1);
            const size_t rbBP = (size_t)(in/256)*q4k6_super_bytes(K, Q4K6_BYTE_PP);
            for (int r=0;r<out;++r) for (int i=0;i<in/256;++i) {
                const uint8_t *src = W + (size_t)r*rbBP + (size_t)i*q4k6_super_bytes(K,Q4K6_BYTE_PP);
                uint8_t *dst = W1 + (size_t)r*rb1 + (size_t)i*(K*64+K*2);
                memcpy(dst, src, (size_t)K*64);                                  /* trits */
                memcpy(dst + K*64, src + K*64 + K*8, (size_t)K*2);               /* the K super f16 as the scale */
            }
            volatile double cs=0; const double t0=now_s();
            for (int it=0; it<iters; ++it) for (int r=0;r<out;++r) cs += q4k6_ternary1scale_avx2_q8k(W1 + (size_t)r*rb1, in, K, y);
            const double dt=now_s()-t0; const double nsrow=dt/(double)iters/(double)out*1e9;
            const double gbps=(double)out*rb1*(double)iters/dt/1e9;
            printf("RESULT tput shape=%dx%d ternary1scale_TQ2_0proxy ns_row=%.1f GBps=%.2f bpw=%.4f cs=%.3e\n",
                   in, out, nsrow, gbps, (double)rb1*8.0/in, cs);
            free(W); free(W1);
        }
        free(y);
    }

    /* ---- packing decision ---- */
    int win = 0; for (int i=1;i<3;++i) if (best_ns[i] < best_ns[win]) win = i;
    /* among layouts within TIE_PCT of the fastest, pick the smallest bpw (index 2 = 4.4375 smallest) */
    int decided = win; double fastest = best_ns[win];
    for (int i=2; i>=0; --i) if ((best_ns[i]-fastest)/fastest*100.0 <= TIE_PCT) { decided = i; break; }
    printf("RESULT packing_decision fastest=%s(%.1fns) tie_pct=%.1f decided=%s bpw=%.4f\n",
           LNAME[win], fastest, TIE_PCT, LNAME[decided], q4k6_bpw(K, LAYS[decided]));
    printf("RESULT packing_caveat DENSE6_SH(4.4375) shares one super across planes => NUMERICS change; "
           "requires a fake-quant SQNR/accuracy check (rd6_q4k6_ref) before adoption. This bench = speed/bytes only.\n");

    /* ---- AVX-512/VNNI gate (R7-4b) ---- */
    if (!built_vnni) {
        printf("RESULT avx512_gate SKIP reason=binary_built_without_avx512vnni (rebuild with -mavx512vnni) host_avx512_vnni=%d\n", H.avx512vnni);
    } else if (!H.avx512vnni) {
        printf("RESULT avx512_gate SKIP reason=host_lacks_avx512_vnni host_flags=%s\n", H.raw);
    } else {
#if Q4K6_HAVE_VNNI
        const int in = shapes[0][0], out = 4096, iters = shapes[0][2];
        double *W64; uint8_t *W = build_q4k6(out, in, K, Q4K6_BYTE_PP, &W64); free(W64);
        q4k6_block_q8_K *y = build_q8k(in);
        const size_t rb = (size_t)(in/256)*q4k6_super_bytes(K, Q4K6_BYTE_PP);
        double cs_a=0, cs_v=0;
        double t0=now_s(); for (int it=0;it<iters;++it) for (int r=0;r<out;++r) cs_a += q4k6_dot_avx2_q8k(W+(size_t)r*rb, in, K, Q4K6_BYTE_PP, y);
        const double dt_a = now_s()-t0;
        t0=now_s(); for (int it=0;it<iters;++it) for (int r=0;r<out;++r) cs_v += q4k6_dot_vnni_q8k(W+(size_t)r*rb, in, K, Q4K6_BYTE_PP, y);
        const double dt_v = now_s()-t0;
        const double speedup = dt_a/dt_v;
        const char *verdict = (speedup >= 1.50) ? "UPGRADE_ge1.5x" : (speedup < 1.20) ? "AVX2_SHIP_lt1.2x" : "INCONCLUSIVE_1.2..1.5x";
        printf("RESULT avx512_gate RUN avx2_s=%.4f vnni_s=%.4f speedup=%.3f verdict=%s (cs_a=%.3e cs_v=%.3e; gate=%s)\n",
               dt_a, dt_v, speedup, verdict, cs_a, cs_v, gate_fail ? "FAIL_do_not_trust" : "PASS");
        free(W); free(y);
#endif
    }

    /* ---- compact JSON for rd7_q4k6_e2e.py to collate ---- */
    printf("JSON {\"host_flags\":\"%s\",\"built\":{\"avx2\":%d,\"vnni\":%d},\"gate\":\"%s\","
           "\"packing\":{\"decided\":\"%s\",\"bpw\":%.4f}}\n",
           H.raw, built_avx2, built_vnni, gate_fail ? "FAIL" : "PASS", LNAME[decided], q4k6_bpw(K, LAYS[decided]));

    printf("Q4K6_Q8K_BENCH=%s\n", gate_fail ? "FAIL" : "PASS");
    return gate_fail ? 1 : 0;
}
