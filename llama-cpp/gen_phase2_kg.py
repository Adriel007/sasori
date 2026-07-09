#!/usr/bin/env python3
"""Insert the 12 g-variable ggml types TQ{K}P_G{g} (K in 1..4, g in 32/64/128; ids 46..57) into a
llama.cpp tree that already has the TQ1P..TQ4P patch applied. Run after gen_phase1_kg.py; then
`git diff` regenerates the full patch.

Super-block is always 256; g only sets the number of f16 sub-scales per plane (nsub = 256/g).
type_size is fixed per ggml type, so each (K,g) is its own type. Trits are packed in 256-weight
strided blocks; the dequant/vec_dot pick the sub-scale d[k][p//g]. vec_dot: multiplication-free
scalar (quants.c) + AVX2 per sub-group (arch/x86/quants.c).

    python gen_phase1_kg.py <llama.cpp>
    python gen_phase2_kg.py <llama.cpp>
    git -C <llama.cpp> diff > tq-llamacpp-b9509.patch
"""
from __future__ import annotations

import os
import sys

TYPES = [(K, g, 46 + i, f"tq{K}p_g{g}", f"TQ{K}P_G{g}")
         for i, (K, g) in enumerate((K, g) for K in (1, 2, 3, 4) for g in (32, 64, 128))]


def edit(root: str, rel: str, anchor: str, replacement: str, count: int = 1) -> None:
    path = os.path.join(root, rel)
    with open(path) as f:
        text = f.read()
    n = text.count(anchor)
    if n != count:
        raise SystemExit(f"{rel}: anchor found {n}x, expected {count}x:\n  {anchor[:80]!r}")
    with open(path, "w") as f:
        f.write(text.replace(anchor, replacement))
    print(f"  {rel}: {count} edit(s)")


def main(root: str) -> int:
    # 1. enum (ids 46..57, COUNT -> 58)
    enums = "".join(f"        GGML_TYPE_{NAME:<9} = {tid}, // sasori K={K} g={g}\n"
                    for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/include/ggml.h",
         "        GGML_TYPE_COUNT   = 46,",
         enums + "        GGML_TYPE_COUNT   = 58,")

    # 2. block-size macro (super-block 256; nsub = 256/g scales per plane)
    edit(root, "ggml/src/ggml-common.h",
         'static_assert(sizeof(block_tq4p) == 4*(QK_TQ4P/4) + 4*sizeof(ggml_half), "wrong tq4p block size/padding");',
         'static_assert(sizeof(block_tq4p) == 4*(QK_TQ4P/4) + 4*sizeof(ggml_half), "wrong tq4p block size/padding");\n\n'
         "// sasori g-variable types: 256-trit strided super-block per plane + nsub = 256/g f16 scales/plane;\n"
         "// no named struct, type_size = TQKP_GV_BYTES(K, g).\n"
         "#define QK_TQKP_SUPER 256\n"
         "#define TQKP_GV_BYTES(K, g) ((K)*(QK_TQKP_SUPER/4) + (K)*(QK_TQKP_SUPER/(g))*2)")

    # 3. dequant generic + 12 wrappers + 12 quantize stubs (ggml-quants.c)
    deq = (
        "// sasori g-variable TQ{K}P_G{g} dequant: super-block 256, sub-scale d[k][p/g]; strided planes.\n"
        "static void tqkp_gv_dequantize(const uint8_t * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k, int K, int g) {\n"
        "    assert(k % QK_TQKP_SUPER == 0);\n"
        "    const int nsub = QK_TQKP_SUPER / g, qb = QK_TQKP_SUPER / 4, bpb = K*qb + K*nsub*2;\n"
        "    const int64_t nb = k / QK_TQKP_SUPER;\n"
        "    for (int64_t i = 0; i < nb; ++i) {\n"
        "        const uint8_t * GGML_RESTRICT blk = x + (size_t) i * bpb;\n"
        "        const ggml_half * GGML_RESTRICT d = (const ggml_half *)(blk + K*qb);\n"
        "        for (int p = 0; p < QK_TQKP_SUPER; ++p) {\n"
        "            const int byte = (p/128)*32 + (p%32), bp = (p/32)%4, sub = p/g;\n"
        "            float acc = 0.0f;\n"
        "            for (int kk = 0; kk < K; ++kk) {\n"
        "                const int t = ((blk[kk*qb + byte] >> (bp*2)) & 3) - 1;\n"
        "                acc += GGML_FP16_TO_FP32(d[kk*nsub + sub]) * (float) t;\n"
        "            }\n"
        "            y[i*QK_TQKP_SUPER + p] = acc;\n"
        "        }\n"
        "    }\n"
        "}\n\n"
    )
    for K, g, tid, sym, NAME in TYPES:
        deq += (f"void dequantize_row_{sym}(const void * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) "
                f"{{ tqkp_gv_dequantize((const uint8_t *) x, y, k, {K}, {g}); }}\n"
                f"void quantize_row_{sym}_ref(const void * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k) "
                f"{{ (void) x; (void) y; (void) k; GGML_ABORT(\"{NAME} quantization is done in Python (sasori)\"); }}\n"
                f"size_t quantize_{sym}(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) "
                f"{{ (void) src; (void) dst; (void) nrow; (void) n_per_row; (void) quant_weights; GGML_ABORT(\"{NAME} quantization is done in Python (sasori)\"); }}\n")
    edit(root, "ggml/src/ggml-quants.c",
         '// ====================== "True" 2-bit (de)-quantization',
         deq + '\n// ====================== "True" 2-bit (de)-quantization')

    # 3b. validate helper + 12 cases (ggml-quants.c)
    edit(root, "ggml/src/ggml-quants.c",
         "bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes) {",
         "static bool validate_tqkp_gv(const void * data, size_t nb, int K, int g) {\n"
         "    const int nsub = 256 / g, qb = 64, bpb = K*qb + K*nsub*2, nscales = K*nsub;\n"
         "    const uint8_t * p = (const uint8_t *) data;\n"
         "    for (size_t i = 0; i < nb; ++i) {\n"
         "        const ggml_half * d = (const ggml_half *)(p + i*bpb + K*qb);\n"
         "        for (int j = 0; j < nscales; ++j) { if (!validate_fp16(d[j], i)) { return false; } }\n"
         "    }\n"
         "    return true;\n"
         "}\n\n"
         "bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes) {")
    val_cases = "".join(
        f"        case GGML_TYPE_{NAME}: {{ if (!validate_tqkp_gv(data, nb, {K}, {g})) {{ return false; }} }} break;\n"
        for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-quants.c",
         "        case GGML_TYPE_TQ4P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_DMNO_F16_IMPL(block_tq4p, data, nb, d1, d2, d3, d4);\n"
         "            } break;",
         "        case GGML_TYPE_TQ4P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_DMNO_F16_IMPL(block_tq4p, data, nb, d1, d2, d3, d4);\n"
         "            } break;\n" + val_cases)

    # 4. ggml-quants.h decls
    dq = "".join(f"GGML_API void dequantize_row_{sym}(const void * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
                 for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API void dequantize_row_tq4p(const block_tq4p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
         "GGML_API void dequantize_row_tq4p(const block_tq4p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n" + dq.rstrip("\n"))
    qz = "".join(f"GGML_API size_t quantize_{sym}(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
                 for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API size_t quantize_tq4p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
         "GGML_API size_t quantize_tq4p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n" + qz.rstrip("\n"))
    qzr = "".join(f"GGML_API void quantize_row_{sym}_ref(const void * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
                  for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API void quantize_row_tq4p_ref(const float * GGML_RESTRICT x, block_tq4p * GGML_RESTRICT y, int64_t k);",
         "GGML_API void quantize_row_tq4p_ref(const float * GGML_RESTRICT x, block_tq4p * GGML_RESTRICT y, int64_t k);\n" + qzr.rstrip("\n"))

    # 5. scalar vec_dot generic + 12 (main + _generic) + 12 quantize_row stubs (ggml-cpu/quants.c)
    vd = (
        "// sasori g-variable vec_dot, scalar: trit*activation, sub-scale d[k][p/g] per group. AVX2 in arch/x86.\n"
        "static void tqkp_gv_vec_dot(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int K, int g) {\n"
        "    assert(n % QK_TQKP_SUPER == 0);\n"
        "    const int nsub = QK_TQKP_SUPER / g, qb = QK_TQKP_SUPER / 4, bpb = K*qb + K*nsub*2;\n"
        "    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;\n"
        "    const uint8_t * GGML_RESTRICT x = (const uint8_t *) vx;\n"
        "    const int nb = n / QK_TQKP_SUPER;\n"
        "    float sumf = 0.0f;\n"
        "    for (int i = 0; i < nb; ++i) {\n"
        "        const uint8_t * GGML_RESTRICT blk = x + (size_t) i * bpb;\n"
        "        const ggml_half * GGML_RESTRICT d = (const ggml_half *)(blk + K*qb);\n"
        "        for (int kk = 0; kk < K; ++kk) {\n"
        "            for (int sub = 0; sub < nsub; ++sub) {\n"
        "                int32_t acc = 0;\n"
        "                for (int pp = 0; pp < g; ++pp) {\n"
        "                    const int p = sub*g + pp;\n"
        "                    const int byte = (p/128)*32 + (p%32), bp = (p/32)%4;\n"
        "                    const int t = ((blk[kk*qb + byte] >> (bp*2)) & 3) - 1;\n"
        "                    acc += t * (int) y[i].qs[p];\n"
        "                }\n"
        "                sumf += y[i].d * GGML_FP16_TO_FP32(d[kk*nsub + sub]) * (float) acc;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    *s = sumf;\n"
        "}\n\n"
    )
    sig = "int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc"
    body = "GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);"
    for K, g, tid, sym, NAME in TYPES:
        vd += (f"void ggml_vec_dot_{sym}_q8_K_generic({sig}) {{ {body} tqkp_gv_vec_dot(n, s, vx, vy, {K}, {g}); }}\n"
               f"void quantize_row_{sym}(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) "
               f"{{ GGML_UNUSED(x); GGML_UNUSED(vy); GGML_UNUSED(k); GGML_ABORT(\"{NAME} quantization is done in Python (sasori)\"); }}\n")
    edit(root, "ggml/src/ggml-cpu/quants.c",
         "//===================================== Q8_K ==============================================",
         vd + "//===================================== Q8_K ==============================================")

    # 5b. AVX2 vec_dot per sub-group (arch/x86/quants.c): the 256 trits -> 8 chunks of 32 (strided),
    # g/32 chunks per scale sub-group; accumulate maddubs per sub-group, subtract the sub-group bsums
    # (u = trit+1 trick), apply the sub-scale. Scalar fallback when not built with AVX2.
    avx = (
        "#if defined(__AVX2__)\n"
        "static void tqkp_gv_vec_dot_avx2(int n, float * GGML_RESTRICT s, const void * GGML_RESTRICT vx, const void * GGML_RESTRICT vy, int K, int g) {\n"
        "    const int nsub = QK_TQKP_SUPER / g, qb = QK_TQKP_SUPER / 4, bpb = K*qb + K*nsub*2;\n"
        "    const int cps = g / 32;  // chunks (of 32 weights) per scale sub-group: g=32/64/128 -> 1/2/4\n"
        "    const block_q8_K * GGML_RESTRICT y = (const block_q8_K *) vy;\n"
        "    const uint8_t * GGML_RESTRICT x = (const uint8_t *) vx;\n"
        "    const int nb = n / QK_TQKP_SUPER;\n"
        "    const __m256i mask = _mm256_set1_epi8(3), ones = _mm256_set1_epi16(1);\n"
        "    __m256 sumf = _mm256_setzero_ps();  // partials stay in lanes; one hsum at the end (as the g=256 kernel)\n"
        "    for (int i = 0; i < nb; ++i) {\n"
        "        const uint8_t * GGML_RESTRICT blk = x + (size_t) i * bpb;\n"
        "        const ggml_half * GGML_RESTRICT d = (const ggml_half *)(blk + K*qb);\n"
        "        __m256i qy[8];\n"
        "        for (int c = 0; c < 8; ++c) qy[c] = _mm256_loadu_si256((const __m256i *)(y[i].qs + c*32));\n"
        "        const int16_t * GGML_RESTRICT bs = y[i].bsums;\n"
        "        for (int k = 0; k < K; ++k) {\n"
        "            const uint8_t * GGML_RESTRICT qs = blk + (size_t) k * qb;\n"
        "            __m256i m[8];\n"
        "            __m256i pa = _mm256_loadu_si256((const __m256i *)(qs + 0));\n"
        "            m[0] = _mm256_maddubs_epi16(_mm256_and_si256(pa, mask), qy[0]);\n"
        "            m[1] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 2), mask), qy[1]);\n"
        "            m[2] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 4), mask), qy[2]);\n"
        "            m[3] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pa, 6), mask), qy[3]);\n"
        "            __m256i pb = _mm256_loadu_si256((const __m256i *)(qs + 32));\n"
        "            m[4] = _mm256_maddubs_epi16(_mm256_and_si256(pb, mask), qy[4]);\n"
        "            m[5] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 2), mask), qy[5]);\n"
        "            m[6] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 4), mask), qy[6]);\n"
        "            m[7] = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(pb, 6), mask), qy[7]);\n"
        "            for (int sub = 0; sub < nsub; ++sub) {\n"
        "                __m256i acc = _mm256_setzero_si256();\n"
        "                int32_t ysum = 0;\n"
        "                for (int cc = 0; cc < cps; ++cc) {\n"
        "                    const int c = sub*cps + cc;\n"
        "                    acc = _mm256_add_epi16(acc, m[c]);\n"
        "                    ysum += (int32_t) bs[c*2] + (int32_t) bs[c*2 + 1];\n"
        "                }\n"
        "                // sum(u*y) partials in lanes; subtract the sub-group ysum from one lane -> sum(t*y)\n"
        "                __m256i r = _mm256_sub_epi32(_mm256_madd_epi16(acc, ones), _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, ysum));\n"
        "                const float sc = y[i].d * GGML_CPU_FP16_TO_FP32(d[k*nsub + sub]);\n"
        "                sumf = _mm256_add_ps(sumf, _mm256_mul_ps(_mm256_cvtepi32_ps(r), _mm256_set1_ps(sc)));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    *s = hsum_float_8(sumf);\n"
        "}\n"
        "#endif\n\n"
    )
    for K, g, tid, sym, NAME in TYPES:
        avx += (f"void ggml_vec_dot_{sym}_q8_K({sig}) {{\n    {body}\n"
                f"#if defined(__AVX2__)\n    tqkp_gv_vec_dot_avx2(n, s, vx, vy, {K}, {g});\n"
                f"#else\n    ggml_vec_dot_{sym}_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);\n#endif\n}}\n")
    edit(root, "ggml/src/ggml-cpu/arch/x86/quants.c",
         "void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {",
         avx + "void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {")

    # 5c. arch-fallback: 12 defines (generic <- main) in each of the 6 sections
    edit(root, "ggml/src/ggml-cpu/arch-fallback.h",
         "#define ggml_vec_dot_tq1p_q8_K_generic ggml_vec_dot_tq1p_q8_K\n"
         "#define ggml_vec_dot_tq4p_q8_K_generic ggml_vec_dot_tq4p_q8_K",
         "#define ggml_vec_dot_tq1p_q8_K_generic ggml_vec_dot_tq1p_q8_K\n"
         "#define ggml_vec_dot_tq4p_q8_K_generic ggml_vec_dot_tq4p_q8_K\n"
         + "".join(f"#define ggml_vec_dot_{sym}_q8_K_generic ggml_vec_dot_{sym}_q8_K\n"
                   for K, g, tid, sym, NAME in TYPES).rstrip("\n"),
         count=6)

    # 6. ggml-cpu/quants.h decls (quantize_row + vec_dot + vec_dot_generic)
    qr = "".join(f"void quantize_row_{sym}(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
                 for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-cpu/quants.h",
         "void quantize_row_tq4p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
         "void quantize_row_tq4p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n" + qr.rstrip("\n"))
    sig = "int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc"
    vdd = "".join(f"void ggml_vec_dot_{sym}_q8_K({sig});\n" for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-cpu/quants.h",
         f"void ggml_vec_dot_tq4p_q8_K({sig});",
         f"void ggml_vec_dot_tq4p_q8_K({sig});\n" + vdd.rstrip("\n"))
    vdg = "".join(f"void ggml_vec_dot_{sym}_q8_K_generic({sig});\n" for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-cpu/quants.h",
         f"void ggml_vec_dot_tq4p_q8_K_generic({sig});",
         f"void ggml_vec_dot_tq4p_q8_K_generic({sig});\n" + vdg.rstrip("\n"))

    # 7. ggml.c type_traits + quantize_chunk
    tt = "".join(
        f"    [GGML_TYPE_{NAME}] = {{\n"
        f'        .type_name                = "{sym}",\n'
        f"        .blck_size                = QK_TQKP_SUPER,\n"
        f"        .type_size                = TQKP_GV_BYTES({K}, {g}),\n"
        f"        .is_quantized             = true,\n"
        f"        .to_float                 = (ggml_to_float_t) dequantize_row_{sym},\n"
        f"        .from_float_ref           = (ggml_from_float_t) quantize_row_{sym}_ref,\n"
        f"    }},\n"
        for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml.c",
         "    [36] = { // GGML_TYPE_IQ4_NL_4_4",
         tt + "    [36] = { // GGML_TYPE_IQ4_NL_4_4")
    qc = "".join(
        f"        case GGML_TYPE_{NAME}: result = quantize_{sym}(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
        for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml.c",
         "        case GGML_TYPE_TQ4P:    result = quantize_tq4p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
         "        case GGML_TYPE_TQ4P:    result = quantize_tq4p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n" + qc.rstrip("\n"))

    # 8. ggml-cpu.c type_traits_cpu
    ttc = "".join(
        f"    [GGML_TYPE_{NAME}] = {{\n"
        f"        .from_float               = quantize_row_{sym},\n"
        f"        .vec_dot                  = ggml_vec_dot_{sym}_q8_K,\n"
        f"        .vec_dot_type             = GGML_TYPE_Q8_K,\n"
        f"        .nrows                    = 1,\n"
        f"    }},\n"
        for K, g, tid, sym, NAME in TYPES)
    edit(root, "ggml/src/ggml-cpu/ggml-cpu.c",
         "    [GGML_TYPE_I32] = {",
         ttc + "    [GGML_TYPE_I32] = {")

    print(f"gen_phase2_kg: {len(TYPES)} g-variable types inserted. `git diff` to regenerate the patch.")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: gen_phase2_kg.py <llama.cpp-root>")
    raise SystemExit(main(sys.argv[1]))
