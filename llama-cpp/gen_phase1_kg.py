
from __future__ import annotations

import os
import sys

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
    
    edit(root, "ggml/include/ggml.h",
         "        GGML_TYPE_COUNT   = 44,",
         "        GGML_TYPE_TQ1P    = 44, // sasori single-trit-plane (one trit plane + one per-block scale)\n"
         "        GGML_TYPE_TQ4P    = 45, // sasori quad-trit-plane (four trit planes + four per-block scales)\n"
         "        GGML_TYPE_COUNT   = 46,")

    edit(root, "ggml/src/ggml-common.h",
         'static_assert(sizeof(block_tq3p) == 3*(QK_TQ3P/4) + 3*sizeof(ggml_half), "wrong tq3p block size/padding");',
         'static_assert(sizeof(block_tq3p) == 3*(QK_TQ3P/4) + 3*sizeof(ggml_half), "wrong tq3p block size/padding");\n\n'
         "#define QK_TQ1P 256\n"
         "typedef struct {\n"
         "    uint8_t qs1[QK_TQ1P/4]; // single plane, 2 bits per trit (tq2_0 strided layout)\n"
         "    ggml_half d;            // plane scale\n"
         "} block_tq1p;\n"
         'static_assert(sizeof(block_tq1p) == (QK_TQ1P/4) + sizeof(ggml_half), "wrong tq1p block size/padding");\n\n'
         "#define QK_TQ4P 256\n"
         "typedef struct {\n"
         "    uint8_t qs1[QK_TQ4P/4]; // plane 1, 2 bits per trit (tq2_0 strided layout)\n"
         "    uint8_t qs2[QK_TQ4P/4]; // plane 2\n"
         "    uint8_t qs3[QK_TQ4P/4]; // plane 3\n"
         "    uint8_t qs4[QK_TQ4P/4]; // plane 4 (= block_tq3p + one extra plane)\n"
         "    ggml_half d1;\n"
         "    ggml_half d2;\n"
         "    ggml_half d3;\n"
         "    ggml_half d4;\n"
         "} block_tq4p;\n"
         'static_assert(sizeof(block_tq4p) == 4*(QK_TQ4P/4) + 4*sizeof(ggml_half), "wrong tq4p block size/padding");')

    edit(root, "ggml/src/ggml-cpu/arch-fallback.h",
         "#define ggml_vec_dot_tq2p_q8_K_generic ggml_vec_dot_tq2p_q8_K\n"
         "#define ggml_vec_dot_tq3p_q8_K_generic ggml_vec_dot_tq3p_q8_K",
         "#define ggml_vec_dot_tq2p_q8_K_generic ggml_vec_dot_tq2p_q8_K\n"
         "#define ggml_vec_dot_tq3p_q8_K_generic ggml_vec_dot_tq3p_q8_K\n"
         "#define ggml_vec_dot_tq1p_q8_K_generic ggml_vec_dot_tq1p_q8_K\n"
         "#define ggml_vec_dot_tq4p_q8_K_generic ggml_vec_dot_tq4p_q8_K",
         count=6)

    edit(root, "ggml/src/ggml-cpu/arch/x86/quants.c",
         "void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {",
         _AVX2_TQ1P + "\n" + _AVX2_TQ4P + "\n"
         "void ggml_vec_dot_q2_K_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {")

    edit(root, "ggml/src/ggml-cpu/ggml-cpu.c",
         "    [GGML_TYPE_I32] = {",
         "    [GGML_TYPE_TQ1P] = {\n"
         "        .from_float               = quantize_row_tq1p,\n"
         "        .vec_dot                  = ggml_vec_dot_tq1p_q8_K,\n"
         "        .vec_dot_type             = GGML_TYPE_Q8_K,\n"
         "        .nrows                    = 1,\n"
         "    },\n"
         "    [GGML_TYPE_TQ4P] = {\n"
         "        .from_float               = quantize_row_tq4p,\n"
         "        .vec_dot                  = ggml_vec_dot_tq4p_q8_K,\n"
         "        .vec_dot_type             = GGML_TYPE_Q8_K,\n"
         "        .nrows                    = 1,\n"
         "    },\n"
         "    [GGML_TYPE_I32] = {")

    edit(root, "ggml/src/ggml-cpu/quants.c",
         "//===================================== Q8_K ==============================================",
         _SCALAR_TQ1P + "\n" + _SCALAR_TQ4P + "\n"
         "//===================================== Q8_K ==============================================")

    edit(root, "ggml/src/ggml-cpu/quants.h",
         "void quantize_row_tq2p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
         "void quantize_row_tq3p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);",
         "void quantize_row_tq2p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
         "void quantize_row_tq3p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
         "void quantize_row_tq1p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);\n"
         "void quantize_row_tq4p(const float * GGML_RESTRICT x, void * GGML_RESTRICT y, int64_t k);")
    edit(root, "ggml/src/ggml-cpu/quants.h",
         "void ggml_vec_dot_tq2p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq3p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
         "void ggml_vec_dot_tq2p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq3p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq1p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq4p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);")
    edit(root, "ggml/src/ggml-cpu/quants.h",
         "void ggml_vec_dot_tq2p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq3p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);",
         "void ggml_vec_dot_tq2p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq3p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq1p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);\n"
         "void ggml_vec_dot_tq4p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc);")

    edit(root, "ggml/src/ggml-quants.c",
         '// ====================== "True" 2-bit (de)-quantization',
         _DEQ_TQ1P + "\n" + _DEQ_TQ4P + "\n"
         '// ====================== "True" 2-bit (de)-quantization')
    
    edit(root, "ggml/src/ggml-quants.c",
         "#define VALIDATE_ROW_DATA_E_E8M0_IMPL(type, data, nb) \\",
         "#define VALIDATE_ROW_DATA_DMNO_F16_IMPL(type, data, nb, d, m, n, o) \\\n"
         "    const type * q = (const type *) (data); \\\n"
         "    for (size_t i = 0; i < (nb); ++i) { \\\n"
         "        if (!validate_fp16(q[i].d, i) || !validate_fp16(q[i].m, i) || !validate_fp16(q[i].n, i) || !validate_fp16(q[i].o, i)) { \\\n"
         "            return false; \\\n"
         "        } \\\n"
         "    }\n\n"
         "#define VALIDATE_ROW_DATA_E_E8M0_IMPL(type, data, nb) \\")
    
    edit(root, "ggml/src/ggml-quants.c",
         "        case GGML_TYPE_TQ3P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_DMN_F16_IMPL(block_tq3p, data, nb, d1, d2, d3);\n"
         "            } break;",
         "        case GGML_TYPE_TQ3P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_DMN_F16_IMPL(block_tq3p, data, nb, d1, d2, d3);\n"
         "            } break;\n"
         "        case GGML_TYPE_TQ1P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_D_F16_IMPL(block_tq1p, data, nb);\n"
         "            } break;\n"
         "        case GGML_TYPE_TQ4P:\n"
         "            {\n"
         "                VALIDATE_ROW_DATA_DMNO_F16_IMPL(block_tq4p, data, nb, d1, d2, d3, d4);\n"
         "            } break;")

    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API void quantize_row_tq2p_ref(const float * GGML_RESTRICT x, block_tq2p * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void quantize_row_tq3p_ref(const float * GGML_RESTRICT x, block_tq3p * GGML_RESTRICT y, int64_t k);",
         "GGML_API void quantize_row_tq2p_ref(const float * GGML_RESTRICT x, block_tq2p * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void quantize_row_tq3p_ref(const float * GGML_RESTRICT x, block_tq3p * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void quantize_row_tq1p_ref(const float * GGML_RESTRICT x, block_tq1p * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void quantize_row_tq4p_ref(const float * GGML_RESTRICT x, block_tq4p * GGML_RESTRICT y, int64_t k);")
    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API void dequantize_row_tq2p(const block_tq2p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void dequantize_row_tq3p(const block_tq3p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);",
         "GGML_API void dequantize_row_tq2p(const block_tq2p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void dequantize_row_tq3p(const block_tq3p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void dequantize_row_tq1p(const block_tq1p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);\n"
         "GGML_API void dequantize_row_tq4p(const block_tq4p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);")
    edit(root, "ggml/src/ggml-quants.h",
         "GGML_API size_t quantize_tq2p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
         "GGML_API size_t quantize_tq3p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);",
         "GGML_API size_t quantize_tq2p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
         "GGML_API size_t quantize_tq3p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
         "GGML_API size_t quantize_tq1p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);\n"
         "GGML_API size_t quantize_tq4p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrows, int64_t n_per_row, const float * imatrix);")

    edit(root, "ggml/src/ggml.c",
         "    [36] = { // GGML_TYPE_IQ4_NL_4_4",
         "    [GGML_TYPE_TQ1P] = {\n"
         '        .type_name                = "tq1p",\n'
         "        .blck_size                = QK_TQ1P,\n"
         "        .type_size                = sizeof(block_tq1p),\n"
         "        .is_quantized             = true,\n"
         "        .to_float                 = (ggml_to_float_t) dequantize_row_tq1p,\n"
         "        .from_float_ref           = (ggml_from_float_t) quantize_row_tq1p_ref,\n"
         "    },\n"
         "    [GGML_TYPE_TQ4P] = {\n"
         '        .type_name                = "tq4p",\n'
         "        .blck_size                = QK_TQ4P,\n"
         "        .type_size                = sizeof(block_tq4p),\n"
         "        .is_quantized             = true,\n"
         "        .to_float                 = (ggml_to_float_t) dequantize_row_tq4p,\n"
         "        .from_float_ref           = (ggml_from_float_t) quantize_row_tq4p_ref,\n"
         "    },\n"
         "    [36] = { // GGML_TYPE_IQ4_NL_4_4")
    edit(root, "ggml/src/ggml.c",
         "        case GGML_TYPE_TQ3P:    result = quantize_tq3p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;",
         "        case GGML_TYPE_TQ3P:    result = quantize_tq3p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
         "        case GGML_TYPE_TQ1P:    result = quantize_tq1p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;\n"
         "        case GGML_TYPE_TQ4P:    result = quantize_tq4p   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;")

    print("gen_phase1_kg: all edits applied. `git diff` to regenerate the patch.")
    return 0

_AVX2_TQ1P = r"""void ggml_vec_dot_tq1p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQ1P == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq1p * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_TQ1P;

#if defined(__AVX2__)
    // One trit plane; same TQ2_0 maddubs/ysum scheme as tq2p (one plane instead of two).
    __m256 sumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();

        for (size_t j = 0; j < sizeof(x->qs1); j += 32) {
            const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 +  0));
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 32));
            const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 64));
            const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 96));

            __m256i p0 = _mm256_loadu_si256((const __m256i *) (x[i].qs1 + j));
            __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(p0, 2), _mm256_set1_epi8(3));
            __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), _mm256_set1_epi8(3));
            __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(p0, 6), _mm256_set1_epi8(3));
            p0 = _mm256_and_si256(p0, _mm256_set1_epi8(3));
            a0 = _mm256_add_epi16(a0, _mm256_add_epi16(_mm256_maddubs_epi16(p0, qy0), _mm256_maddubs_epi16(p1, qy1)));
            a1 = _mm256_add_epi16(a1, _mm256_add_epi16(_mm256_maddubs_epi16(p2, qy2), _mm256_maddubs_epi16(p3, qy3)));
        }

        const __m256i ysum = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m256  d1   = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d));

        __m256i sa = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(a0, a1), ysum), _mm256_set1_epi16(1));

        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sa), d1), sumf);
    }

    *s = hsum_float_8(sumf);
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq1p_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}
"""

_AVX2_TQ4P = r"""void ggml_vec_dot_tq4p_q8_K(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQ4P == 0);
    assert(nrc == 1);
    UNUSED(nrc);
    UNUSED(bx);
    UNUSED(by);
    UNUSED(bs);

    const block_tq4p * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;

    const int nb = n / QK_TQ4P;

#if defined(__AVX2__)
    // Four trit planes; same scheme as tq3p + one plane. Per-plane int16 accumulators stay in range
    // (independent per plane), cross-block accumulation is fp32.
    __m256 sumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        __m256i a0 = _mm256_setzero_si256(); // plane 1
        __m256i a1 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256(); // plane 2
        __m256i b1 = _mm256_setzero_si256();
        __m256i c0 = _mm256_setzero_si256(); // plane 3
        __m256i c1 = _mm256_setzero_si256();
        __m256i e0 = _mm256_setzero_si256(); // plane 4
        __m256i e1 = _mm256_setzero_si256();

        for (size_t j = 0; j < sizeof(x->qs1); j += 32) {
            const __m256i qy0 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 +  0));
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 32));
            const __m256i qy2 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 64));
            const __m256i qy3 = _mm256_loadu_si256((const __m256i *) (y[i].qs + j*4 + 96));

            __m256i p0 = _mm256_loadu_si256((const __m256i *) (x[i].qs1 + j));
            __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(p0, 2), _mm256_set1_epi8(3));
            __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(p0, 4), _mm256_set1_epi8(3));
            __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(p0, 6), _mm256_set1_epi8(3));
            p0 = _mm256_and_si256(p0, _mm256_set1_epi8(3));
            a0 = _mm256_add_epi16(a0, _mm256_add_epi16(_mm256_maddubs_epi16(p0, qy0), _mm256_maddubs_epi16(p1, qy1)));
            a1 = _mm256_add_epi16(a1, _mm256_add_epi16(_mm256_maddubs_epi16(p2, qy2), _mm256_maddubs_epi16(p3, qy3)));

            __m256i r0 = _mm256_loadu_si256((const __m256i *) (x[i].qs2 + j));
            __m256i r1 = _mm256_and_si256(_mm256_srli_epi16(r0, 2), _mm256_set1_epi8(3));
            __m256i r2 = _mm256_and_si256(_mm256_srli_epi16(r0, 4), _mm256_set1_epi8(3));
            __m256i r3 = _mm256_and_si256(_mm256_srli_epi16(r0, 6), _mm256_set1_epi8(3));
            r0 = _mm256_and_si256(r0, _mm256_set1_epi8(3));
            b0 = _mm256_add_epi16(b0, _mm256_add_epi16(_mm256_maddubs_epi16(r0, qy0), _mm256_maddubs_epi16(r1, qy1)));
            b1 = _mm256_add_epi16(b1, _mm256_add_epi16(_mm256_maddubs_epi16(r2, qy2), _mm256_maddubs_epi16(r3, qy3)));

            __m256i w0 = _mm256_loadu_si256((const __m256i *) (x[i].qs3 + j));
            __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(w0, 2), _mm256_set1_epi8(3));
            __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(w0, 4), _mm256_set1_epi8(3));
            __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(w0, 6), _mm256_set1_epi8(3));
            w0 = _mm256_and_si256(w0, _mm256_set1_epi8(3));
            c0 = _mm256_add_epi16(c0, _mm256_add_epi16(_mm256_maddubs_epi16(w0, qy0), _mm256_maddubs_epi16(w1, qy1)));
            c1 = _mm256_add_epi16(c1, _mm256_add_epi16(_mm256_maddubs_epi16(w2, qy2), _mm256_maddubs_epi16(w3, qy3)));

            __m256i v0 = _mm256_loadu_si256((const __m256i *) (x[i].qs4 + j));
            __m256i v1 = _mm256_and_si256(_mm256_srli_epi16(v0, 2), _mm256_set1_epi8(3));
            __m256i v2 = _mm256_and_si256(_mm256_srli_epi16(v0, 4), _mm256_set1_epi8(3));
            __m256i v3 = _mm256_and_si256(_mm256_srli_epi16(v0, 6), _mm256_set1_epi8(3));
            v0 = _mm256_and_si256(v0, _mm256_set1_epi8(3));
            e0 = _mm256_add_epi16(e0, _mm256_add_epi16(_mm256_maddubs_epi16(v0, qy0), _mm256_maddubs_epi16(v1, qy1)));
            e1 = _mm256_add_epi16(e1, _mm256_add_epi16(_mm256_maddubs_epi16(v2, qy2), _mm256_maddubs_epi16(v3, qy3)));
        }

        const __m256i ysum = _mm256_loadu_si256((const __m256i *) y[i].bsums);
        const __m256  d1   = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d1));
        const __m256  d2   = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d2));
        const __m256  d3   = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d3));
        const __m256  d4   = _mm256_set1_ps(y[i].d * GGML_CPU_FP16_TO_FP32(x[i].d4));

        __m256i sa = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(a0, a1), ysum), _mm256_set1_epi16(1));
        __m256i sb = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(b0, b1), ysum), _mm256_set1_epi16(1));
        __m256i sc = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(c0, c1), ysum), _mm256_set1_epi16(1));
        __m256i se = _mm256_madd_epi16(_mm256_sub_epi16(_mm256_add_epi16(e0, e1), ysum), _mm256_set1_epi16(1));

        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sa), d1), sumf);
        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sb), d2), sumf);
        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(sc), d3), sumf);
        sumf = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(se), d4), sumf);
    }

    *s = hsum_float_8(sumf);
#else
    UNUSED(x);
    UNUSED(y);
    UNUSED(nb);
    ggml_vec_dot_tq4p_q8_K_generic(n, s, bs, vx, bx, vy, by, nrc);
#endif
}
"""

_SCALAR_TQ1P = r"""void quantize_row_tq1p(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    GGML_UNUSED(x); GGML_UNUSED(vy); GGML_UNUSED(k);
    GGML_ABORT("TQ1P quantization is done in Python (sasori), not in llama.cpp");
}

void ggml_vec_dot_tq1p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQ1P == 0);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    const block_tq1p * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;
    const int nb = n / QK_TQ1P;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t su1 = 0, ysum = 0;
        for (int j = 0; j < QK_TQ1P; ++j) {
            const int byte = (j / 128) * 32 + (j % 32);
            const int bp   = (j / 32) % 4;
            const int u1   = (x[i].qs1[byte] >> (bp * 2)) & 3;
            const int yq   = y[i].qs[j];
            su1  += u1 * yq;
            ysum += yq;
        }
        const float d = y[i].d;
        sumf += d * (GGML_FP16_TO_FP32(x[i].d) * (float) (su1 - ysum));
    }
    *s = sumf;
}
"""

_SCALAR_TQ4P = r"""void quantize_row_tq4p(const float * GGML_RESTRICT x, void * GGML_RESTRICT vy, int64_t k) {
    GGML_UNUSED(x); GGML_UNUSED(vy); GGML_UNUSED(k);
    GGML_ABORT("TQ4P quantization is done in Python (sasori), not in llama.cpp");
}

void ggml_vec_dot_tq4p_q8_K_generic(int n, float * GGML_RESTRICT s, size_t bs, const void * GGML_RESTRICT vx, size_t bx, const void * GGML_RESTRICT vy, size_t by, int nrc) {
    assert(n % QK_TQ4P == 0);
    GGML_UNUSED(bs); GGML_UNUSED(bx); GGML_UNUSED(by); GGML_UNUSED(nrc);
    const block_tq4p * GGML_RESTRICT x = vx;
    const block_q8_K * GGML_RESTRICT y = vy;
    const int nb = n / QK_TQ4P;
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        int32_t su1 = 0, su2 = 0, su3 = 0, su4 = 0, ysum = 0;
        for (int j = 0; j < QK_TQ4P; ++j) {
            const int byte = (j / 128) * 32 + (j % 32);
            const int bp   = (j / 32) % 4;
            const int u1   = (x[i].qs1[byte] >> (bp * 2)) & 3;
            const int u2   = (x[i].qs2[byte] >> (bp * 2)) & 3;
            const int u3   = (x[i].qs3[byte] >> (bp * 2)) & 3;
            const int u4   = (x[i].qs4[byte] >> (bp * 2)) & 3;
            const int yq   = y[i].qs[j];
            su1  += u1 * yq;
            su2  += u2 * yq;
            su3  += u3 * yq;
            su4  += u4 * yq;
            ysum += yq;
        }
        const float d = y[i].d;
        sumf += d * (GGML_FP16_TO_FP32(x[i].d1) * (float) (su1 - ysum)
                   + GGML_FP16_TO_FP32(x[i].d2) * (float) (su2 - ysum)
                   + GGML_FP16_TO_FP32(x[i].d3) * (float) (su3 - ysum)
                   + GGML_FP16_TO_FP32(x[i].d4) * (float) (su4 - ysum));
    }
    *s = sumf;
}
"""

_DEQ_TQ1P = r"""void dequantize_row_tq1p(const block_tq1p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TQ1P == 0);
    const int64_t nb = k / QK_TQ1P;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = GGML_FP16_TO_FP32(x[i].d);
        for (int j = 0; j < QK_TQ1P; ++j) {
            const int byte = (j / 128) * 32 + (j % 32);
            const int bp   = (j / 32) % 4;
            const int t1 = ((x[i].qs1[byte] >> (bp * 2)) & 3) - 1;
            y[i*QK_TQ1P + j] = d * (float) t1;
        }
    }
}

void quantize_row_tq1p_ref(const float * GGML_RESTRICT x, block_tq1p * GGML_RESTRICT y, int64_t k) {
    (void) x; (void) y; (void) k;
    GGML_ABORT("TQ1P quantization is done in Python (sasori), not in llama.cpp");
}
size_t quantize_tq1p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void) src; (void) dst; (void) nrow; (void) n_per_row; (void) quant_weights;
    GGML_ABORT("TQ1P quantization is done in Python (sasori), not in llama.cpp");
}
"""

_DEQ_TQ4P = r"""void dequantize_row_tq4p(const block_tq4p * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k) {
    assert(k % QK_TQ4P == 0);
    const int64_t nb = k / QK_TQ4P;
    for (int64_t i = 0; i < nb; ++i) {
        const float d1 = GGML_FP16_TO_FP32(x[i].d1);
        const float d2 = GGML_FP16_TO_FP32(x[i].d2);
        const float d3 = GGML_FP16_TO_FP32(x[i].d3);
        const float d4 = GGML_FP16_TO_FP32(x[i].d4);
        for (int j = 0; j < QK_TQ4P; ++j) {
            const int byte = (j / 128) * 32 + (j % 32);
            const int bp   = (j / 32) % 4;
            const int t1 = ((x[i].qs1[byte] >> (bp * 2)) & 3) - 1;
            const int t2 = ((x[i].qs2[byte] >> (bp * 2)) & 3) - 1;
            const int t3 = ((x[i].qs3[byte] >> (bp * 2)) & 3) - 1;
            const int t4 = ((x[i].qs4[byte] >> (bp * 2)) & 3) - 1;
            y[i*QK_TQ4P + j] = d1 * (float) t1 + d2 * (float) t2 + d3 * (float) t3 + d4 * (float) t4;
        }
    }
}

void quantize_row_tq4p_ref(const float * GGML_RESTRICT x, block_tq4p * GGML_RESTRICT y, int64_t k) {
    (void) x; (void) y; (void) k;
    GGML_ABORT("TQ4P quantization is done in Python (sasori), not in llama.cpp");
}
size_t quantize_tq4p(const float * GGML_RESTRICT src, void * GGML_RESTRICT dst, int64_t nrow, int64_t n_per_row, const float * quant_weights) {
    (void) src; (void) dst; (void) nrow; (void) n_per_row; (void) quant_weights;
    GGML_ABORT("TQ4P quantization is done in Python (sasori), not in llama.cpp");
}
"""

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: gen_phase1_kg.py <llama.cpp-root>")
    raise SystemExit(main(sys.argv[1]))
