#!/usr/bin/env python3
"""sasori kernel: add the online GGML_OP_HADAMARD_KRON op to an ALREADY-patched llama.cpp@b9509 tree.

Applies the FWHT-online rotation R^T x (fold-local input-side deploy of the MoE finding R10) as a NEW
ggml op, exactly per `results/runpod-runs/moe-deploy/FASE1-design.md` §2.1. It edits, in place, a tree
that already carries `tq-llamacpp-b9509.patch`:

    python3 add_hadamard_kron.py /path/to/llamacpp-b9509

What it inserts (idempotent; each edit is guarded and re-running is a no-op):
  ggml/include/ggml.h        : GGML_OP_HADAMARD_KRON enum entry (before GGML_OP_COUNT) + public prototype.
  ggml/src/ggml.c            : constructor ggml_hadamard_kron + GGML_OP_NAME/GGML_OP_SYMBOL entries
                               + bump of both `static_assert(GGML_OP_COUNT == N)` to N+1.
  ggml/src/ggml-cpu/ops.h    : declaration of ggml_compute_forward_hadamard_kron_f32.
  ggml/src/ggml-cpu/ops.cpp  : the kernel + the fixed 3x3/7x7 constants (HK_M3/HK_M7).
  ggml/src/ggml-cpu/ggml-cpu.c : dispatch case in ggml_compute_forward + n_tasks case in ggml_get_n_tasks.

The kernel MIRRORS sasori.rotate.apply_hadamard_kron (the numerical oracle of the bit-exact test
sasori/llama-cpp/test_hadkron.c). inn = p*r, p = largest power of two dividing inn, r in {1,3,7}
(2048->r1 gate/up, 768=256*3->r3 Qwen3 down, 14336=2048*7->r7 Mistral FFN). signs are read from a
model tensor (F32), NOT recomputed (the seeded Philox diagonal is written to the GGUF by the writer).

STRUCTURE NOTE (b9509): the design text (§2.1) puts "dispatch + n_tasks" under ggml.c, but in b9509 the
CPU dispatch `ggml_compute_forward` and `ggml_get_n_tasks` live in ggml/src/ggml-cpu/ggml-cpu.c (ggml.c
holds only the op metadata arrays + the graph-side constructor). This patcher follows the real b9509
layout. If any anchor is missing it FAILS LOUD with the file + anchor (no silent skip) so the exact
b9509 symbol can be confirmed on the pod. This patcher does NOT wire build_moe_ffn (design §2.2) — that
graph edit + the KV/sign-tensor load is a separate step; here we only add the op itself.
"""
from __future__ import annotations

import math
import os
import re
import sys


# --------------------------------------------------------------------------- #
#  Fixed real-DFT r x r factors (bit-match sasori.rotate._real_ortho3/_7).     #
#  Same DC + cos/sin construction; stdlib math only (no torch/numpy needed).   #
# --------------------------------------------------------------------------- #
def _real_ortho_rows(n: int) -> list[list[float]]:
    dc, amp = 1.0 / math.sqrt(n), math.sqrt(2.0 / n)
    rows = []
    for j in range(n):
        row = [dc]
        for k in range(1, n // 2 + 1):
            ang = 2.0 * math.pi * k * j / n
            row += [amp * math.cos(ang), amp * math.sin(ang)]
        rows.append(row)
    return rows


def _c_matrix(name: str, n: int) -> str:
    rows = _real_ortho_rows(n)
    body = "\n".join("    { " + ", ".join(f"{v:+.17e}f" for v in row) + " }," for row in rows)
    return f"static const float {name}[{n}][{n}] = {{\n{body}\n}};"


# --------------------------------------------------------------------------- #
#  C source snippets.                                                          #
# --------------------------------------------------------------------------- #
GGML_H_PROTOTYPE = (
    "    // sasori: online structured Hadamard-Kronecker rotation R^T x (deployable non-pow2 fast\n"
    "    // transform, FASE1 §2.1). `a` = F32 activation [inn, ...]; `signs` = F32 [inn] diagonal +-1.\n"
    "    GGML_API struct ggml_tensor * ggml_hadamard_kron(\n"
    "            struct ggml_context * ctx,\n"
    "            struct ggml_tensor  * a,\n"
    "            struct ggml_tensor  * signs);\n\n"
)

GGML_C_CONSTRUCTOR = """// ggml_hadamard_kron (sasori: online FWHT-Kronecker rotation R^T x, FASE1 §2.1)

struct ggml_tensor * ggml_hadamard_kron(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * signs) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(signs->ne[0] == a->ne[0]);

    // factor inn = p * r, p = largest power of two dividing inn; r must be a deployable order.
    const int64_t inn = a->ne[0];
    int64_t p = 1;
    while (inn % (p * 2) == 0) {
        p *= 2;
    }
    const int64_t r = inn / p;
    GGML_ASSERT(r == 1 || r == 3 || r == 7); // supported non-pow2 factors (2048->1, 768->3, 14336->7)

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    int32_t op_params[2];
    const float inv_sqrt_p = 1.0f / sqrtf((float) p);
    memcpy(&op_params[0], &inv_sqrt_p, sizeof(float));
    op_params[1] = 1; // transpose: apply R^T (the online inference direction; R^T x = Q(WR) counterpart)
    ggml_set_op_params(result, op_params, sizeof(op_params));

    result->op     = GGML_OP_HADAMARD_KRON;
    result->src[0] = a;
    result->src[1] = signs;

    return result;
}

"""

OPS_H_DECL = (
    "// sasori: online structured Hadamard-Kronecker rotation (FASE1 §2.1)\n"
    "void ggml_compute_forward_hadamard_kron_f32(const struct ggml_compute_params * params, struct ggml_tensor * dst);\n\n"
)

OPS_CPP_KERNEL = """// sasori GGML_OP_HADAMARD_KRON: online structured orthonormal rotation, applied per token (FASE1 §2.1).
// Mirrors sasori.rotate.apply_hadamard_kron (the oracle of test_hadkron.c). inn = p*r, p = largest power
// of two dividing inn, r in {1,3,7}; R = (H_p (x) M_r) @ diag(signs). Per column (op_params[1] = transpose):
//   transpose (R^T x, the inference direction): FWHT-p (stride r) /sqrt(p) -> * M_r  -> * signs  (signs LAST)
//   forward   (R x):                             * signs (FIRST) -> FWHT-p (stride r) /sqrt(p) -> * M_r^T
// M_1 = [1] (r=1 no-op), M_3/M_7 = the fixed real-DFT bases (== sasori.rotate._real_ortho3/_7). signs are
// read from a model tensor (F32), never recomputed. NOTE: the design prose "(se transpose, sinais ANTES)"
// is inverted vs the oracle; the ORACLE wins (signs FIRST is the forward branch), else test_hadkron fails.
__HK_M3__
__HK_M7__

// radix-2 Walsh-Hadamard (Sylvester natural order, UNNORMALIZED) in place over p elements, stride `str`.
static inline void ggml_hk_fwht_stride(float * y, int64_t p, int64_t str) {
    for (int64_t len = 1; len < p; len <<= 1) {
        for (int64_t i = 0; i < p; i += (len << 1)) {
            for (int64_t j = i; j < i + len; ++j) {
                const float a = y[(j)       * str];
                const float b = y[(j + len) * str];
                y[(j)       * str] = a + b;
                y[(j + len) * str] = a - b;
            }
        }
    }
}

void ggml_compute_forward_hadamard_kron_f32(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0]; // activation [inn, ...]
    const struct ggml_tensor * src1 = dst->src[1]; // signs [inn], +-1

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32); // I8-packed signs are a follow-on; F32 here (writer stores F32)
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int64_t inn = src0->ne[0];
    GGML_ASSERT(src1->ne[0] == inn);

    // factor inn = p * r, p = largest power of two dividing inn.
    int64_t p = 1;
    while (inn % (p * 2) == 0) {
        p *= 2;
    }
    const int64_t r = inn / p;
    GGML_ASSERT((p & (p - 1)) == 0);          // p is a power of two
    GGML_ASSERT(r == 1 || r == 3 || r == 7);  // supported deployable orders (assert LOUD, no dense fallback)

    float inv_sqrt_p;
    memcpy(&inv_sqrt_p, &dst->op_params[0], sizeof(float));
    const int32_t transpose = dst->op_params[1];

    const float * signs = (const float *) src1->data;
    const float * M = (r == 3) ? &HK_M3[0][0] : (r == 7) ? &HK_M7[0][0] : NULL;

    const int64_t nrows = ggml_nrows(src0);   // ne1*ne2*ne3 token/expert columns
    const int ith = params->ith;
    const int nth = params->nth;

    for (int64_t row = ith; row < nrows; row += nth) {
        // contiguous F32 => row `row` starts at float offset row*inn.
        const float * x = (const float *) src0->data + row * inn;
        float       * y = (float *)       dst->data  + row * inn;

        if (transpose) {
            // R^T x: copy (no signs) -> FWHT-p -> M_r -> * inv_sqrt_p * signs (signs LAST)
            for (int64_t i = 0; i < inn; ++i) {
                y[i] = x[i];
            }
            for (int64_t rr = 0; rr < r; ++rr) {
                ggml_hk_fwht_stride(y + rr, p, r);
            }
            if (r == 1) {
                for (int64_t pp = 0; pp < p; ++pp) {
                    y[pp] = y[pp] * inv_sqrt_p * signs[pp];
                }
            } else {
                float buf[8];
                for (int64_t pp = 0; pp < p; ++pp) {
                    float * blk = y + pp * r;
                    for (int64_t rr = 0; rr < r; ++rr) {
                        buf[rr] = blk[rr];
                    }
                    for (int64_t cc = 0; cc < r; ++cc) {
                        float acc = 0.0f;
                        for (int64_t rr = 0; rr < r; ++rr) {
                            acc += buf[rr] * M[rr * r + cc]; // M_r (columns of the real-DFT basis)
                        }
                        blk[cc] = acc * inv_sqrt_p * signs[pp * r + cc];
                    }
                }
            }
        } else {
            // R x: * signs (FIRST) -> FWHT-p -> M_r^T -> * inv_sqrt_p
            for (int64_t i = 0; i < inn; ++i) {
                y[i] = x[i] * signs[i];
            }
            for (int64_t rr = 0; rr < r; ++rr) {
                ggml_hk_fwht_stride(y + rr, p, r);
            }
            if (r == 1) {
                for (int64_t pp = 0; pp < p; ++pp) {
                    y[pp] = y[pp] * inv_sqrt_p;
                }
            } else {
                float buf[8];
                for (int64_t pp = 0; pp < p; ++pp) {
                    float * blk = y + pp * r;
                    for (int64_t rr = 0; rr < r; ++rr) {
                        buf[rr] = blk[rr];
                    }
                    for (int64_t cc = 0; cc < r; ++cc) {
                        float acc = 0.0f;
                        for (int64_t rr = 0; rr < r; ++rr) {
                            acc += buf[rr] * M[cc * r + rr]; // M_r^T
                        }
                        blk[cc] = acc * inv_sqrt_p;
                    }
                }
            }
        }
    }
}

"""

DISPATCH_CASE = (
    "        case GGML_OP_HADAMARD_KRON: /* sasori */\n"
    "            {\n"
    "                ggml_compute_forward_hadamard_kron_f32(params, tensor);\n"
    "            } break;\n"
)

NTASKS_CASE = (
    "        case GGML_OP_HADAMARD_KRON: /* sasori */\n"
    "            {\n"
    "                n_tasks = n_threads;\n"
    "            } break;\n"
)


# --------------------------------------------------------------------------- #
#  Edit helpers (fail LOUD; idempotent).                                       #
# --------------------------------------------------------------------------- #
def _read(root: str, rel: str) -> str:
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        sys.exit(f"[add_hadamard_kron] FATAL: {rel} not found under {root} (is this a patched b9509 tree?)")
    with open(path) as f:
        return f.read()


def _write(root: str, rel: str, text: str) -> None:
    with open(os.path.join(root, rel), "w") as f:
        f.write(text)


def _fail(rel: str, what: str) -> None:
    sys.exit(f"[add_hadamard_kron] FATAL: {rel}: anchor not found -> {what}\n"
             f"  the b9509 source may differ here; confirm the symbol and update the anchor (no silent skip).")


def _insert_before(text: str, anchor: str, block: str, rel: str) -> str:
    if anchor not in text:
        _fail(rel, f"expected literal {anchor!r}")
    if text.count(anchor) != 1:
        _fail(rel, f"literal {anchor!r} found {text.count(anchor)}x (expected 1); ambiguous")
    return text.replace(anchor, block + anchor, 1)


def _insert_first_case(text: str, from_marker: str | None, switch_expr: str, case_block: str, rel: str) -> str:
    start = 0
    if from_marker is not None:
        start = text.find(from_marker)
        if start < 0:
            _fail(rel, f"function marker {from_marker!r}")
    sw = text.find(switch_expr, start)
    if sw < 0:
        _fail(rel, f"{switch_expr!r} after {from_marker!r}")
    nl = text.find("\n", sw)
    if nl < 0:
        _fail(rel, f"newline after {switch_expr!r}")
    return text[:nl + 1] + case_block + text[nl + 1:]


def _append_array_entry(text: str, decl: str, entry: str, rel: str) -> str:
    i = text.find(decl)
    if i < 0:
        _fail(rel, f"array decl {decl!r}")
    j = text.find("};", i)
    if j < 0:
        _fail(rel, f"closing '}};' of array {decl!r}")
    return text[:j] + entry + "\n" + text[j:]


# --------------------------------------------------------------------------- #
def main(root: str) -> int:
    log: list[str] = []

    # 1. ggml/include/ggml.h -- enum entry (before GGML_OP_COUNT) + public prototype.
    rel = "ggml/include/ggml.h"
    t = _read(root, rel)
    ch = []
    if "GGML_OP_HADAMARD_KRON" not in t:
        m = re.search(r"\n([ \t]*)GGML_OP_COUNT,\n", t)
        if not m:
            _fail(rel, "'GGML_OP_COUNT,' in the ggml_op enum")
        indent = m.group(1)
        t = t[:m.start()] + f"\n{indent}GGML_OP_HADAMARD_KRON,\n{indent}GGML_OP_COUNT,\n" + t[m.end():]
        ch.append("enum GGML_OP_HADAMARD_KRON")
    if "ggml_hadamard_kron" not in t:
        t = _insert_before(t, "    GGML_API struct ggml_tensor * ggml_mul_mat_id(", GGML_H_PROTOTYPE, rel)
        ch.append("prototype ggml_hadamard_kron")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    # 2. ggml/src/ggml.c -- constructor + GGML_OP_NAME/SYMBOL + static_assert bump.
    rel = "ggml/src/ggml.c"
    t = _read(root, rel)
    ch = []
    if "ggml_hadamard_kron" not in t:
        t = _insert_before(t, "struct ggml_tensor * ggml_mul_mat_id(", GGML_C_CONSTRUCTOR, rel)
        ch.append("constructor")
    if '"HADAMARD_KRON"' not in t:
        t = _append_array_entry(t, "GGML_OP_NAME[GGML_OP_COUNT] = {", '    "HADAMARD_KRON",', rel)
        t = _append_array_entry(t, "GGML_OP_SYMBOL[GGML_OP_COUNT] = {", '    "hadamard_kron",', rel)
        m = re.search(r"GGML_OP_COUNT == (\d+)", t)
        if not m:
            _fail(rel, "static_assert(GGML_OP_COUNT == N ...)")
        n = int(m.group(1))
        t, c1 = re.subn(rf"GGML_OP_COUNT == {n}\b", f"GGML_OP_COUNT == {n + 1}", t)
        t, c2 = re.subn(rf"GGML_OP_COUNT != {n}\b", f"GGML_OP_COUNT != {n + 1}", t)
        ch.append(f"GGML_OP_NAME/SYMBOL + static_assert {n}->{n + 1} ({c1} assert, {c2} msg)")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    # 3. ggml/src/ggml-cpu/ops.h -- declaration.
    rel = "ggml/src/ggml-cpu/ops.h"
    t = _read(root, rel)
    if "ggml_compute_forward_hadamard_kron_f32" not in t:
        t = _insert_before(t, "void ggml_compute_forward_dup(", OPS_H_DECL, rel)
        _write(root, rel, t)
        log.append(f"{rel}: declaration")
    else:
        log.append(f"{rel}: already patched")

    # 4. ggml/src/ggml-cpu/ops.cpp -- kernel + fixed r x r constants.
    rel = "ggml/src/ggml-cpu/ops.cpp"
    t = _read(root, rel)
    if "ggml_compute_forward_hadamard_kron_f32" not in t:
        kernel = OPS_CPP_KERNEL.replace("__HK_M3__", _c_matrix("HK_M3", 3)).replace("__HK_M7__", _c_matrix("HK_M7", 7))
        t = _insert_before(t, "void ggml_compute_forward_dup(", kernel, rel)
        _write(root, rel, t)
        log.append(f"{rel}: kernel + HK_M3/HK_M7 constants")
    else:
        log.append(f"{rel}: already patched")

    # 5. ggml/src/ggml-cpu/ggml-cpu.c -- dispatch case + n_tasks case.
    rel = "ggml/src/ggml-cpu/ggml-cpu.c"
    t = _read(root, rel)
    ch = []
    if "ggml_compute_forward_hadamard_kron_f32(params, tensor)" not in t:
        t = _insert_first_case(t, "ggml_compute_forward(struct ggml_compute_params",
                               "switch (tensor->op) {", DISPATCH_CASE, rel)
        ch.append("dispatch case")
    if NTASKS_CASE not in t:
        t = _insert_first_case(t, "ggml_get_n_tasks(", "switch (node->op) {", NTASKS_CASE, rel)
        ch.append("n_tasks case")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    print("[add_hadamard_kron] done. GGML_OP_HADAMARD_KRON added:")
    for line in log:
        print("  " + line)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: add_hadamard_kron.py /path/to/llamacpp-b9509  (an ALREADY-patched b9509 tree)")
    raise SystemExit(main(sys.argv[1]))
