
from __future__ import annotations

import os
import sys

ARCH_ENUM_ENTRY = (
    "    LLM_TENSOR_MOE_ROT_SIGNS_IN,\n"
    "    LLM_TENSOR_MOE_ROT_SIGNS_MID,\n"
)

ARCH_NAME_ENTRY = (
    '    { LLM_TENSOR_MOE_ROT_SIGNS_IN,  "sasori.moe_rot.signs_in"  },\n'
    '    { LLM_TENSOR_MOE_ROT_SIGNS_MID, "sasori.moe_rot.signs_mid" },\n'
)

ARCH_INFO_ENTRY = (
    "    {LLM_TENSOR_MOE_ROT_SIGNS_IN,  {LLM_TENSOR_LAYER_OUTPUT, GGML_OP_ADD}},\n"
    "    {LLM_TENSOR_MOE_ROT_SIGNS_MID, {LLM_TENSOR_LAYER_OUTPUT, GGML_OP_ADD}},\n"
)

HPARAMS_FIELDS = (
    "    // sasori moe_rot: online MoE-expert rotation R^T x (companion). Two dim-keyed sign diagonals:\n"
    "    // signs_in (n_embd, gate/up expert input) + signs_mid (n_ff_exp, down/post-activation input).\n"
    "    // Zero/nullptr unless the GGUF carries sasori.moe_rot.* . See add_moe_rot_graph.py.\n"
    "    uint32_t moe_rot_version = 0;\n"
    "    uint32_t moe_rot_seed    = 0;\n"
    "    struct ggml_tensor * moe_rot_signs_in  = nullptr;\n"
    "    struct ggml_tensor * moe_rot_signs_mid = nullptr;\n\n"
)

MODEL_LOADHPARAMS_BLOCK = (
    "    // sasori moe_rot: online MoE rotation provenance KV (the 2 sign tensors are created in\n"
    "    // load_tensors). Absent on non-moe_rot GGUFs -> version stays 0 and nothing else changes.\n"
    "    ml.get_key(\"sasori.moe_rot.version\", hparams.moe_rot_version, /*required=*/false);\n"
    "    ml.get_key(\"sasori.moe_rot.seed\",    hparams.moe_rot_seed,    /*required=*/false);\n\n"
)

MODEL_LOADTENSORS_BLOCK = (
    "        // sasori moe_rot: create the 2 GLOBAL MoE rotation sign companions (dim-keyed, one pair per\n"
    "        // model) if the GGUF carries them. The sign-vector LENGTHS come from the writer's own KV\n"
    "        // 'sasori.moe_rot.dim_in' (gate/up expert input) and 'dim_mid' (down/post-activation input) --\n"
    "        // NOT from hparams.n_embd/n_ff_exp: n_ff_exp is 0 on some MoE archs (measured on OLMoE), which\n"
    "        // made create_tensor expect shape 0 and abort. The KV dims are the exact dims the writer built\n"
    "        // the signs for -> arch-independent. create_tensor validates the GGUF shape and throws LOUD on a\n"
    "        // mismatch; stored in hparams so build_moe_ffn applies R^T.\n"
    "        if (hparams.moe_rot_version > 0) {\n"
    "            uint32_t moe_rot_dim_in = 0, moe_rot_dim_mid = 0;\n"
    "            ml.get_key(\"sasori.moe_rot.dim_in\",  moe_rot_dim_in,  /*required=*/false);\n"
    "            ml.get_key(\"sasori.moe_rot.dim_mid\", moe_rot_dim_mid, /*required=*/false);\n"
    "            hparams.moe_rot_signs_in  = create_tensor(tn(LLM_TENSOR_MOE_ROT_SIGNS_IN),  {(int64_t) moe_rot_dim_in},  TENSOR_NOT_REQUIRED);\n"
    "            hparams.moe_rot_signs_mid = create_tensor(tn(LLM_TENSOR_MOE_ROT_SIGNS_MID), {(int64_t) moe_rot_dim_mid}, TENSOR_NOT_REQUIRED);\n"
    "            if (hparams.moe_rot_signs_in == nullptr || hparams.moe_rot_signs_mid == nullptr) {\n"
    "                throw std::runtime_error(\"sasori moe_rot: sasori.moe_rot.version>0 but a companion \"\n"
    "                                         \"tensor ('sasori.moe_rot.signs_in' / 'sasori.moe_rot.signs_mid') \"\n"
    "                                         \"is missing (no silent skip)\");\n"
    "            }\n"
    "        }\n"
)

GRAPH_INPUT_BLOCK = (
    "        // sasori moe_rot: rotate the EXPERT-BRANCH INPUT R^T x (signs_in, dim n_embd) ONCE, right after\n"
    "        // the router. The router mul build_lora_mm(gate_inp, cur) ABOVE already consumed the ORIGINAL\n"
    "        // cur, so the gate stays exact by construction (input-side); everything downstream that reads\n"
    "        // `cur` -- the reshape, the weight_before_ffn scale, and BOTH the fused gate_up OR the separate\n"
    "        // gate/up expert muls -- sees the rotated activation. `cur` is rebound to a SEPARATE dup'd node\n"
    "        // (ggml_hadamard_kron never writes in place; the router's original node is preserved). The op is\n"
    "        // CPU-only => eval -ngl 0. Gated on the pointer (non-null iff version>0) -> plain GGUF unchanged.\n"
    "        if (hparams.moe_rot_signs_in) {\n"
    "            cur = ggml_hadamard_kron(ctx0, cur, hparams.moe_rot_signs_in);\n"
    "        }\n"
)

GRAPH_MID_BLOCK = (
    "        // sasori moe_rot: rotate the DOWN-proj INPUT R^T par (signs_mid, dim n_ff_exp) right before the\n"
    "        // down expert mul. `cur` here is the post-activation SiLU/swiglu product (== the design's\n"
    "        // `par`); rebound to a SEPARATE dup'd node. The fused weight is Q(W_down @ R_mid), so\n"
    "        // (R_mid^T par) @ (W_down @ R_mid)^T == par @ W_down^T. Gated on the pointer -> plain GGUF stays\n"
    "        // byte-identical. ggml_mul_mat_id/build_lora_mm_id itself is UNCHANGED (F32 in, q8_K inside).\n"
    "        if (hparams.moe_rot_signs_mid) {\n"
    "            cur = ggml_hadamard_kron(ctx0, cur, hparams.moe_rot_signs_mid);\n"
    "        }\n"
)

def _read(root: str, rel: str) -> str:
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        sys.exit(f"[add_moe_rot_graph] FATAL: {rel} not found under {root} (is this a patched b9509 tree?)")
    with open(path) as f:
        return f.read()

def _write(root: str, rel: str, text: str) -> None:
    with open(os.path.join(root, rel), "w") as f:
        f.write(text)

def _fail(rel: str, what: str) -> None:
    sys.exit(f"[add_moe_rot_graph] FATAL: {rel}: anchor not found -> {what}\n"
             f"  the b9509 source may differ here; confirm the symbol and update the anchor (no silent "
             f"skip). See the header (# UNVERIFIED@b9509 sites) + docs/plans/moe-writer-e2e.md §3.4.")

def _insert_before(text: str, anchor: str, block: str, rel: str) -> str:
    if anchor not in text:
        _fail(rel, f"expected literal {anchor!r}")
    if text.count(anchor) != 1:
        _fail(rel, f"literal {anchor!r} found {text.count(anchor)}x (expected 1); ambiguous")
    return text.replace(anchor, block + anchor, 1)

def _insert_scoped_entry(text: str, scope_marker: str, key_substr: str, entry: str, rel: str) -> str:
    s = text.find(scope_marker)
    if s < 0:
        _fail(rel, f"scope marker {scope_marker!r}")
    k = text.find(key_substr, s)
    if k < 0:
        _fail(rel, f"{key_substr!r} after {scope_marker!r}")
    line_start = text.rfind("\n", s, k) + 1
    return text[:line_start] + entry + text[line_start:]

def _insert_after_line(text: str, scope_marker: str, key_substr: str, block: str, rel: str) -> str:
    s = text.find(scope_marker)
    if s < 0:
        _fail(rel, f"scope marker {scope_marker!r}")
    k = text.find(key_substr, s)
    if k < 0:
        _fail(rel, f"{key_substr!r} after {scope_marker!r}")
    eol = text.find("\n", k)
    if eol < 0:
        _fail(rel, f"newline after {key_substr!r}")
    return text[:eol + 1] + block + text[eol + 1:]

def _insert_after_open_brace(text: str, sig: str, block: str, rel: str) -> tuple[str, bool]:
    s = text.find(sig)
    if s < 0:
        return text, False
    b = text.find("{", s)
    if b < 0:
        return text, False
    return text[:b + 1] + block + text[b + 1:], True

def main(root: str) -> int:
    log: list[str] = []

    ggml_c = _read(root, "ggml/src/ggml.c")
    ggml_h = _read(root, "ggml/include/ggml.h")
    if "ggml_hadamard_kron" not in ggml_c or "GGML_OP_HADAMARD_KRON" not in ggml_h:
        sys.exit("[add_moe_rot_graph] FATAL: GGML_OP_HADAMARD_KRON / ggml_hadamard_kron not found -> run "
                 "add_hadamard_kron.py on this tree FIRST (this patcher only wires the MoE graph, not the op).")

    rel = "src/llama-arch.h"
    t = _read(root, rel)
    if "LLM_TENSOR_MOE_ROT_SIGNS_IN" not in t:
        t = _insert_scoped_entry(t, "enum llm_tensor {", "LLM_TENSOR_FFN_GATE_INP,", ARCH_ENUM_ENTRY, rel)
        _write(root, rel, t)
        log.append(f"{rel}: enum LLM_TENSOR_MOE_ROT_SIGNS_IN/_MID")
    else:
        log.append(f"{rel}: already patched")

    rel = "src/llama-arch.cpp"
    t = _read(root, rel)
    ch = []
    if '"sasori.moe_rot.signs_in"' not in t:
        t = _insert_scoped_entry(t, "LLM_TENSOR_NAMES = {", "LLM_TENSOR_FFN_GATE_INP,", ARCH_NAME_ENTRY, rel)
        ch.append("LLM_TENSOR_NAMES")

    if "{LLM_TENSOR_MOE_ROT_SIGNS_IN," not in t:
        t = _insert_scoped_entry(t, "LLM_TENSOR_INFOS = {", "{LLM_TENSOR_FFN_DOWN,", ARCH_INFO_ENTRY, rel)
        ch.append("LLM_TENSOR_INFOS")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    rel = "src/llama-hparams.h"
    t = _read(root, rel)
    if "moe_rot_signs_in" not in t:
        t2, ok = _insert_after_open_brace(t, "struct llama_hparams {", "\n" + HPARAMS_FIELDS, rel)
        if not ok:
            _fail(rel, "'struct llama_hparams {'")
        _write(root, rel, t2)
        log.append(f"{rel}: moe_rot_version/seed/signs_in/signs_mid fields")
    else:
        log.append(f"{rel}: already patched")

    rel = "src/llama-model.cpp"
    t = _read(root, rel)
    ch = []
    if "sasori.moe_rot.version" not in t:

        
        t = _insert_after_line(
            t, "llama_model_base::load_hparams(llama_model_loader & ml)",
            "LLM_KV_EXPERT_USED_COUNT", "\n" + MODEL_LOADHPARAMS_BLOCK, rel)  
        ch.append("load_hparams KV read")
    if "LLM_TENSOR_MOE_ROT_SIGNS_IN" not in t:

        t = _insert_before(t, "ml.done_getting_tensors();", MODEL_LOADTENSORS_BLOCK + "\n", rel)
        ch.append("load_tensors signs_in/signs_mid create")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    rel = "src/llama-graph.cpp"
    t = _read(root, rel)
    ch = []

    if "ggml_hadamard_kron(ctx0, cur, hparams.moe_rot_signs_in)" not in t:
        t = _insert_after_line(t, "build_moe_ffn", '"ffn_moe_logits"', GRAPH_INPUT_BLOCK, rel)
        ch.append("build_moe_ffn R^T x on gate/up input (after ffn_moe_logits)")

    
    if "ggml_hadamard_kron(ctx0, cur, hparams.moe_rot_signs_mid)" not in t:
        DOWN_ANCHOR = "build_lora_mm_id(down_exps,"
        if DOWN_ANCHOR not in t:
            _fail(rel, f"the down expert mul {DOWN_ANCHOR!r} in build_moe_ffn "
                       f"(try 'ggml_mul_mat_id(ctx0, down_exps'; confirm the input var is 'cur' and ctx 'ctx0')")
        t = _insert_scoped_entry(t, "build_moe_ffn", DOWN_ANCHOR, GRAPH_MID_BLOCK, rel)
        ch.append("build_moe_ffn R^T par on down input (before down_exps mul)")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    
    log.append("ggml/src/ggml-cuda: UNALTERED (HADAMARD_KRON stays CPU-only; MoE eval runs -ngl 0)")

    print("[add_moe_rot_graph] done. MoE online expert rotation wired (2 rotations):")
    for line in log:
        print("  " + line)
    print("[add_moe_rot_graph] REMINDER: every src/llama-graph.cpp build_moe_ffn anchor + hparams.n_ff_exp/"
          "n_embd (fields, no parens) are UNVERIFIED against this exact b9509 fork; confirm build_moe_ffn / "
          "load_tensors / hparams reachability + a plain-GGUF byte-identical regression on the pod.")
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: add_moe_rot_graph.py /path/to/llamacpp-b9509  "
                 "(patched b9509 + add_hadamard_kron.py, applied AFTER it)")
    raise SystemExit(main(sys.argv[1]))
