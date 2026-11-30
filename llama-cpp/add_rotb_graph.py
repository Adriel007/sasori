
from __future__ import annotations

import os
import sys

ARCH_ENUM_ENTRY = "    LLM_TENSOR_FFN_ROT_SIGNS,\n"

ARCH_NAME_ENTRY = '    { LLM_TENSOR_FFN_ROT_SIGNS, "sasori.ffn_rot.signs" },\n'

ARCH_INFO_ENTRY = "    {LLM_TENSOR_FFN_ROT_SIGNS, {LLM_TENSOR_LAYER_OUTPUT, GGML_OP_ADD}},\n"

HPARAMS_FIELDS = (
    "    // sasori rotB: online down_proj input rotation R^T x (companion). Zero/nullptr unless the GGUF\n"
    "    // carries sasori.ffn_rot.* (dense FFN-outlier models, e.g. Mistral). See add_rotb_graph.py.\n"
    "    uint32_t ffn_rot_version = 0;\n"
    "    uint32_t ffn_rot_seed    = 0;\n"
    "    struct ggml_tensor * ffn_rot_signs = nullptr;\n\n"
)

MODEL_LOADHPARAMS_BLOCK = (
    "    // sasori rotB: online down_proj rotation provenance KV (the signs tensor is created in\n"
    "    // load_tensors). Absent on non-rotB GGUFs -> version stays 0 and nothing else changes.\n"
    "    ml.get_key(\"sasori.ffn_rot.version\", hparams.ffn_rot_version, /*required=*/false);\n"
    "    ml.get_key(\"sasori.ffn_rot.seed\",    hparams.ffn_rot_seed,    /*required=*/false);\n\n"
)

MODEL_LOADTENSORS_BLOCK = (
    "        // sasori rotB: create the GLOBAL down_proj input-rotation signs companion (dim-keyed, one\n"
    "        // per dense model) if the GGUF carries it. create_tensor validates the GGUF shape against\n"
    "        // {n_ff} and throws LOUD on a mismatch; stored in hparams.ffn_rot_signs so build_ffn applies\n"
    "        // R^T x. n_ff is the down_proj in-dim (== ffn_intermediate); confirm hparams.n_ff() on b9509.\n"
    "        if (hparams.ffn_rot_version > 0) {\n"
    "            hparams.ffn_rot_signs = create_tensor(tn(LLM_TENSOR_FFN_ROT_SIGNS), {(int64_t) hparams.n_ff()}, TENSOR_NOT_REQUIRED);\n"
    "            if (hparams.ffn_rot_signs == nullptr) {\n"
    "                throw std::runtime_error(\"sasori rotB: sasori.ffn_rot.version>0 but the companion \"\n"
    "                                         \"tensor 'sasori.ffn_rot.signs' is missing (no silent skip)\");\n"
    "            }\n"
    "        }\n"
)

GRAPH_OP_BLOCK = (
    "        // sasori rotB: apply the online down_proj input rotation R^T x (GGML_OP_HADAMARD_KRON, CPU)\n"
    "        // right before the down mul. `cur` here is the post-SiLU-GLU activation (F32); the fused\n"
    "        // weight is W_down @ R, so (R^T x) @ (W_down @ R)^T == x @ W_down^T. R is reconstructed inside\n"
    "        // the kernel from `signs` + hard-coded M_r + FWHT; transpose (R^T) is hard-coded in\n"
    "        // ggml_hadamard_kron. Gated: nullptr unless the GGUF carries sasori.ffn_rot.* .\n"
    "        if (hparams.ffn_rot_signs) {\n"
    "            cur = ggml_hadamard_kron(ctx0, cur, hparams.ffn_rot_signs);\n"
    "        }\n"
)

CUDA_EARLY_RETURN = (
    "\n    if (op->op == GGML_OP_HADAMARD_KRON) {\n"
    "        return false; // sasori: CPU-only op (FWHT-Kronecker); keep its node on CPU even with -ngl>0\n"
    "    }\n"
)

def _read(root: str, rel: str) -> str:
    path = os.path.join(root, rel)
    if not os.path.isfile(path):
        sys.exit(f"[add_rotb_graph] FATAL: {rel} not found under {root} (is this a patched b9509 tree?)")
    with open(path) as f:
        return f.read()

def _write(root: str, rel: str, text: str) -> None:
    with open(os.path.join(root, rel), "w") as f:
        f.write(text)

def _fail(rel: str, what: str) -> None:
    sys.exit(f"[add_rotb_graph] FATAL: {rel}: anchor not found -> {what}\n"
             f"  the b9509 source may differ here; confirm the symbol and update the anchor (no silent "
             f"skip). See the header + INTEGRACAO-faseC2.md 'Incertezas'.")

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
        sys.exit("[add_rotb_graph] FATAL: GGML_OP_HADAMARD_KRON / ggml_hadamard_kron not found -> run "
                 "add_hadamard_kron.py on this tree FIRST (this patcher only wires the graph, not the op).")

    rel = "src/llama-arch.h"
    t = _read(root, rel)
    if "LLM_TENSOR_FFN_ROT_SIGNS" not in t:
        t = _insert_scoped_entry(t, "enum llm_tensor {", "LLM_TENSOR_FFN_GATE_INP,", ARCH_ENUM_ENTRY, rel)
        _write(root, rel, t)
        log.append(f"{rel}: enum LLM_TENSOR_FFN_ROT_SIGNS")
    else:
        log.append(f"{rel}: already patched")

    rel = "src/llama-arch.cpp"
    t = _read(root, rel)
    ch = []
    if '"sasori.ffn_rot.signs"' not in t:
        t = _insert_scoped_entry(t, "LLM_TENSOR_NAMES = {", "LLM_TENSOR_FFN_GATE_INP,", ARCH_NAME_ENTRY, rel)
        ch.append("LLM_TENSOR_NAMES")
    if "{LLM_TENSOR_FFN_ROT_SIGNS, {" not in t:
        t = _insert_scoped_entry(t, "LLM_TENSOR_INFOS = {", "{LLM_TENSOR_FFN_DOWN,", ARCH_INFO_ENTRY, rel)
        ch.append("LLM_TENSOR_INFOS")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    rel = "src/llama-hparams.h"
    t = _read(root, rel)
    if "ffn_rot_signs" not in t:
        t2, ok = _insert_after_open_brace(t, "struct llama_hparams {", "\n" + HPARAMS_FIELDS, rel)
        if not ok:
            _fail(rel, "'struct llama_hparams {'")
        _write(root, rel, t2)
        log.append(f"{rel}: ffn_rot_version/seed/signs fields")
    else:
        log.append(f"{rel}: already patched")

    rel = "src/llama-model.cpp"
    t = _read(root, rel)
    ch = []
    if "sasori.ffn_rot.version" not in t:

        
        
        t = _insert_after_line(
            t, "llama_model_base::load_hparams(llama_model_loader & ml)",
            "LLM_KV_EXPERT_USED_COUNT", "\n" + MODEL_LOADHPARAMS_BLOCK, rel)
        ch.append("load_hparams KV read")
    if "LLM_TENSOR_FFN_ROT_SIGNS" not in t:

        t = _insert_before(t, "ml.done_getting_tensors();", MODEL_LOADTENSORS_BLOCK + "\n", rel)
        ch.append("load_tensors signs create")
    if ch:
        _write(root, rel, t)
    log.append(f"{rel}: {', '.join(ch) if ch else 'already patched'}")

    rel = "src/llama-graph.cpp"
    t = _read(root, rel)
    if "ggml_hadamard_kron(ctx0, cur, hparams.ffn_rot_signs)" not in t:

        DOWN_ANCHOR = "cur = build_lora_mm(down, cur);"
        if DOWN_ANCHOR not in t:
            _fail(rel, f"the down mul {DOWN_ANCHOR!r} in build_ffn "
                       f"(try 'ggml_mul_mat(ctx0, down, cur)'; confirm the ctx var is 'ctx0')")
        t = _insert_before(t, DOWN_ANCHOR, GRAPH_OP_BLOCK, rel)
        _write(root, rel, t)
        log.append(f"{rel}: build_ffn R^T x before down mul")
    else:
        log.append(f"{rel}: already patched")

    rel = "ggml/src/ggml-cuda/ggml-cuda.cu"
    t = _read(root, rel)
    if "GGML_OP_HADAMARD_KRON" in t:
        log.append(f"{rel}: already patched")
    else:
        t2, ok = _insert_after_open_brace(
            t, "ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op)",
            CUDA_EARLY_RETURN, rel)
        if ok:
            _write(root, rel, t2)
            log.append(f"{rel}: explicit CPU-only early-return for HADAMARD_KRON")
        else:
            log.append(f"{rel}: NOTE not edited -- ggml_backend_cuda_device_supports_op signature not "
                       f"found; an UNLISTED op returns false by the switch default, so HADAMARD_KRON is "
                       f"CPU-only regardless (documented, not a silent fallback). Confirm on the pod.")

    print("[add_rotb_graph] done. rotB DENSE online down_proj rotation wired:")
    for line in log:
        print("  " + line)
    print("[add_rotb_graph] REMINDER: every C++ anchor is UNVERIFIED against this exact b9509 fork; "
          "confirm build_ffn / load_tensors / hparams reachability on the pod (INTEGRACAO-faseC2.md).")
    return 0

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: add_rotb_graph.py /path/to/llamacpp-b9509  (patched b9509 + add_hadamard_kron.py)")
    raise SystemExit(main(sys.argv[1]))
