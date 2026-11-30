
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

_PROMPT = "Question: A shop sells apples for 3 dollars each. How much do 7 apples cost? Answer:"

def _is_quant_target(name: str, mod, group: int, out_emb_ids: set) -> bool:
    import torch.nn as nn
    if not isinstance(mod, nn.Linear):
        return False
    if id(mod.weight) in out_emb_ids or name.endswith("lm_head") or name.endswith("output"):
        return False
    if "gate_inp" in name or name.endswith("_norm"):        
        return False
    return mod.in_features % group == 0

def main() -> int:
    ap = argparse.ArgumentParser(description="rotB DENSE e2e reference logits (argmax-match gate)")
    ap.add_argument("hf_dir")
    ap.add_argument("-o", "--output", default="rotb_ref.json")
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--group", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--no-r2", action="store_true", dest="no_r2")
    ap.add_argument("--prompt", default=_PROMPT)
    ap.add_argument("--rot-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    import torch
    import torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sasori.rotate import apply_hadamard_kron, fuse_rotB_
    from sasori.reconstruct import quantize_matrix_k

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[a.rot_dtype]
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    model = AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(dev).eval()

    
    
    meta = fuse_rotB_(model, seed=a.seed, r2_on=not a.no_r2, dev=next(model.parameters()).device,
                      signs=True, mr_mode="fixed", install_online_hook=False)
    inn = int(meta["down_H"]["inn"])
    sign_vec = meta["companion"]["sign_vec"]                 
    signs_sha = hashlib.sha256(sign_vec.numpy().astype("float32").tobytes()).hexdigest()[:16]
    print(f"[rotb-ref] fused rotB: inn={inn} p={meta['down_H']['p_hadamard']} r={meta['down_H']['r_factor']} "
          f"mr_mode=fixed signs_sha={signs_sha}", file=sys.stderr, flush=True)

    
    out_emb_ids = set()
    oe = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if oe is not None and hasattr(oe, "weight"):
        out_emb_ids.add(id(oe.weight))
    n_q = 0
    with torch.no_grad():
        for name, mod in model.named_modules():
            if _is_quant_target(name, mod, a.group, out_emb_ids):
                W = mod.weight.data
                Wh = quantize_matrix_k(W.float(), a.K, group=a.group).dequantize(W.dtype)
                mod.weight.data.copy_(Wh.to(W.dtype))
                n_q += 1
    print(f"[rotb-ref] fake-quantized {n_q} target linears (K={a.K} g={a.group}, data-free)",
          file=sys.stderr, flush=True)

    
    handles = []

    def mk_hook():
        def hook(_m, args):
            x = args[0]
            xr = apply_hadamard_kron(x.float(), inn, seed=a.seed, transpose=True).to(x.dtype)
            return (xr,) + tuple(args[1:])
        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and mod.in_features == inn and name.endswith("down_proj"):
            handles.append(mod.register_forward_pre_hook(mk_hook()))
    if not handles:
        raise SystemExit(f"[rotb-ref] no down_proj with in_features=={inn} found — check the HF layout")
    print(f"[rotb-ref] installed online R^T x hook on {len(handles)} down_proj", file=sys.stderr, flush=True)

    ids = tok(a.prompt, return_tensors="pt").input_ids.to(dev)
    with torch.no_grad():
        logits = model(ids).logits.float().detach()[0]       
    for h in handles:
        h.remove()

    T = logits.shape[0]
    argmax = logits.argmax(-1).tolist()                      
    final = logits[-1]
    tv, ti = torch.topk(final, k=min(a.topk, final.shape[0]))
    out = {
        "_meta": {"hf_dir": a.hf_dir, "K": a.K, "group": a.group, "seed": a.seed, "no_r2": bool(a.no_r2),
                  "rot_dtype": a.rot_dtype, "device": str(dev), "prompt": a.prompt,
                  "inn": inn, "p_hadamard": int(meta["down_H"]["p_hadamard"]),
                  "r_factor": int(meta["down_H"]["r_factor"]), "mr_mode": "fixed",
                  "signs_sha16": signs_sha, "n_quantized_linears": n_q, "n_positions": int(T),
                  "online": "apply_hadamard_kron(a, inn, seed, transpose=True) == R^T a (kernel-mirroring)",
                  "note": ("compare GGUF (convert_direct --rotb + add_rotb_graph.py) argmax token-for-token "
                           "vs 'argmax'; KL(gguf||final_topk) ~ 0. Mismatch => wrong online R^T x or signs.")},
        "input_ids": ids[0].tolist(),
        "argmax": argmax,
        "final_topk": {"ids": ti.tolist(), "logits": [round(v, 6) for v in tv.tolist()]},
    }
    with open(a.output, "w") as f:
        json.dump(out, f, indent=1)
    print(f"[rotb-ref] wrote {a.output}: {T} positions, final argmax={argmax[-1]}, "
          f"top1={ti[0].item()} ({tv[0].item():.4f})", file=sys.stderr, flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
