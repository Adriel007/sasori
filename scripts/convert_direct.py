
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_provenance import BACKEND_GGUF, dump_bench  

EF_MAP_MIN_DEFAULT = 0.90   
_H_GPU_FRACTION = 0.65      
_H_AUTO_MAX_CHUNKS = 4      

_RG_DOWN = r"^blk\.(\d+)\.ffn_down\.weight$"
_RG_ROWS = r"^blk\.(\d+)\.ffn_(?:gate|up)\.weight$"

def _mlp_regroup_perms(H_by_gguf, device: str) -> dict[int, "object"]:
    import re

    import torch

    perms = {}
    for gguf_name, Hmat in H_by_gguf.items():
        m = re.match(_RG_DOWN, gguf_name)
        if m is None:
            continue
        d = torch.diagonal(Hmat).to(device=device, dtype=torch.float32)
        perms[int(m.group(1))] = torch.argsort(d, descending=True)
    return perms

class _OrderedCPUWork:

    def __init__(self, workers: int):
        if workers < 1:
            raise ValueError("workers must be >= 1")
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sasori-quant")
        self._items: list[tuple[bool, object]] = []

    def submit(self, fn, /, *args, **kwargs) -> None:
        self._items.append((True, self._executor.submit(fn, *args, **kwargs)))

    def value(self, value) -> None:
        self._items.append((False, value))

    def __len__(self) -> int:
        return len(self._items)

    def pop_next(self):
        is_future, item = self._items.pop(0)
        return item.result() if is_future else item

    def drain(self):
        try:
            for is_future, item in self._items:
                yield item.result() if is_future else item
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)

def _hprop_quantize_layers(
    cal_model, tok, corpus, ncalib: int, K: int, group: int, niter: int, dev: str,
    map_tensor_name, collect_H, quantize_matrix_k,
    regroup_mlp: bool = False,
):
    import re

    import torch

    module_by_name = dict(cal_model.named_modules())
    layer_ids = sorted({int(m.group(1)) for name in module_by_name
                        if (m := re.search(r"(?:^|\.)layers\.(\d+)\.", name))})
    if not layer_ids:
        raise SystemExit("--hprop needs a transformer `*.layers.<N>.*` module layout")

    Hs, H_by_gguf, kp_by_gguf = {}, {}, {}
    regroup_stats = {"down": 0, "rows": 0}
    for li in layer_ids:
        marker = f"layers.{li}."
        prefix = next(name[:name.find(marker) + len(marker)]
                      for name in module_by_name if marker in name)
        layer_H = collect_H(cal_model, tok, corpus, ncalib, name_prefix=prefix)
        if not layer_H:
            raise SystemExit(f"--hprop collected no linears for layer {li} ({prefix!r})")

        layer_perm = None
        if regroup_mlp:
            for hf_name, Hmat in layer_H.items():
                if re.search(r'\.(?:mlp\.)?down_proj$', hf_name):
                    d = torch.diagonal(Hmat).to(device=dev, dtype=torch.float32)
                    layer_perm = torch.argsort(d, descending=True)
                    break
            if layer_perm is None:
                raise SystemExit(
                    f"--hprop --regroup-mlp: layer {li} has no down_proj to key the "
                    f"permutation on.  This flag only supports dense MLP architectures.")

        for hf_name, Hmat in layer_H.items():
            try:
                gguf_name = map_tensor_name(hf_name + ".weight")
            except Exception as e:
                raise SystemExit(f"--hprop cannot map {hf_name!r}: {e}") from e
            mod = module_by_name[hf_name]
            W = mod.weight.detach().float()
            Hdev = Hmat.to(dev)

            if layer_perm is not None:
                if re.search(r'\.(?:mlp\.)?down_proj$', hf_name):
                    W = W[:, layer_perm].contiguous()
                    Hdev = Hdev[layer_perm][:, layer_perm].contiguous()
                    regroup_stats["down"] += 1
                elif re.search(r'\.(?:mlp\.)?gate_proj$', hf_name):
                    W = W[layer_perm, :].contiguous()
                    regroup_stats["rows"] += 1
                elif re.search(r'\.(?:mlp\.)?up_proj$', hf_name):
                    W = W[layer_perm, :].contiguous()
                    regroup_stats["rows"] += 1

            kp = quantize_matrix_k(W, K, group=group, niter=niter, H=Hdev)

            kp.codes = [c.detach().cpu() for c in kp.codes]
            kp.scales = [s.detach().cpu() for s in kp.scales]
            if kp.offsets is not None:
                kp.offsets = [o.detach().cpu() if o is not None else None for o in kp.offsets]
            kp_by_gguf[gguf_name] = kp
            Hs[hf_name] = Hmat
            H_by_gguf[gguf_name] = Hmat
            mod.weight.data.copy_(kp.dequantize().to(device=mod.weight.device,
                                                       dtype=mod.weight.dtype))
    if regroup_mlp and regroup_stats["down"] > 0:
        print(f"[hprop+regroup] diag(H) column permutation for {regroup_stats['down']} ffn_down "
              f"+ {regroup_stats['rows']} gate/up rows (paired, {2 * regroup_stats['down']} expected)",
              file=sys.stderr, flush=True)
        if regroup_stats["rows"] != 2 * regroup_stats["down"]:
            raise SystemExit(
                f"--hprop --regroup-mlp: permuted {regroup_stats['down']} ffn_down but only "
                f"{regroup_stats['rows']} gate/up rows (expected {2 * regroup_stats['down']}). "
                "This GGUF would be numerically WRONG — the two must always pair.")
    return Hs, H_by_gguf, kp_by_gguf, regroup_stats

def _auto_h_choice(estimate_bytes: int, cuda_available: bool, free_bytes: int,
                   explicit_chunks: int | None = None, max_chunks: int = _H_AUTO_MAX_CHUNKS,
                   gpu_fraction: float = _H_GPU_FRACTION) -> tuple[str, int]:
    if estimate_bytes <= 0:
        raise ValueError("H estimate must be positive")
    if max_chunks < 1:
        raise ValueError("max H chunks must be >= 1")
    if not cuda_available or free_bytes <= 0:
        return "CPU-streaming", 1
    if explicit_chunks is not None:
        if explicit_chunks < 1:
            raise ValueError("RD2_HCHUNKS must be >= 1")
        return "GPU-chunked", explicit_chunks
    budget = int(free_bytes * gpu_fraction)
    if budget <= 0:
        return "CPU-streaming", 1
    needed = max(1, (estimate_bytes + budget - 1) // budget)
    return ("GPU-chunked", needed) if needed <= max_chunks else ("CPU-streaming", 1)

def _h_estimate_from_config(config: dict) -> tuple[int, int]:
    hidden = max(int(config.get(k, 0) or 0) for k in ("hidden_size", "n_embd", "d_model"))
    intermediate = max(int(config.get(k, 0) or 0) for k in ("intermediate_size", "n_inner", "ffn_dim"))
    inn_max = max(hidden, intermediate)
    if inn_max <= 0:
        raise ValueError("could not infer a linear input dimension from config.json")
    layers = max(1, int(config.get("num_hidden_layers", config.get("n_layer", 1)) or 1))
    per_layer = 6 * hidden * hidden + intermediate * intermediate
    return max(inn_max * inn_max * 4, per_layer * layers * 4), inn_max

def _select_h_path(model, dev: str) -> tuple[str, int, int, int]:
    import torch
    import torch.nn as nn
    targets = [m for m in model.modules() if isinstance(m, nn.Linear) and min(m.weight.shape) >= 64]
    estimate = sum(int(m.in_features) ** 2 * 4 for m in targets)
    if not str(dev).startswith("cuda"):
        return "CPU-streaming", 1, estimate, 0
    explicit = os.environ.get("RD2_HCHUNKS")
    if os.environ.get("RD8_H_CPU", "0") == "1":
        if explicit:
            raise ValueError("RD8_H_CPU=1 and RD2_HCHUNKS are conflicting explicit H-path overrides")
        return "CPU-streaming", 1, estimate, 0
    free, _total = torch.cuda.mem_get_info()
    max_chunks = int(os.environ.get("RD_AUTO_H_MAX_CHUNKS", str(_H_AUTO_MAX_CHUNKS)))
    path, chunks = _auto_h_choice(estimate, True, int(free),
                                  int(explicit) if explicit else None, max_chunks)
    return path, chunks, estimate, int(free)

def _is_target(name: str, n_dims: int) -> bool:
    
    if name in ("output.weight", "token_embd.weight"):
        return False
    if name.endswith("position_embd.weight") or name.endswith("class_embd.weight"):
        return False                           
    if name.endswith(".bias") or name.endswith("_norm.weight"):
        return False
    if "ffn_gate_inp" in name:                 
        return False
    return n_dims in (2, 3)

import re as _re

_KMAP_LAYER_RE = _re.compile(r"(?:blk|layers|h|blocks)\.(\d+)")   

_MOE_EXPS_RE = _re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps")        
_MOE_HF_RE = _re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj$")   

def _moe_layer_proj(gguf_name: str):
    m = _MOE_EXPS_RE.search(gguf_name)
    return (int(m.group(1)), m.group(2)) if m else None

def _moe_hf_layer_expert_proj(hf_name: str):
    m = _MOE_HF_RE.search(hf_name)
    return (int(m.group(1)), int(m.group(2)), m.group(3)) if m else None

def _moe_quantize_experts(W, R, H_stack, cov_mask, K, group, ef):
    import torch
    from sasori.reconstruct import KPlane, quantize_matrix_k
    from rd2_gptq_ef import gptq_ternary_kplane_batched
    dev = W.device
    E, out, inn = W.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g
    Rf = R.to(dev, torch.float32)
    W_rot = torch.matmul(W.to(dev, torch.float32), Rf)          
    codes = [torch.zeros(E, out, inn, dtype=torch.int8, device=dev) for _ in range(K)]
    scales = [torch.zeros(E, out, ng, dtype=torch.float32, device=dev) for _ in range(K)]
    cov = (cov_mask.to(dev) if (ef and cov_mask is not None)
           else torch.zeros(E, dtype=torch.bool, device=dev))
    cov_idx = torch.nonzero(cov, as_tuple=False).flatten()
    if cov_idx.numel():                                         

        
        
        ef_chunk = int(os.environ.get("RD6_MOE_EF_CHUNK", "16"))
        for s in range(0, cov_idx.numel(), ef_chunk):
            ci = cov_idx[s:s + ef_chunk]
            H_rot = torch.matmul(torch.matmul(Rf.t(), H_stack[ci].to(dev, torch.float32)), Rf)   
            _, cc, cs = gptq_ternary_kplane_batched(W_rot[ci], H_rot, K, g)
            for k in range(K):
                codes[k][ci] = cc[k].to(torch.int8)
                scales[k][ci] = cs[k].float()
            del H_rot, cc, cs
            if str(dev).startswith("cuda"):
                torch.cuda.empty_cache()
    for e in torch.nonzero(~cov, as_tuple=False).flatten().tolist():   
        kp_e = quantize_matrix_k(W_rot[e], K, group=g)
        for k in range(K):
            codes[k][e] = kp_e.codes[k].to(torch.int8)
            scales[k][e] = kp_e.scales[k].float()

    
    return KPlane(codes=[codes[k].reshape(E * out, inn).cpu() for k in range(K)],
                  scales=[scales[k].reshape(E * out, ng).cpu() for k in range(K)],
                  group=g, ef_used=bool(cov.any()))

def _load_kmap(spec: str) -> tuple[dict, dict]:
    import json
    if os.path.isfile(spec):
        with open(spec) as f:
            raw = json.load(f)
    else:
        raw = json.loads(spec)
    if not isinstance(raw, dict):
        raise SystemExit(f"--kmap must be a JSON object (dict), got {type(raw).__name__}")
    name_map: dict[str, int] = {}
    layer_map: dict[int, int] = {}
    for k, v in raw.items():
        try:
            K = int(v)
        except (TypeError, ValueError):
            raise SystemExit(f"--kmap value for key {k!r} is not an int: {v!r}")
        if K not in (2, 3):
            raise SystemExit(f"--kmap: K must be 2 or 3 (#G4 mixed-K), got {K} for key {k!r}")
        ks = str(k)
        if ks.lstrip("-").isdigit():
            layer_map[int(ks)] = K
        else:
            name_map[ks] = K
    if not name_map and not layer_map:
        raise SystemExit("--kmap parsed to an empty map")
    return name_map, layer_map

def _resolve_kmap_K(name: str, name_map: dict, layer_map: dict, default_K: int) -> int:
    if name in name_map:
        return name_map[name]
    m = _KMAP_LAYER_RE.search(name)
    if m is not None:
        li = int(m.group(1))
        if li in layer_map:
            return layer_map[li]
    return default_K

_ROT_GATE_PROMPTS = [
    "The quick brown fox jumps over the lazy dog.",
    "Question: What is 17 times 24? Answer:",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "In a shocking turn of events, the scientists discovered that",
]

def _rotate_hf_to_tempdir(a, dev: str) -> str:
    import atexit
    import gc
    import shutil
    import tempfile

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sasori.rotate import fuse_rotation_gated_

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
             "float16": torch.float16}[a.rot_dtype]
    print(f"[rot] loading {a.hf_dir} ({a.rot_dtype}) on {dev} to fuse rotA "
          f"(seed={a.rot_seed}, r2={'off' if a.no_r2 else 'on'}, "
          f"gate={'off' if a.no_rot_gate else f'tol={a.rot_gate_tol:.1e}'}) ...",
          file=sys.stderr, flush=True)
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    model = AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(dev).eval()

    gate_inputs = None
    if not a.no_rot_gate:
        gate_inputs = [tok(p, return_tensors="pt", truncation=True, max_length=64).input_ids
                       for p in _ROT_GATE_PROMPTS]

    meta = fuse_rotation_gated_(model, seed=a.rot_seed, r2_on=not a.no_r2,
                                dev=next(model.parameters()).device,
                                gate_inputs=gate_inputs, tol=a.rot_gate_tol)
    if "max_dlogit" in meta:
        print(f"[rot] gate PASS: max|Δlogit|={meta['max_dlogit']:.3e} <= tol {a.rot_gate_tol:.1e} "
              f"(function-preserving; untied_lm_head={meta.get('untied_lm_head')})",
              file=sys.stderr, flush=True)
    print(f"[rot] fused rotA meta: {meta}", file=sys.stderr, flush=True)

    temp = tempfile.mkdtemp(prefix="sasori_rot_")
    atexit.register(shutil.rmtree, temp, True)
    print(f"[rot] saving rotated HF dir (tie_word_embeddings=False) -> {temp}",
          file=sys.stderr, flush=True)
    model.save_pretrained(temp)
    tok.save_pretrained(temp)
    del model
    gc.collect()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    return temp

def _rotate_hf_to_tempdir_rotb(a, dev: str) -> "tuple[str, dict]":
    import atexit
    import gc
    import shutil
    import tempfile

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sasori.rotate import fuse_rotB_

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
             "float16": torch.float16}[a.rot_dtype]
    print(f"[rotb] loading {a.hf_dir} ({a.rot_dtype}) on {dev} to fuse rotB "
          f"(seed={a.rot_seed}, r2={'off' if a.no_r2 else 'on'}, mr_mode=fixed, "
          f"gate={'off' if a.no_rot_gate else f'tol={a.rot_gate_tol:.1e}'}) ...",
          file=sys.stderr, flush=True)
    tok = AutoTokenizer.from_pretrained(a.hf_dir)
    model = AutoModelForCausalLM.from_pretrained(a.hf_dir, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(dev).eval()

    gate_ids = base = None
    if not a.no_rot_gate:
        gate_ids = [tok(p, return_tensors="pt", truncation=True, max_length=64).input_ids.to(dev)
                    for p in _ROT_GATE_PROMPTS]
        with torch.no_grad():
            base = [model(x).logits.float().detach() for x in gate_ids]

    meta = fuse_rotB_(model, seed=a.rot_seed, r2_on=not a.no_r2,
                      dev=next(model.parameters()).device, signs=True, mr_mode="fixed",
                      install_online_hook=not a.no_rot_gate)     
    if base is not None:
        with torch.no_grad():                                    
            md = max((model(x).logits.float().detach() - b).abs().max().item()
                     for x, b in zip(gate_ids, base))
        for h in meta.get("handles", []):                        
            h.remove()
        if md > a.rot_gate_tol:
            raise SystemExit(
                f"[rotb] gate FAIL: rotB (rotA + W_down@R + online R^T x) is NOT function-preserving "
                f"(max|Δlogit|={md:.3e} > tol {a.rot_gate_tol:.1e}). Root-cause the fusion; do not ship "
                f"(no silent fallback).")
        print(f"[rotb] gate PASS: max|Δlogit|={md:.3e} <= tol {a.rot_gate_tol:.1e} "
              f"(offline rotA+W_down@R + emulated online R^T x reproduces FP)", file=sys.stderr, flush=True)
    else:
        for h in meta.get("handles", []):
            h.remove()
    print(f"[rotb] fused rotB meta: arm={meta['arm']} down_H={meta['down_H']} "
          f"untied_lm_head={meta.get('untied_lm_head')}", file=sys.stderr, flush=True)

    companion = {"sign_vec": meta["companion"]["sign_vec"], "inn": int(meta["companion"]["inn"]),
                 "p_hadamard": int(meta["companion"]["p_hadamard"]),
                 "r_factor": int(meta["companion"]["r_factor"]), "seed": int(a.rot_seed)}

    temp = tempfile.mkdtemp(prefix="sasori_rotb_")
    atexit.register(shutil.rmtree, temp, True)
    print(f"[rotb] saving rotated HF dir (tie_word_embeddings=False) -> {temp}", file=sys.stderr, flush=True)
    model.save_pretrained(temp)
    tok.save_pretrained(temp)
    del model
    gc.collect()
    if str(dev).startswith("cuda"):
        torch.cuda.empty_cache()
    return temp, companion

def main() -> int:
    ap = argparse.ArgumentParser(description="Direct HF -> TQ{K}P GGUF (no F16 intermediate)")
    ap.add_argument("hf_dir")
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--group", type=int, default=256)
    ap.add_argument("--niter", type=int, default=25)
    ap.add_argument("--device", default=None)
    ap.add_argument("--ef", action="store_true",
                    help="data-aware error-feedback (GPTQ H-aware) code assignment; default OFF = data-free")
    ap.add_argument("--hprop", action="store_true",
                    help="(--ef) collect Hessians layer-wise after propagating quantized blocks.")
    ap.add_argument("--regroup-mlp", action="store_true", dest="regroup_mlp",
                    help="(--ef) regroup ffn_down input columns by diag(H) using the MLP's exact "
                         "permutation symmetry (gate/up rows permuted to match). Zero bits, zero "
                         "runtime, identical layout; default OFF = bit-identical.")
    ap.add_argument("--workers", type=int, default=4,
                    help="CPU workers for independent tensor quantization (GPU remains serialized).")
    ap.add_argument("--dry-run", action="store_true",
                    help="inspect config.json and print the auto-H decision without loading weights")
    ap.add_argument("--ncalib", type=int, default=512,
                    help="(--ef) calibration sequences for H (R4: 512 stabilizes the EF estimate)")
    ap.add_argument("--calib-seed", type=int, default=0, dest="calib_seed",
                    help="(--ef) calibration sampling seed")
    ap.add_argument("--rot", action="store_true",
                    help="fuse the deployable rotation 'rotA' (QuaRot residual Q + per-head R2, "
                         "100%% absorbed into the weights, ZERO inference cost) BEFORE quantizing. "
                         "H (--ef) is then collected on the ROTATED model. Untie of lm_head is "
                         "preserved in the GGUF (distinct output.weight, tie_word_embeddings=False).")
    ap.add_argument("--rot-seed", type=int, default=0, dest="rot_seed",
                    help="(--rot) seed for the Haar residual Q / head R2 (default 0)")
    ap.add_argument("--no-r2", action="store_true", dest="no_r2",
                    help="(--rot) turn OFF the per-head R2 (V->O Hadamard); keep only the residual Q")
    ap.add_argument("--rot-dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                    help="(--rot) dtype for the rotation pass + gate (default float32 = the strict "
                         "~1e-4 gate; bfloat16/float16 = memory fallback with a looser gate)")
    ap.add_argument("--no-rot-gate", action="store_true", dest="no_rot_gate",
                    help="(--rot) skip the function-preservation gate (NOT recommended; the gate is "
                         "the writer-side proof the fusion is function-preserving)")
    ap.add_argument("--rot-gate-tol", type=float, default=1e-2, dest="rot_gate_tol",
                    help="(--rot) max|Δlogit| tolerance for the function-preservation gate (default "
                         "1e-2: far above the fp32 noise floor ~1e-4, far below any real fusion bug)")
    ap.add_argument("--rotb", action="store_true",
                    help="fuse the deployable rotation 'rotB' = rotA (residual Q + per-head R2) PLUS a "
                         "structured Hadamard-Kronecker rotation fused into the down_proj INPUT "
                         "(W_down <- W_down @ R). The online R^T x on the down_proj (post-SiLU-GLU) is "
                         "applied at inference by the kernel op GGML_OP_HADAMARD_KRON (wired by "
                         "sasori/llama-cpp/add_rotb_graph.py). For FFN-intermediate-outlier models "
                         "(Mistral/Llama; measured rotA 33%% -> rotB 94%% FP). Reuses --rot-seed/--no-r2/"
                         "--rot-dtype/gate flags. Writes KV sasori.ffn_rot.{version,seed} + the global "
                         "companion tensor sasori.ffn_rot.signs (F32). GATED: the GGUF is only correct on "
                         "a fork with add_rotb_graph.py applied (stock llama.cpp mis-runs W_down@R without "
                         "R^T x). r in {1,3,7} only (down 14336=2048*7); incompatible with --rot/--moe.")
    ap.add_argument("--llama-cpp", required=True, help="path to the patched llama.cpp (b9509) for the conversion package")
    ap.add_argument("--scale", choices=["f16", "q4k6"], default="f16",
                    help="scale storage: f16 (default) or q4k6 (6-bit sub + fp16 super, g=32 only)")
    ap.add_argument("--kmap", default=None,
                    help="mixed-K packed writer (#G4): JSON dict (path or inline) mapping a GGUF "
                         "tensor NAME or a transformer-block INDEX (int-string key) -> K in {2,3}. "
                         "Each target tensor is packed at ITS K (BY_KG[(K_t,group)], symmetric f16) "
                         "instead of the global --K; unmapped tensors fall back to --K (default 3). "
                         "Layer-index keys apply to every target Linear/expert in that block. "
                         "Symmetric-f16 only (not compatible with --asym or --scale q4k6). Writes a "
                         "<output>.meta.json with the effective per-tensor K + honest real bpw.")
    ap.add_argument("--asym", action="store_true",
                    help="asymmetric single-plane offset mu (TQ1PA, K=1/group=256/f16 only): per-group "
                         "f16 mu (wh = alpha*trit + mu) that de-collapses K=1. With --ef, the asym "
                         "error-feedback (H-aware) code assignment; else the Frobenius asym fit.")
    ap.add_argument("--lowrank", action="store_true",
                    help="ALSO emit a sibling LoRA-adapter GGUF (`<output>.lora.gguf`): data-free "
                         "top-r SVD of the residual W-dequant as a b9509 adapter (fp16) summed at "
                         "runtime via --lora (W.x + U(V^T x), scale 1). 2-D linears only (not MoE "
                         "experts). With --rot the residual is over the ROTATED weights (correct).")
    ap.add_argument("--lr-rank", type=int, default=128, dest="lr_rank",
                    help="(--lowrank) SVD rank r per adapted linear (default 128)")
    ap.add_argument("--moe", action="store_true",
                    help="MoE fold-local INPUT-side expert rotation (Ŵ=Q(W·R)·Rᵀ, weight-only; router F16 "
                         "by construction). WIRED but the writer/kernel path is not built yet -> refuses.")
    ap.add_argument("--moe-seed", type=int, default=0, dest="moe_seed",
                    help="(--moe) seed for the dim-keyed expert input-side rotation (default 0)")
    ap.add_argument("--ef-map-min", type=float, default=EF_MAP_MIN_DEFAULT, dest="ef_map_min",
                    help="(--ef) fração mínima de Hessianas que precisa mapear para nome GGUF (default 0.90). "
                         "Abaixo disso o writer ABORTA: as não-mapeadas ficariam data-free em silêncio.")
    ap.add_argument("--lm-only", action="store_true", dest="lm_only",
                    help="acknowledge that a MULTIMODAL checkpoint will be quantized as its TEXT tower only "
                         "(no mmproj emitted; vision/audio tensors dropped). Without it, sasori refuses.")
    ap.add_argument("--quant-vision", action="store_true", dest="quant_vision",
                    help="full-VLM ternary: ALSO run a second MMPROJ pass that ternarizes the 2-D "
                         "ViT/projector Linears to TQ{K}P at the same K/group/scale (patch-embed Conv, "
                         "position/class embeddings and norms stay FP). Emits a sibling <out>.mmproj.gguf. "
                         "Mutually exclusive with --lm-only (which drops vision).")
    a = ap.parse_args()

    if a.workers < 1:
        raise SystemExit("--workers must be >= 1")

    if a.quant_vision and a.lm_only:
        raise SystemExit("--quant-vision (ternary text + ternary mmproj) and --lm-only (text only, no "
                         "mmproj) are mutually exclusive; pick one.")

    if a.rotb and a.rot:
        raise SystemExit("--rotb ALREADY includes rotA (residual Q + per-head R2); pass --rotb alone, "
                         "not together with --rot.")
    if a.rotb and a.moe:
        raise SystemExit("--rotb is the DENSE FFN rotation; it is incompatible with --moe (MoE experts "
                         "stay data-free — R6-5: EF/rotation flips the router). Use one or the other.")
    if a.hprop and not a.ef:
        raise SystemExit("--hprop requires --ef (there is no Hessian to propagate otherwise)")
    if a.hprop and (a.asym or a.kmap or a.rotb):
        raise SystemExit("--hprop currently supports the dense symmetric EF path only (no --asym/--kmap/--rotb)")
    if a.regroup_mlp and not a.ef:
        raise SystemExit("--regroup-mlp requires --ef (the regrouping key is diag(H))")
    if a.regroup_mlp and (a.asym or a.moe):
        raise SystemExit("--regroup-mlp currently supports the dense symmetric EF path only "
                         "(no --asym/--moe).  --hprop + --regroup-mlp is supported: regrouping "
                         "is applied layer-wise inside the calibration loop.")

    if a.moe and a.kmap:
        raise SystemExit("--moe (fold-local por-expert, K global) e incompativel com --kmap (mixed-K "
                         "simetrico por-tensor): o writer MoE pre-quantiza os experts com a.K/g globais. "
                         "Escolha um.")

    lcpp = os.path.abspath(a.llama_cpp)
    if a.dry_run:
        cfg_path = Path(a.hf_dir) / "config.json"
        if not cfg_path.is_file():
            raise SystemExit(f"--dry-run needs config.json under {a.hf_dir!r}")
        cfg = json.loads(cfg_path.read_text())
        try:
            estimate, inn = _h_estimate_from_config(cfg)
        except ValueError as exc:
            raise SystemExit(f"--dry-run {exc}") from exc
        explicit = os.environ.get("RD2_HCHUNKS")
        if os.environ.get("RD8_H_CPU", "0") == "1":
            if explicit:
                raise SystemExit("RD8_H_CPU=1 and RD2_HCHUNKS are conflicting explicit H-path overrides")
            print(f"auto-H-path: CPU (streaming; explicit RD8_H_CPU=1) | inn_max={inn} "
                  f"| estimate={estimate / 2**30:.2f}GiB")
            return 0
        max_chunks = int(os.environ.get("RD_AUTO_H_MAX_CHUNKS", str(_H_AUTO_MAX_CHUNKS)))

        if a.device is not None:
            requested = a.device
        else:
            import torch
            requested = "cuda" if torch.cuda.is_available() else "cpu"
        if str(requested).startswith("cuda"):

            try:
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable")
                free, _total = torch.cuda.mem_get_info()
            except (OSError, RuntimeError) as exc:
                print(f"auto-H-path: CPU (streaming; CUDA unavailable: {exc}) | inn_max={inn} "
                      f"| estimate={estimate / 2**30:.2f}GiB")
            else:

                h_path, chunks = _auto_h_choice(estimate, True, int(free),
                                                 int(explicit) if explicit else None, max_chunks)
                if h_path == "GPU-chunked":
                    print(f"auto-H-path: GPU (chunked) | inn_max={inn} | estimate={estimate / 2**30:.2f}GiB "
                          f"| free={free / 2**30:.2f}GiB | chunks={chunks} | max_chunks={max_chunks}")
                else:
                    budget = int(free * _H_GPU_FRACTION)
                    needed = (estimate + budget - 1) // budget if budget else "infinite"
                    print(f"auto-H-path: CPU (streaming; needs {needed} chunks > max {max_chunks}) "
                          f"| inn_max={inn} | estimate={estimate / 2**30:.2f}GiB "
                          f"| free={free / 2**30:.2f}GiB")
        else:
            print(f"auto-H-path: CPU (streaming) | inn_max={inn} | estimate={estimate / 2**30:.2f}GiB")
        return 0
    
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   
    sys.path.insert(0, lcpp)                                                
    sys.path.insert(0, os.path.join(lcpp, "gguf-py"))                       

    import numpy as np
    import torch
    import gguf
    from conversion import ModelBase, ModelType, get_model_architecture, get_model_class

    from sasori.ggml_types import BY_KG, BY_KGF
    from sasori.gguf_writer import (lr_bpw, register_tqkp, register_tqkp_asym, register_tqkp_q4k6,
                                    write_lora_adapter_gguf)
    from sasori.pack import QK_SUPER, bytes_per_block_k, bytes_per_block_q4k6, pack_kplane, pack_q4k6
    from sasori.reconstruct import lowrank_residual_svd, quantize_matrix_k

    g = a.group
    if a.asym:
        if a.K != 1 or g != 256 or a.scale != "f16":
            raise SystemExit("--asym (TQ1PA) requires --K 1, --group 256, --scale f16; "
                             f"got K={a.K}, group={g}, scale={a.scale}")
        tqkp = register_tqkp_asym(1, 256)
        bpb = bytes_per_block_k(QK_SUPER, 1, 256, asym=True)
        _pack = pack_kplane
    elif a.scale == "q4k6":
        if (a.K, g, "q4k6") not in BY_KGF:
            raise SystemExit(f"no TQ{ K} P_Q4K6 ggml type for (K={a.K}, group={g}); q4k6 is g=32 only")
        tqkp = register_tqkp_q4k6(a.K, g)
        bpb = bytes_per_block_q4k6(QK_SUPER, a.K, g)
        _pack = pack_q4k6
    else:
        if (a.K, g) not in BY_KG:
            raise SystemExit(f"no TQ{ K} P ggml type for (K={a.K}, group={g}); known: {sorted(BY_KG)}")
        tqkp = register_tqkp(a.K, g)
        bpb = bytes_per_block_k(QK_SUPER, a.K, g)
        _pack = pack_kplane

    

    
    kmap_name: dict = {}
    kmap_layer: dict = {}
    reg_by_k: dict = {}
    if a.kmap:
        if a.asym or a.scale != "f16":
            raise SystemExit("--kmap is the symmetric f16 mixed-K writer (BY_KG); it is not "
                             f"compatible with --asym or --scale {a.scale}. Drop them or drop --kmap.")
        if a.K not in (2, 3):
            raise SystemExit(f"--kmap uses --K as the fallback for unmapped tensors; it must be 2 or 3, got {a.K}")
        kmap_name, kmap_layer = _load_kmap(a.kmap)
        for K_t in sorted(set(kmap_name.values()) | set(kmap_layer.values()) | {a.K}):
            if (K_t, g) not in BY_KG:
                raise SystemExit(f"--kmap: no symmetric TQ{ K} P type for (K={K_t}, group={g}); known: {sorted(BY_KG)}")
            reg_by_k[K_t] = (register_tqkp(K_t, g), bytes_per_block_k(QK_SUPER, K_t, g))
        print(f"[kmap] mixed-K writer: {len(kmap_name)} name-keyed + {len(kmap_layer)} layer-keyed; "
              f"fallback K={a.K}; K-types registered: {sorted(reg_by_k)}", file=sys.stderr, flush=True)

    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")

    from sasori.guards import guard_architecture   
    guard_architecture(a.hf_dir, a)

    

    if a.rot:
        a.hf_dir = _rotate_hf_to_tempdir(a, dev)
        print(f"[rot] hf_dir rebound to rotated dir: {a.hf_dir}", file=sys.stderr, flush=True)

    

    rotb_companion = None
    if a.rotb:
        a.hf_dir, rotb_companion = _rotate_hf_to_tempdir_rotb(a, dev)
        print(f"[rotb] hf_dir rebound to rotated dir: {a.hf_dir}", file=sys.stderr, flush=True)

    hparams = ModelBase.load_hparams(Path(a.hf_dir), False)
    arch = get_model_architecture(hparams, ModelType.TEXT)
    model_class = get_model_class(arch)

    
    model = model_class(Path(a.hf_dir), gguf.LlamaFileType.MOSTLY_F16, Path(a.output), eager=True)
    print(f"[convert_direct] arch={arch} K={a.K} group={g} device={dev} -> {a.output}", file=sys.stderr, flush=True)

    

    

    
    H_by_gguf: dict = {}
    hprop_kp_by_gguf: dict = {}
    regroup_perm: dict = {}
    regroup_stats = {"down": 0, "rows": 0}
    n_H_collected = n_H_mapped = 0
    if a.ef and not a.moe:                    
        sys.path.insert(0, str(Path(__file__).resolve().parent))       
        os.environ.setdefault("POC_ROOT", str(Path(__file__).resolve().parents[2]))  
        import gc
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from rd2_gptq_ef import _collect_H
        from rd3_gptq_ef import build_corpus_seeded

        print(f"[ef] calibrating H: ncalib={a.ncalib} seed={a.calib_seed} device={dev}", file=sys.stderr, flush=True)
        if a.ncalib < 512:                
            print(f"[ef] WARN ncalib={a.ncalib} < 512: sub-calibração MEDIDA custa até ~10pp de retenção "
                  "(k1_lowrank seed0 0.47@128 -> 0.575@512; par CASADO seed0->seed0, o 0.613 é média "
                  "3-seed e não tem contraparte a 128). Use --ncalib 512 salvo se estiver reproduzindo "
                  "um run antigo de propósito.", file=sys.stderr, flush=True)
        tok = AutoTokenizer.from_pretrained(a.hf_dir)
        cdtype = torch.float16 if dev.startswith("cuda") else torch.float32

        cal_model = AutoModelForCausalLM.from_pretrained(
            a.hf_dir, torch_dtype=cdtype, low_cpu_mem_usage=True).to(dev)
        h_path, h_chunks, h_bytes, h_free = _select_h_path(cal_model, dev)
        if h_path == "GPU-chunked":
            os.environ.setdefault("RD2_HCHUNKS", str(h_chunks))
        else:
            os.environ.setdefault("RD8_H_CPU", "1")
        free_s = f" free={h_free / 2**30:.1f}GiB" if h_free else ""
        print(f"[ef] auto-H-path: {h_path} chunks={h_chunks} estimate={h_bytes / 2**30:.1f}GiB{free_s}",
              file=sys.stderr, flush=True)

        

        model.gguf_writer.add_string("sasori.ef.h_path", h_path)
        model.gguf_writer.add_uint32("sasori.ef.h_chunks", int(h_chunks))
        corpus = build_corpus_seeded(tok, a.ncalib, a.calib_seed)
        _rotb_hooks = []
        if a.rotb and rotb_companion is not None:

            

            from sasori.rotate import _build_down_H, _install_down_online_hook_, _locate
            _Rb, _sv, _, _ = _build_down_H(int(rotb_companion["inn"]), int(rotb_companion["seed"]),
                                           dev, mr_mode="fixed", signs=True)

            
            _sv_ref = rotb_companion["sign_vec"].to(_sv.device, _sv.dtype)
            if not torch.equal(_sv, _sv_ref):
                raise SystemExit(
                    "error: --rotb --ef: os sinais re-derivados p/ a coleta de H NÃO batem com os que "
                    "foram fundidos em W_down@R (companion). A H sairia numa base diferente da do kernel "
                    "= o bug que colapsou o rotB (0.19 vs 0.47). Abortando.")
            _rotb_hooks = _install_down_online_hook_(_locate(cal_model), _Rb)
            print(f"[ef] rotB: online R^T x reinstalado em {len(_rotb_hooks)} down_proj p/ coleta de H "
                  f"(base rotacionada = base de inferência do kernel; sinais == companion)",
                  file=sys.stderr, flush=True)
        elif a.rotb:
            raise SystemExit("error: --rotb --ef sem companion de rotação: a H do EF seria coletada na base "
                             "CRUA (medido: colapso 0.19 vs 0.47). Abortando em vez de exportar degradado.")
        try:
            if not a.hprop:
                Hs = _collect_H(cal_model, tok, corpus, a.ncalib)      
            else:

                
                Hs, H_by_gguf, hprop_kp_by_gguf, _regroup_stats = _hprop_quantize_layers(
                    cal_model, tok, corpus, a.ncalib, a.K, g, a.niter, dev,
                    model.map_tensor_name, _collect_H, quantize_matrix_k,
                    regroup_mlp=a.regroup_mlp)
                print(f"[hprop] collected + quantized {len(hprop_kp_by_gguf)} linears layer-wise",
                      file=sys.stderr, flush=True)
        finally:
            for _h in _rotb_hooks:      
                _h.remove()             
        del cal_model
        gc.collect()
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        n_H_collected = len(Hs)
        unmapped = []
        for hf_name, Hmat in Hs.items():                               
            if a.hprop:
                n_H_mapped += 1
                continue
            try:
                gguf_name = model.map_tensor_name(hf_name + ".weight")
            except Exception as e:                                     
                print(f"[ef] WARN cannot map {hf_name!r}: {e}", file=sys.stderr)
                unmapped.append(hf_name)
                continue
            H_by_gguf[gguf_name] = Hmat
            n_H_mapped += 1
        frac = n_H_mapped / max(n_H_collected, 1)
        print(f"[ef] H collected {n_H_collected}, mapped to GGUF {n_H_mapped} ({frac:.1%})",
              file=sys.stderr, flush=True)

        
        
        if frac < a.ef_map_min:
            raise SystemExit(
                f"error: --ef mapeou só {n_H_mapped}/{n_H_collected} ({frac:.1%}) das Hessianas para nomes GGUF "
                f"(mínimo {a.ef_map_min:.0%}). As não-mapeadas ficariam DATA-FREE em silêncio, e o GGUF seria "
                f"rotulado como EF. Primeiras não-mapeadas: {unmapped[:5]}. Causa usual: tensores FUNDIDOS "
                f"(Phi-3/4 qkv_proj/gate_up_proj) que o conversor fatia — o EF precisa da H por-fatia. "
                f"Use --ef-map-min para baixar o piso conscientemente (e declare no bench).")

    if a.regroup_mlp and not a.hprop:

        
        
        regroup_perm = _mlp_regroup_perms(H_by_gguf, dev)
        if not regroup_perm:
            raise SystemExit(
                "--regroup-mlp found no `blk.<N>.ffn_down.weight` Hessian to key the permutation on. "
                "Refusing to write a GGUF labelled as regrouped that is in fact the baseline.")
        print(f"[regroup] diag(H) column permutation for {len(regroup_perm)} ffn_down tensors",
              file=sys.stderr, flush=True)

    

    if a.rotb and rotb_companion is not None:
        sign_np = rotb_companion["sign_vec"].numpy().astype(np.float32)
        if sign_np.shape[0] != rotb_companion["inn"]:
            raise SystemExit(f"[rotb] signs length {sign_np.shape[0]} != down_proj in-dim "
                             f"{rotb_companion['inn']} (companion/tensor mismatch)")
        model.gguf_writer.add_uint32("sasori.ffn_rot.version", 1)
        model.gguf_writer.add_uint32("sasori.ffn_rot.seed", int(rotb_companion["seed"]))
        model.gguf_writer.add_tensor("sasori.ffn_rot.signs", sign_np)     
        print(f"[rotb] companion written: sasori.ffn_rot.signs [{sign_np.shape[0]}] F32 + KV version=1 "
              f"seed={rotb_companion['seed']} (p={rotb_companion['p_hadamard']} "
              f"r={rotb_companion['r_factor']}, mr_mode=fixed)", file=sys.stderr, flush=True)

    

    

    moe_kp_by_name: dict = {}        
    moe_kp_dir: str | None = None
    moe_dims = {"in": 0, "mid": 0}   
    moe_cov = {"n_experts": 0, "n_ef": 0, "n_starved": 0, "nmin": 0, "reached": None, "seqs": 0}
    if a.moe:
        import gc

        

        

        moe_kp_dir = tempfile.mkdtemp(
            prefix="sasori_moe_kp_", dir=os.path.dirname(os.path.abspath(a.output)))
        import torch as _t
        from torch import nn as _nn
        from transformers import AutoModelForCausalLM, AutoTokenizer
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rd6_moe_ef import collect_H_balanced, _experts_are_fused
        from sasori.rotate import hadamard_kron

        nmin = int(os.environ.get("RD6_MOE_NMIN", "1024"))
        ef_block = int(os.environ.get("RD6_EF_BLOCK", "2"))
        tok = AutoTokenizer.from_pretrained(a.hf_dir)
        cdtype = _t.float16 if dev.startswith("cuda") else _t.float32
        cal_model = AutoModelForCausalLM.from_pretrained(
            a.hf_dir, torch_dtype=cdtype, low_cpu_mem_usage=True).to(dev)
        cal_model.eval()
        if _experts_are_fused(cal_model):
            raise SystemExit(
                "--moe: os experts estao FUNDIDOS em 3-D (Qwen3MoeExperts, transformers>=5.0) -> nao ha "
                "nn.Linear por-expert p/ hookar a H e o EF viraria nulo em silencio. PIN "
                "transformers==4.57.1 (experts = ModuleList[Qwen3MoeMLP] hookavel).")
        exp_lin = {}                                                   
        for nm, mod in cal_model.named_modules():
            k = _moe_hf_layer_expert_proj(nm)
            if k is not None and isinstance(mod, _nn.Linear):
                exp_lin[k] = nm
        if not exp_lin:
            raise SystemExit("--moe: nenhum nn.Linear de expert (layers.<L>.mlp.experts.<e>.<proj>_proj) "
                             "encontrado -> nao e um MoE por-expert. Abortando (sem fallback data-free).")
        layers = sorted({L for (L, _e, _p) in exp_lin})
        experts = sorted({e for (_L, e, _p) in exp_lin})
        E = len(experts)
        projs = ("gate", "up", "down")

        def _lin(L, e, p):
            return cal_model.get_submodule(exp_lin[(L, e, p)])

        moe_dims["in"] = _lin(layers[0], experts[0], "gate").in_features    
        moe_dims["mid"] = _lin(layers[0], experts[0], "down").in_features   
        moe_cov.update(n_experts=E * len(layers) * len(projs), nmin=nmin)
        print(f"[moe] per_expert_nn_linear experts={E} layers={len(layers)} projs=3 "
              f"in={moe_dims['in']} mid={moe_dims['mid']} nmin={nmin} block={ef_block} ef={a.ef}",
              file=sys.stderr, flush=True)
        R_cache = {}
        blk = ef_block if a.ef else len(layers)                        
        nblk = (len(layers) + blk - 1) // blk
        for i0 in range(0, len(layers), blk):
            bnum = i0 // blk + 1
            blk_layers = layers[i0:i0 + blk]
            print(f"[moe] blk {bnum}/{nblk} (layers {blk_layers[0]}-{blk_layers[-1]}): coletando H...",
                  file=sys.stderr, flush=True)
            Hs = {}
            if a.ef:
                target = [exp_lin[(L, e, p)] for L in blk_layers for e in experts for p in projs]
                Hs = collect_H_balanced(cal_model, tok, target, a.calib_seed, nmin, a.ncalib, 64)
                last = getattr(collect_H_balanced, "_last", {})
                moe_cov["seqs"] = max(moe_cov["seqs"], last.get("seqs_consumed", 0))
                moe_cov["reached"] = last.get("reached_target", moe_cov["reached"])
                print(f"[moe] blk {bnum}/{nblk} H OK (seqs={last.get('seqs_consumed')} "
                      f"reached={last.get('reached_target')}); quantizando {len(blk_layers)*3} tensores...",
                      file=sys.stderr, flush=True)
            for L in blk_layers:
                for p in projs:
                    inn = moe_dims["in"] if p in ("gate", "up") else moe_dims["mid"]
                    if inn not in R_cache:
                        R_cache[inn], _ = hadamard_kron(inn, a.moe_seed, dev, _t.float32)
                    Ws, Hstk, cov = [], [], []
                    for e in experts:
                        Ws.append(_lin(L, e, p).weight.data.to(dev, _t.float32))
                        nm = exp_lin[(L, e, p)]
                        if a.ef and nm in Hs:
                            Hmat, ntok = Hs[nm]
                            Hstk.append(Hmat.to(dev, _t.float32)); cov.append(ntok >= nmin)
                        else:
                            Hstk.append(_t.zeros(inn, inn, device=dev)); cov.append(False)
                    kp = _moe_quantize_experts(_t.stack(Ws, 0), R_cache[inn], _t.stack(Hstk, 0),
                                               _t.tensor(cov, dtype=_t.bool), a.K, g, a.ef)
                    kp_path = os.path.join(moe_kp_dir, f"L{L}_{p}.pt")   
                    _t.save({"codes": kp.codes, "scales": kp.scales, "group": kp.group,
                             "ef_used": kp.ef_used}, kp_path)
                    moe_kp_by_name[(L, p)] = kp_path
                    moe_cov["n_ef"] += int(sum(cov)); moe_cov["n_starved"] += int(len(cov) - sum(cov))
                    del Ws, Hstk, kp
                    if dev.startswith("cuda"):
                        _t.cuda.empty_cache()
            del Hs
            gc.collect()
            if dev.startswith("cuda"):
                _t.cuda.empty_cache()
            print(f"[moe] blk {bnum}/{nblk} FEITO ({len(moe_kp_by_name)} tensores pre-quantizados ate agora)",
                  file=sys.stderr, flush=True)
        del cal_model
        gc.collect()
        if dev.startswith("cuda"):
            _t.cuda.empty_cache()
        _n = moe_cov["n_ef"] + moe_cov["n_starved"]
        print(f"[moe] pre-quantized {len(moe_kp_by_name)} expert tensors | EF experts "
              f"{moe_cov['n_ef']}/{_n} ({moe_cov['n_ef'] / max(_n, 1):.1%}) starved {moe_cov['n_starved']} "
              f"(nmin={nmin}, seqs={moe_cov['seqs']}, reached={moe_cov['reached']})",
              file=sys.stderr, flush=True)

    
    
    if a.moe:
        from sasori.rotate import _kron_signs
        model.gguf_writer.add_uint32("sasori.moe_rot.version", 1)
        model.gguf_writer.add_uint32("sasori.moe_rot.seed", int(a.moe_seed))
        model.gguf_writer.add_uint32("sasori.moe_rot.dim_in", int(moe_dims["in"]))
        model.gguf_writer.add_uint32("sasori.moe_rot.dim_mid", int(moe_dims["mid"]))
        model.gguf_writer.add_string("sasori.moe_rot.kron", "Hp_kron_realDFT")
        for tag, d in (("signs_in", moe_dims["in"]), ("signs_mid", moe_dims["mid"])):
            sv = _kron_signs(int(d), a.moe_seed, "cpu").numpy().astype(np.float32)
            if sv.shape[0] != int(d):
                raise SystemExit(f"[moe] signs {tag} len {sv.shape[0]} != dim {d} (companion mismatch)")
            model.gguf_writer.add_tensor(f"sasori.moe_rot.{tag}", sv)
        print(f"[moe] companion written: signs_in[{moe_dims['in']}] signs_mid[{moe_dims['mid']}] F32 "
              f"+ KV version=1 seed={a.moe_seed}", file=sys.stderr, flush=True)

    orig_add = model.gguf_writer.add_tensor
    orig_add_uint32 = model.gguf_writer.add_uint32
    _ftype = {1: 190, 2: 191, 3: 192, 4: 193}.get(a.K)

    def ftype_add_uint32(key, value):

        if key == "general.file_type" and _ftype is not None:
            value = _ftype
        return orig_add_uint32(key, value)

    model.gguf_writer.add_uint32 = ftype_add_uint32
    stats = {"q": 0, "c": 0, "ef": 0, "df": 0}
    adapters: dict = {}                                             
    kmeta: list = []                                                

    _FLOAT_DT = (None, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32,
                 gguf.GGMLQuantizationType.BF16)

    

    
    cpu_parallel = (not dev.startswith("cuda") and a.workers > 1
                    and not (a.ef or a.lowrank or a.moe or a.asym or a.kmap or a.scale != "f16"))
    pending_cpu = _OrderedCPUWork(a.workers) if cpu_parallel else None
    cpu_spool = tempfile.TemporaryDirectory(prefix="sasori_cpu_quant_") if cpu_parallel else None
    cpu_entries: list[tuple] = []
    if cpu_parallel:
        print(f"[convert_direct] CPU quantization: {a.workers} workers; ordered GGUF writes", file=sys.stderr,
              flush=True)

    def _cpu_datafree_pack(data, K_t, bpb_t):
        W = torch.from_numpy(data.astype(np.float32, copy=False))
        if W.dim() == 3:
            E, out, inn = W.shape
            kp = quantize_matrix_k(W.reshape(E * out, inn), K_t, group=g, niter=a.niter)
        else:
            kp = quantize_matrix_k(W, K_t, group=g, niter=a.niter)
        nb = data.shape[-1] // QK_SUPER
        byte_shape = list(data.shape[:-1]) + [nb * bpb_t]
        raw = np.frombuffer(pack_kplane(kp), dtype=np.uint8).reshape(byte_shape)
        return raw

    def _spill_cpu_entry(entry):
        kind = entry[0]
        if kind == "copy":
            cpu_entries.append(entry)
            return
        _, name, shape, raw, K_t, tqkp_t = entry
        assert cpu_spool is not None
        path = os.path.join(cpu_spool.name, f"{len(cpu_entries):06d}.npy")
        np.save(path, raw, allow_pickle=False)
        cpu_entries.append(("quant-spool", name, shape, path, K_t, tqkp_t))

    def _spill_cpu_until_window():
        assert pending_cpu is not None

        while len(pending_cpu) > a.workers:
            _spill_cpu_entry(pending_cpu.pop_next())

    def _flush_cpu_pending():
        nonlocal pending_cpu
        if pending_cpu is None:
            return
        while pending_cpu:
            _spill_cpu_entry(pending_cpu.pop_next())
        for entry in cpu_entries:
            kind = entry[0]
            if kind == "copy":
                _, name, tensor, raw_shape, raw_dtype, kw = entry
                orig_add(name, tensor, raw_shape, raw_dtype, **kw)
                stats["c"] += 1
                continue
            _, name, shape, path, K_t, tqkp_t = entry
            raw = np.load(path, mmap_mode="r")
            orig_add(name, raw, raw_dtype=tqkp_t)
            stats["q"] += 1
            stats["df"] += 1
            print(f"[q {stats['q']}] {name} {shape} -> TQ{K_t}P", file=sys.stderr, flush=True)

        
        pending_cpu._executor.shutdown(wait=True, cancel_futures=True)
        pending_cpu = None

    def hooked_add(name, tensor, raw_shape=None, raw_dtype=None, **kw):
        data = np.asarray(tensor)
        if pending_cpu is not None:
            is_target = (raw_dtype in _FLOAT_DT and _is_target(name, data.ndim)
                         and data.dtype in (np.float16, np.float32)
                         and data.shape[-1] % QK_SUPER == 0)
            if not is_target:
                pending_cpu.value(("copy", name, tensor, raw_shape, raw_dtype, kw))
                return

            
            K_t = a.K
            tqkp_t, bpb_t = tqkp, bpb
            pending_cpu.submit(
                lambda data=data, name=name, K_t=K_t, tqkp_t=tqkp_t, bpb_t=bpb_t:
                ("quant", name, tuple(data.shape), _cpu_datafree_pack(data, K_t, bpb_t), K_t, tqkp_t))
            _spill_cpu_until_window()
            return

        if (raw_dtype in _FLOAT_DT and _is_target(name, data.ndim)
                and data.dtype in (np.float16, np.float32)
                and data.shape[-1] % QK_SUPER == 0):
            W = torch.from_numpy(data.astype(np.float32)).to(dev)        
            H_t = H_by_gguf.get(name)
            if regroup_perm:

                
                
                import re as _re
                _m = _re.match(_RG_DOWN, name)
                if _m is not None:
                    _p = regroup_perm.get(int(_m.group(1)))
                    if _p is None:
                        raise SystemExit(f"--regroup-mlp has no permutation for {name!r}")
                    W = W[:, _p].contiguous()
                    if H_t is not None:
                        H_t = H_t.to(dev)[_p][:, _p].contiguous()
                    regroup_stats["down"] += 1
                else:
                    _m = _re.match(_RG_ROWS, name)
                    if _m is not None:
                        _p = regroup_perm.get(int(_m.group(1)))
                        if _p is None:
                            raise SystemExit(f"--regroup-mlp has no permutation for {name!r}")
                        W = W[_p, :].contiguous()
                        regroup_stats["rows"] += 1
            
            if a.kmap:
                K_t = _resolve_kmap_K(name, kmap_name, kmap_layer, a.K)
                tqkp_t, bpb_t, pack_t = reg_by_k[K_t][0], reg_by_k[K_t][1], pack_kplane
            else:
                K_t, tqkp_t, bpb_t, pack_t = a.K, tqkp, bpb, _pack
            if W.dim() == 3:                                             
                E, out, inn = W.shape                                    
                if a.moe:                                               
                    key = _moe_layer_proj(name)
                    kp_path = moe_kp_by_name.get(key) if key is not None else None
                    if kp_path is None:
                        raise SystemExit(
                            f"--moe: sem KPlane pre-quantizado p/ tensor de experts {name!r} (key={key}). "
                            "A pre-passada MoE nao cobriu esta camada -> abortando em vez de emitir data-free "
                            "silencioso rotulado como fold-local.")
                    from sasori.reconstruct import KPlane                
                    _kpd = torch.load(kp_path)
                    kp = KPlane(codes=_kpd["codes"], scales=_kpd["scales"], group=_kpd["group"],
                                ef_used=_kpd["ef_used"])
                    if list(kp.shape) != [E * out, inn]:
                        raise SystemExit(
                            f"--moe: KPlane {key} shape {list(kp.shape)} != esperado [{E * out},{inn}] do "
                            f"tensor fundido {name} (contagem/ordem de expert desalinhada). Abortando.")
                    stats["ef" if kp.ef_used else "df"] += 1
                else:                                                   
                    kp = quantize_matrix_k(W.reshape(E * out, inn), K_t, group=g, niter=a.niter, asym=a.asym)
                    stats["df"] += 1
            elif a.asym:                                                 
                use_ef = a.ef and name in H_by_gguf                      
                kp = quantize_matrix_k(W, 1, group=g, niter=a.niter, asym=True, ef=use_ef,
                                       H=(H_by_gguf[name].to(dev) if use_ef else None))
                stats["ef" if use_ef else "df"] += 1
            elif a.hprop:
                if name not in hprop_kp_by_gguf:
                    raise SystemExit(
                        f"--hprop has no cached KPlane for quantizable tensor {name!r}; "
                        "aborting instead of silently falling back to data-free quantization")
                kp = hprop_kp_by_gguf[name]
                if list(kp.shape) != list(W.shape):
                    raise SystemExit(f"--hprop cached KPlane for {name!r} has shape {list(kp.shape)}, "
                                     f"writer received {list(W.shape)}")
                stats["ef"] += 1
            elif a.ef and H_t is not None:                              
                kp = quantize_matrix_k(W, K_t, group=g, niter=a.niter, H=H_t.to(dev))
                stats["ef"] += 1
            else:                                                       
                kp = quantize_matrix_k(W, K_t, group=g, niter=a.niter)
                stats["df"] += 1
            if a.lowrank and W.dim() == 2:                              
                U, Vrow = lowrank_residual_svd(W, kp, a.lr_rank)
                adapters[name] = (U.cpu(), Vrow.cpu())
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            nb = data.shape[-1] // QK_SUPER
            byte_shape = list(data.shape[:-1]) + [nb * bpb_t]
            raw = np.frombuffer(pack_t(kp), dtype=np.uint8).reshape(byte_shape)
            orig_add(name, raw, raw_dtype=tqkp_t)
            stats["q"] += 1
            if a.kmap:                                                  
                kmeta.append({"name": name, "K": int(K_t), "shape": list(data.shape),
                              "numel": int(np.prod(data.shape)), "bpw": round(bpb_t * 8.0 / QK_SUPER, 4)})
            _tag = ("TQ1PA" if a.asym else
                    (f"TQ{K_t}P_Q4K6" if a.scale == "q4k6" else f"TQ{K_t}P"))
            print(f"[q {stats['q']}] {name} {tuple(data.shape)} -> {_tag}", file=sys.stderr, flush=True)
        elif (raw_dtype in _FLOAT_DT and _is_target(name, data.ndim)
              and data.dtype in (np.float16, np.float32)):
            raise SystemExit(
                f"quantizable tensor {name!r} has input dimension {data.shape[-1]}, which is not "
                f"a multiple of the TQ super-block {QK_SUPER}; refusing to copy it as FP silently")
        else:
            orig_add(name, tensor, raw_shape, raw_dtype, **kw)
            stats["c"] += 1

    model.gguf_writer.add_tensor = hooked_add
    if pending_cpu is not None:

        
        _prepare_tensors = model.prepare_tensors

        def prepare_tensors_parallel():
            try:
                _prepare_tensors()
                _flush_cpu_pending()
            except BaseException:

                if pending_cpu is not None:
                    pending_cpu._executor.shutdown(wait=True, cancel_futures=True)
                if cpu_spool is not None:
                    cpu_spool.cleanup()
                raise

        model.prepare_tensors = prepare_tensors_parallel
    try:
        model.write()
    finally:
        if cpu_spool is not None:
            cpu_spool.cleanup()
        if moe_kp_dir is not None:
            shutil.rmtree(moe_kp_dir, ignore_errors=True)
    print(f"[convert_direct] done: {a.output} | quantized {stats['q']}, copied {stats['c']} "
          f"| type id {int(tqkp)} | bpw {bpb*8/QK_SUPER:.4f}", file=sys.stderr)
    if a.ef:                                                          
        print(f"[ef] EF-quantizados: {stats['ef']} ; data-free-fallback: {stats['df']} ; "
              f"H coletados: {n_H_collected} (mapeados p/ GGUF: {n_H_mapped})", file=sys.stderr)
    if a.regroup_mlp:

        
        
        if regroup_stats["rows"] != 2 * regroup_stats["down"]:
            raise SystemExit(
                f"--regroup-mlp permuted {regroup_stats['down']} ffn_down but "
                f"{regroup_stats['rows']} gate/up rows (expected {2 * regroup_stats['down']}). The MLP "
                f"permutation symmetry requires the pair; this GGUF would be numerically WRONG. "
                f"Likely a fused gate_up architecture.")
        print(f"[regroup] ffn_down regrouped: {regroup_stats['down']} ; "
              f"gate/up row-permuted: {regroup_stats['rows']}", file=sys.stderr)
    if a.lowrank:                                                     
        if not adapters:
            raise SystemExit("--lowrank requested but no 2-D target linear was found to adapt")
        ap_out = (a.output[:-5] if a.output.endswith(".gguf") else a.output) + ".lora.gguf"

        
        write_lora_adapter_gguf(adapters, ap_out, arch=str(model.gguf_writer.arch))
        print(f"[lowrank] adapter (r={a.lr_rank}, fp16): {ap_out} | {len(adapters)} linears | "
              f"lr_bpw {lr_bpw(adapters):.4f}", file=sys.stderr)
    if a.kmap:                                                        
        tot_numel = sum(m["numel"] for m in kmeta)
        mean_bpw = (sum(m["numel"] * m["bpw"] for m in kmeta) / tot_numel) if tot_numel else None
        hist: dict = {}
        for m in kmeta:
            hist[m["K"]] = hist.get(m["K"], 0) + 1
        meta = {"_meta": {
            "model": str(a.hf_dir), "output": a.output, "kmap_arg": a.kmap, "group": g,
            "scale": a.scale, "K_fallback": a.K, "ef": bool(a.ef), "rot": bool(a.rot),
            "quantized_tensors": len(kmeta), "tensors_per_K": {int(k): int(v) for k, v in sorted(hist.items())},
            "bpw_mean_quantized": (round(mean_bpw, 4) if mean_bpw is not None else None),
            "per_tensor": kmeta,
            "note": "mixed-K packed (#G4). bpw is the honest real packed number per tensor "
                    "(2K + 16K/group bpw; 4.125@K2-g256, 6.1875@K3-g256), param-weighted for the mean.",
        }}
        meta_path = dump_bench(a.output + ".meta.json", meta, ncalib=a.ncalib,
                               backend=BACKEND_GGUF, ef=bool(a.ef), indent=2)
        hist_s = " ".join(f"K{k}:{n}t" for k, n in sorted(hist.items()))
        print(f"[kmap] mixed-K done: {len(kmeta)} tensors ({hist_s}) | mean bpw "
              f"{mean_bpw:.4f} | _meta -> {meta_path}", file=sys.stderr)

    

    

    if getattr(a, "quant_vision", False):
        try:
            arch_v = get_model_architecture(hparams, ModelType.MMPROJ)
            model_v_class = get_model_class(arch_v, mmproj=True)
        except Exception as e:                 
            raise SystemExit(
                f"--quant-vision: could not resolve an mmproj (vision) model class for this checkpoint "
                f"({type(e).__name__}: {e}). Is it a vision VLM supported by convert_hf_to_gguf.py "
                f"--mmproj? (This flag needs the vision tower; text-only models have no mmproj.)")
        base = a.output[:-5] if a.output.endswith(".gguf") else a.output
        mmproj_out = base + ".mmproj.gguf"
        model_v = model_v_class(Path(a.hf_dir), gguf.LlamaFileType.MOSTLY_F16,
                                Path(mmproj_out), eager=True)
        print(f"[convert_direct] mmproj pass: arch={arch_v} K={a.K} group={g} -> {mmproj_out}",
              file=sys.stderr, flush=True)
        v_orig_add = model_v.gguf_writer.add_tensor
        vstats = {"q": 0, "c": 0}

        def hooked_add_vision(name, tensor, raw_shape=None, raw_dtype=None, **kw):
            data = np.asarray(tensor)
            if (raw_dtype in _FLOAT_DT and _is_target(name, data.ndim)
                    and data.dtype in (np.float16, np.float32)
                    and data.shape[-1] % QK_SUPER == 0):
                W = torch.from_numpy(data.astype(np.float32)).to(dev)
                if W.dim() == 3:                                   
                    E, out, inn = W.shape
                    kp = quantize_matrix_k(W.reshape(E * out, inn), a.K, group=g, niter=a.niter, asym=a.asym)
                else:
                    kp = quantize_matrix_k(W, a.K, group=g, niter=a.niter, asym=a.asym)
                if dev.startswith("cuda"):
                    torch.cuda.synchronize()
                nb = data.shape[-1] // QK_SUPER
                byte_shape = list(data.shape[:-1]) + [nb * bpb]
                raw = np.frombuffer(_pack(kp), dtype=np.uint8).reshape(byte_shape)
                v_orig_add(name, raw, raw_dtype=tqkp)
                vstats["q"] += 1
                _tag = ("TQ1PA" if a.asym else
                        (f"TQ{a.K}P_Q4K6" if a.scale == "q4k6" else f"TQ{a.K}P"))
                print(f"[qv {vstats['q']}] {name} {tuple(data.shape)} -> {_tag}", file=sys.stderr, flush=True)
            else:
                v_orig_add(name, tensor, raw_shape, raw_dtype, **kw)
                vstats["c"] += 1

        model_v.gguf_writer.add_tensor = hooked_add_vision
        model_v.write()
        print(f"[convert_direct] mmproj done: {model_v.fname_out} | quantized {vstats['q']}, "
              f"copied {vstats['c']} | type id {int(tqkp)} | bpw {bpb*8/QK_SUPER:.4f}", file=sys.stderr)

    return 0

if __name__ == "__main__":
    raise SystemExit(main())
