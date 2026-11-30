
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_SCRIPTS_DIR), "src")
for _p in (_SRC, _SCRIPTS_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

def bpw_of(K: int, group: int = 256) -> float:
    return (K * (256 // 4) + K * (256 // group) * 2) * 8.0 / 256.0

_BPW_G256 = {2: bpw_of(2, 256), 3: bpw_of(3, 256)}

def _n_hi(n_layers: int, frac: float) -> int:
    if not (0.0 <= frac <= 1.0):
        raise ValueError(f"frac must be in [0,1], got {frac}")
    if n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")
    return max(0, min(n_layers, int(round(frac * n_layers))))

def kmap_from_hi(n_layers: int, hi: set[int], k_hi: int = 3, k_lo: int = 2) -> dict[int, int]:
    return {i: (k_hi if i in hi else k_lo) for i in range(n_layers)}

def sqnr_policy(sqnr_by_layer: dict[int, float], frac: float = 0.5,
                k_hi: int = 3, k_lo: int = 2) -> dict[int, int]:
    n = len(sqnr_by_layer)
    if set(sqnr_by_layer) != set(range(n)):
        raise ValueError(f"sqnr_by_layer must cover layers 0..{n - 1}, got keys {sorted(sqnr_by_layer)}")
    n_hi = _n_hi(n, frac)
    order = sorted(range(n), key=lambda i: (sqnr_by_layer[i], i))   
    return kmap_from_hi(n, set(order[:n_hi]), k_hi, k_lo)

def random_policy(n_layers: int, seed: int, frac: float = 0.5,
                  k_hi: int = 3, k_lo: int = 2) -> dict[int, int]:
    n_hi = _n_hi(n_layers, frac)
    idx = list(range(n_layers))
    random.Random(seed).shuffle(idx)
    return kmap_from_hi(n_layers, set(idx[:n_hi]), k_hi, k_lo)

def uniform_policy(n_layers: int, K: int) -> dict[int, int]:
    return {i: K for i in range(n_layers)}

def kmap_bpw(kmap: dict[int, int], group: int = 256) -> float:
    if not kmap:
        return 0.0
    return sum(bpw_of(K, group) for K in kmap.values()) / len(kmap)

def kmap_hist(kmap: dict[int, int]) -> dict[int, int]:
    h: dict[int, int] = {}
    for K in kmap.values():
        h[K] = h.get(K, 0) + 1
    return {k: h[k] for k in sorted(h)}

def n_layers_from_config(hf_dir: str) -> int:
    with open(os.path.join(hf_dir, "config.json")) as f:
        cfg = json.load(f)
    for key in ("num_hidden_layers", "n_layer", "n_layers", "num_layers"):
        if isinstance(cfg.get(key), int):
            return int(cfg[key])
    tc = cfg.get("text_config") or {}
    for key in ("num_hidden_layers", "n_layer"):
        if isinstance(tc.get(key), int):
            return int(tc[key])
    raise RuntimeError(f"could not read num_hidden_layers from {hf_dir}/config.json")

_LAYER_RE = __import__("re").compile(r"(?:blk|layers|h|blocks)\.(\d+)")

def _layer_index_of(name: str):
    m = _LAYER_RE.search(name)
    return int(m.group(1)) if m else None

def measure_layer_sqnr(model, device, prompt_ids, probe_K: int = 2, group: int = 256) -> dict[int, float]:
    import torch

    from sasori.predict_k import _find_decoder_layers, _target_linears
    from sasori.reconstruct import quantize_matrix_k

    layers = _find_decoder_layers(model)
    n = len(layers)
    cap: dict[str, "torch.Tensor"] = {}

    def _hook(_m, _i, out):
        cap["h"] = (out[0] if isinstance(out, (tuple, list)) else out).detach().float()

    handle = layers[-1].register_forward_hook(_hook)          

    by_layer: dict[int, list] = {}
    for name, mod in _target_linears(model):
        li = _layer_index_of(name)
        if li is not None:
            by_layer.setdefault(li, []).append((name, mod))
    missing = [i for i in range(n) if i not in by_layer]
    if missing:
        print(f"[make_kmap] WARN layers with no target Linear (kept K_lo): {missing}", file=sys.stderr)

    try:
        with torch.no_grad():
            fp: list = []
            sig = 0.0
            for ids in prompt_ids:                            
                cap.clear()
                model(ids)
                h = cap["h"]
                fp.append(h.to("cpu"))
                sig += float(h.pow(2).sum().item())

            sqnr: dict[int, float] = {}
            for li in range(n):
                mods = by_layer.get(li, [])
                if not mods:
                    sqnr[li] = float("inf")                    
                    continue
                saved = [(m, m.weight.data) for _, m in mods]
                for _, m in mods:                             
                    w = m.weight.data
                    kp = quantize_matrix_k(w.detach().float(), probe_K, group=group)
                    m.weight.data = kp.dequantize(w.dtype)
                try:
                    err = 0.0
                    for j, ids in enumerate(prompt_ids):
                        cap.clear()
                        model(ids)
                        err += float((fp[j] - cap["h"].to("cpu")).pow(2).sum().item())
                finally:
                    for m, w in saved:
                        m.weight.data = w
                sqnr[li] = 10.0 * math.log10(sig / err) if err > 0.0 else float("inf")
    finally:
        handle.remove()
    return sqnr

def _load_model(hf_dir: str, device: str | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(hf_dir, trust_remote_code=True)
    try:                                                       
        model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.to(dev).eval()
    return model, tok, dev

def sqnr_kmap_for_dir(hf_dir: str, task: str = "math", n_prompts: int = 24, frac: float = 0.5,
                      probe_K: int = 2, group: int = 256, device: str | None = None,
                      k_hi: int = 3, k_lo: int = 2):
    from sasori.predict_k import _PROMPTS
    if task not in _PROMPTS:
        raise ValueError(f"no prompt bank for task {task!r}; have {sorted(_PROMPTS)}")
    model, tok, dev = _load_model(hf_dir, device)
    bank = _PROMPTS[task]
    sel = [bank[i % len(bank)] for i in range(n_prompts)]
    prompt_ids = [tok(p, return_tensors="pt", truncation=True, max_length=64).input_ids.to(dev)
                  for p in sel]
    sqnr = measure_layer_sqnr(model, dev, prompt_ids, probe_K=probe_K, group=group)
    return sqnr_policy(sqnr, frac=frac, k_hi=k_hi, k_lo=k_lo), sqnr

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a per-layer K-map (layer->K in {2,3}) for convert_direct --kmap")
    ap.add_argument("hf_dir")
    ap.add_argument("-o", "--output", required=True, help="output kmap JSON (pure {layer:K})")
    ap.add_argument("--policy", required=True, choices=["sqnr", "random", "allk2", "allk3"])
    ap.add_argument("--frac", type=float, default=0.5, help="fraction of layers at K_hi (sqnr/random); default 0.5")
    ap.add_argument("--seed", type=int, default=0, help="(random) RNG seed for the layer choice")
    ap.add_argument("--k-hi", type=int, default=3, dest="k_hi", choices=[2, 3])
    ap.add_argument("--k-lo", type=int, default=2, dest="k_lo", choices=[2, 3])
    ap.add_argument("--task", default="math", help="(sqnr) prompt bank for the SQNR probe (default math)")
    ap.add_argument("--n-prompts", type=int, default=24, dest="n_prompts", help="(sqnr) prompts for the probe")
    ap.add_argument("--probe-k", type=int, default=2, dest="probe_k", help="(sqnr) K of the sensitivity probe (default 2)")
    ap.add_argument("--group", type=int, default=256, help="scale group (must match the convert_direct --group)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)

    if a.k_hi <= a.k_lo:
        raise SystemExit(f"--k-hi ({a.k_hi}) must be > --k-lo ({a.k_lo})")

    sqnr = None
    if a.policy == "sqnr":
        kmap, sqnr = sqnr_kmap_for_dir(
            a.hf_dir, task=a.task, n_prompts=a.n_prompts, frac=a.frac, probe_K=a.probe_k,
            group=a.group, device=a.device, k_hi=a.k_hi, k_lo=a.k_lo)
    else:
        n = n_layers_from_config(a.hf_dir)
        if a.policy == "random":
            kmap = random_policy(n, a.seed, frac=a.frac, k_hi=a.k_hi, k_lo=a.k_lo)
        elif a.policy == "allk2":
            kmap = uniform_policy(n, 2)
        else:                                                  
            kmap = uniform_policy(n, 3)

    hist = kmap_hist(kmap)
    bpw = kmap_bpw(kmap, a.group)
    meta = {
        "_meta": {
            "hf_dir": a.hf_dir, "policy": a.policy, "frac": a.frac, "seed": a.seed,
            "k_hi": a.k_hi, "k_lo": a.k_lo, "group": a.group, "n_layers": len(kmap),
            "layers_per_K": hist, "bpw_matched": round(bpw, 4),
            "note": f"layer-keyed K-map; convert_direct resolves blk.<i> -> K. bpw is the honest "
                    f"packed number at group={a.group} (2K + 2K*256/group over 256 weights). "
                    "sqnr/random at equal frac are bpw-matched.",
        }
    }
    if sqnr is not None:
        meta["_meta"]["probe_k"] = a.probe_k
        meta["_meta"]["task"] = a.task
        meta["_meta"]["sqnr_db_by_layer"] = {int(i): (None if math.isinf(s) else round(s, 3))
                                             for i, s in sorted(sqnr.items())}

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "w") as f:                             
        json.dump({str(k): int(v) for k, v in sorted(kmap.items())}, f, indent=0)
    with open(a.output + ".meta.json", "w") as f:             
        json.dump(meta, f, indent=2)

    hist_s = " ".join(f"K{k}:{n}L" for k, n in hist.items())
    print(f"[make_kmap] {a.policy}: {len(kmap)} layers -> {hist_s} | bpw(g{a.group})={bpw:.4f} "
          f"-> {a.output}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
