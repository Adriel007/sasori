from __future__ import annotations

import re
import statistics

import torch

__all__ = ["select_rotation", "werr_late"]

@torch.no_grad()
def _werr_H(W: torch.Tensor, Wh: torch.Tensor, H: torch.Tensor) -> float:
    D = (W - Wh).float()
    return ((D @ H.float()) * D).sum().double().item()

def _late_target_names(model, H_keys, late_frac: float):
    idxs = []
    for k in H_keys:
        m = re.search(r"\.layers\.(\d+)\.", k)
        if m:
            idxs.append(int(m.group(1)))
    if not idxs:
        return list(H_keys)                              
    n_layers = max(idxs) + 1
    thr = (1.0 - late_frac) * n_layers
    out = []
    for k in H_keys:
        m = re.search(r"\.layers\.(\d+)\.", k)
        if m and int(m.group(1)) >= thr:
            out.append(k)
    return out or list(H_keys)

@torch.no_grad()
def werr_late(model, tokenizer, calib_texts, K=2, group=256, late_frac=0.334,
              percdamp=0.01, ncalib=None, hchunks=1):
    from .calibrate import collect_hessians
    from .reconstruct import quantize_matrix_k
    n_seqs = ncalib if ncalib is not None else len(list(calib_texts))
    Hs = collect_hessians(model, tokenizer, calib_texts, n_seqs=n_seqs, chunks=hchunks)
    names = _late_target_names(model, list(Hs.keys()), late_frac)
    by = dict(model.named_modules())
    per = {}
    for name in names:
        mod = by.get(name)
        if mod is None:
            continue
        W = mod.weight.data.float()
        H = Hs[name].to(W.device)
        Wh = quantize_matrix_k(W, K, group=group, H=H, percdamp=percdamp).dequantize(W.dtype).float()
        per[name] = _werr_H(W, Wh, H)
    med = statistics.median(per.values()) if per else float("inf")
    return med, per

@torch.no_grad()
def _kurt_ratio_diag(model, tokenizer, calib_texts, n_calib):
    try:
        from .analyze import extract_features
        feats = extract_features(model, tokenizer, list(calib_texts)[:n_calib],
                                 n_calib=n_calib, measure_sqnr=False)
        return feats.get("act", {}).get("kurt_ratio_ffn_over_residual")
    except Exception as e:                               
        return f"unavailable: {type(e).__name__}: {e}"

def select_rotation(model_dir: str, device: str | None = None, n_prompts: int = 24,
                    K: int = 2, group: int = 256, seed: int = 0, late_frac: float = 0.334,
                    r2_on: bool = True, ncalib: int | None = None, task: str = "math",
                    calib_texts=None, mr_mode: str = "stored", signs: bool = False,
                    hchunks: int = 1) -> dict:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:
        raise ImportError("select_rotation needs transformers + torch") from e
    from .rotate import fuse_rotation_, fuse_rotB_

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)

    if calib_texts is None:
        try:                                             
            from .predict_k import _PROMPTS
            bank = _PROMPTS.get(task) or _PROMPTS["math"]
            calib_texts = [bank[i % len(bank)] for i in range(n_prompts)]
        except Exception:
            from .analyze import _wikitext_texts
            calib_texts = _wikitext_texts(n_prompts, 512, tok)
    ncalib = ncalib if ncalib is not None else len(calib_texts)

    def _load():
        try:
            m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                     trust_remote_code=True)
        except TypeError:                                
            m = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16,
                                                     trust_remote_code=True)
        return m.to(dev).eval()

    m = _load()
    fuse_rotation_(m, seed=seed, r2_on=r2_on, dev=dev)
    werr_a, per_a = werr_late(m, tok, calib_texts, K=K, group=group, late_frac=late_frac,
                              ncalib=ncalib, hchunks=hchunks)
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m = _load()
    meta_b = fuse_rotB_(m, seed=seed, r2_on=r2_on, dev=dev, signs=signs, mr_mode=mr_mode,
                        install_online_hook=True)
    werr_b, per_b = werr_late(m, tok, calib_texts, K=K, group=group, late_frac=late_frac,
                              ncalib=ncalib, hchunks=hchunks)
    for h in meta_b.get("handles", []):
        h.remove()
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m = _load()
    kurt = _kurt_ratio_diag(m, tok, calib_texts, ncalib)
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    choice = "rotA" if werr_a <= werr_b else "rotB"
    hi, lo = max(werr_a, werr_b), min(werr_a, werr_b)
    margin = round((hi - lo) / hi, 4) if hi > 0 and hi != float("inf") else 0.0
    return {
        "choice": choice,
        "werr_rotA": werr_a, "werr_rotB": werr_b,
        "kurt_ratio": kurt,                              
        "margin": margin,                               
        "per_layer_rotA": per_a, "per_layer_rotB": per_b,
        "_meta": {
            "model_dir": model_dir, "K": K, "group": group, "seed": seed, "late_frac": late_frac,
            "n_calib": ncalib, "task": task, "mr_mode": mr_mode, "signs": bool(signs), "device": dev,
            "rule": "argmin(werr_late) — no cravated threshold (#9/#12); kurt_ratio is diagnostic only",
            "down_H_factorization": meta_b.get("down_H"),
            "caveat": ("the werr proxy was a WEAK eval predictor in one round (R7-3); if |margin| is "
                       "small or the argmin does not match the expected arm, confirm by gsm8k of both "
                       "arms (scripts/rd_rotb_validate.py --eval)."),
        },
    }
