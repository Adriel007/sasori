from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .reconstruct import quantize_matrix_k

__all__ = ["collect_hessians", "quantize_model_data_aware_", "SKIP_LEAVES_DEFAULT"]

SKIP_LEAVES_DEFAULT = ("lm_head", "embed_tokens", "gate", "router", "gating")

_EXPERT_LEAVES = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")
_TARGET_MIN_DIM = 64

def _target_linears(model, skip_leaves: tuple[str, ...], min_dim: int) -> list[tuple[str, nn.Linear]]:
    return [(name, mod) for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear)
            and name.rsplit(".", 1)[-1] not in skip_leaves
            and min(mod.weight.shape) >= min_dim]

def _make_hook(acc: dict, name: str):
    def hook(_mod, inp):

        x = inp[0].reshape(-1, inp[0].shape[-1]).float()          
        g = x.t() @ x
        if name in acc:
            acc[name][0] += g
            acc[name][1] += x.shape[0]
        else:
            acc[name] = [g, x.shape[0]]
    return hook

@torch.no_grad()
def collect_hessians(
    model, tokenizer, texts: Sequence[str | Tensor], n_seqs: int = 128, max_length: int = 512,
    chunks: int = 1, target_min_dim: int = _TARGET_MIN_DIM,
    skip_leaves: tuple[str, ...] = SKIP_LEAVES_DEFAULT, device=None,
) -> dict[str, Tensor]:
    dev = device if device is not None else next(model.parameters()).device
    ids_list: list[Tensor] = []
    for t in list(texts)[:n_seqs]:
        if isinstance(t, Tensor):
            ids = t if t.dim() == 2 else t.reshape(1, -1)
            ids = ids[:, :max_length]
        else:
            if tokenizer is None:
                raise ValueError("`texts` contains strings but tokenizer=None; pass a tokenizer "
                                 "or pre-tokenized id Tensors")
            ids = tokenizer(t, return_tensors="pt", truncation=True,
                            max_length=max_length).input_ids
        ids_list.append(ids.to(dev))

    targets = _target_linears(model, skip_leaves, target_min_dim)
    model.eval()
    out: dict[str, Tensor] = {}
    for ci in range(max(1, int(chunks))):
        chunk = targets[ci::max(1, int(chunks))]
        if not chunk:
            continue
        acc: dict[str, list] = {}
        hooks = [mod.register_forward_pre_hook(_make_hook(acc, name)) for name, mod in chunk]
        try:
            for ids in ids_list:
                model(ids)
        finally:
            for h in hooks:
                h.remove()
        for name, (Hacc, cnt) in acc.items():
            out[name] = (Hacc / max(cnt, 1)).cpu()               
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out

@torch.no_grad()
def quantize_model_data_aware_(
    model, K: int, group: int, hessians: dict[str, Tensor],
    percdamp: float = 0.01, row_chunk: int = 65536,
) -> dict[str, int]:
    st = {"linear": 0, "ef": 0, "datafree": 0, "expert_mats": 0}
    for name, mod in _target_linears(model, SKIP_LEAVES_DEFAULT, _TARGET_MIN_DIM):
        W = mod.weight.data
        H = hessians.get(name)
        if H is None:
            kp = quantize_matrix_k(W.float(), K, group=group, row_chunk=row_chunk)
            st["datafree"] += 1
        else:
            kp = quantize_matrix_k(W.float(), K, group=group, H=H.to(W.device),
                                   percdamp=percdamp)
            st["ef"] += 1
        mod.weight.data.copy_(kp.dequantize(W.dtype))
        st["linear"] += 1
    for name, p in model.named_parameters():                     
        if p.dim() == 3 and "experts" in name and name.split(".")[-1] in _EXPERT_LEAVES:
            for e in range(p.shape[0]):
                p.data[e] = quantize_matrix_k(p.data[e].float(), K, group=group,
                                              row_chunk=row_chunk).dequantize(p.dtype)
                st["expert_mats"] += 1
    return st
