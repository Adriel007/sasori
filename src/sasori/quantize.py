from __future__ import annotations

import torch
import torch.nn as nn

from .reconstruct import quantize_matrix
from .linear import DualTernaryLinear

__all__ = ["quantize_model_", "materialize_model_", "QuantStats"]

_ROUTER_LEAVES = ("gate", "router", "gating")
_EXPERT_LEAVES = ("gate_up_proj", "down_proj", "gate_proj", "up_proj")

class QuantStats:
    def __init__(self):
        self.n_linear = 0
        self.n_expert_mats = 0
        self.nrmse_sum = 0.0

    @property
    def n(self) -> int:
        return self.n_linear + self.n_expert_mats

    @property
    def mean_nrmse(self) -> float:
        return self.nrmse_sum / max(self.n, 1)

    def __repr__(self) -> str:
        return (f"QuantStats(linear={self.n_linear}, expert_mats={self.n_expert_mats}, "
                f"mean_nrmse={self.mean_nrmse:.4f})")

def materialize_model_(model, on: bool = True) -> int:
    n = 0
    for mod in model.modules():
        if isinstance(mod, DualTernaryLinear):
            mod.materialize_(on)
            n += 1
    return n

def _is_target_linear(leaf: str, mod: nn.Linear) -> bool:
    return (leaf != "lm_head" and leaf not in _ROUTER_LEAVES
            and min(mod.weight.shape) >= 64)

@torch.no_grad()
def quantize_model_(model, group: int = 128, niter: int = 50, lam: float = 1e-2,
                    outlier_frac: float = 0.0, verbose: bool = False) -> QuantStats:
    st = QuantStats()

    for parent_name, parent in model.named_modules():
        for leaf, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and _is_target_linear(leaf, child):
                ql = DualTernaryLinear.from_linear(child, group=group, niter=niter, lam=lam,
                                                   outlier_frac=outlier_frac)
                w, wh = child.weight.data.float(), ql.dequantized_weight().float()
                st.nrmse_sum += ((w - wh).norm() / w.norm().clamp(min=1e-9)).item()
                setattr(parent, leaf, ql)
                st.n_linear += 1
                if verbose and st.n_linear % 50 == 0:
                    print(f"  quantized {st.n_linear} linears (last {parent_name}.{leaf})", flush=True)

    for name, p in model.named_parameters():                  
        leaf = name.split(".")[-1]
        if p.dim() == 3 and "experts" in name and leaf in _EXPERT_LEAVES:
            for e in range(p.shape[0]):
                dp = quantize_matrix(p.data[e], group=group, niter=niter, lam=lam,
                                     outlier_frac=outlier_frac)
                wh = dp.dequantize(p.dtype)
                st.nrmse_sum += ((p.data[e].float() - wh.float()).norm()
                                 / p.data[e].float().norm().clamp(min=1e-9)).item()
                p.data[e] = wh
                st.n_expert_mats += 1
            if verbose:
                print(f"  quantized MoE experts {name}: {p.shape[0]} matrices "
                      f"(expert-mats so far {st.n_expert_mats})", flush=True)
    return st
