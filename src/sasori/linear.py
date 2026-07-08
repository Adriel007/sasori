from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .reconstruct import DualPlane, quantize_matrix

__all__ = ["DualTernaryLinear"]

class DualTernaryLinear(nn.Module):
    def __init__(
        self,
        codes1: Tensor,
        codes2: Tensor,
        scale1: Tensor,
        scale2: Tensor,
        group: int,
        in_features: int,
        out_features: int,
        bias: Tensor | None = None,
        compute_dtype: torch.dtype = torch.float32,
        outlier_idx: Tensor | None = None,
        outlier_val: Tensor | None = None,
    ):
        super().__init__()
        self.register_buffer("codes1", codes1.to(torch.int8))
        self.register_buffer("codes2", codes2.to(torch.int8))
        self.register_buffer("scale1", scale1.to(torch.float16))
        self.register_buffer("scale2", scale2.to(torch.float16))
        self.group = int(group)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.compute_dtype = compute_dtype
        
        self.register_buffer("outlier_idx", outlier_idx if outlier_idx is not None else torch.zeros(0, dtype=torch.int64))
        self.register_buffer("outlier_val", outlier_val if outlier_val is not None else torch.zeros(0, dtype=torch.float16))
        if bias is not None:
            self.register_buffer("bias", bias.clone())
        else:
            self.bias = None
        
        self.materialize = False
        self._weight_cache: Tensor | None = None

    @classmethod
    def from_linear(
        cls, lin: nn.Linear, group: int = 128, niter: int = 50, lam: float = 1e-2, outlier_frac: float = 0.0
    ) -> "DualTernaryLinear":
        dp = quantize_matrix(lin.weight.data, group=group, niter=niter, lam=lam, outlier_frac=outlier_frac)
        return cls(
            dp.codes1, dp.codes2, dp.scale1, dp.scale2, dp.group,
            in_features=lin.in_features, out_features=lin.out_features,
            bias=lin.bias.data if lin.bias is not None else None,
            compute_dtype=lin.weight.dtype,
            outlier_idx=dp.outlier_idx, outlier_val=dp.outlier_val,
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        
        for nm in ("outlier_idx", "outlier_val"):
            key = prefix + nm
            if key in state_dict and getattr(self, nm).shape != state_dict[key].shape:
                self.register_buffer(nm, state_dict[key].clone())
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def dual_plane(self) -> DualPlane:
        oi = self.outlier_idx if self.outlier_idx.numel() > 0 else None
        ov = self.outlier_val if self.outlier_val.numel() > 0 else None
        return DualPlane(self.codes1, self.codes2, self.scale1.float(), self.scale2.float(),
                         self.group, outlier_idx=oi, outlier_val=ov)

    def dequantized_weight(self) -> Tensor:
        return self.dual_plane().dequantize(self.compute_dtype)

    def materialize_(self, on: bool = True) -> "DualTernaryLinear":
        self.materialize = on
        if not on:
            self._weight_cache = None
        return self

    def forward(self, x: Tensor) -> Tensor:
        if self.materialize:
            if (self._weight_cache is None or self._weight_cache.device != x.device
                    or self._weight_cache.dtype != x.dtype):
                self._weight_cache = self.dequantized_weight().to(x.device, x.dtype)
            w = self._weight_cache
        else:
            w = self.dequantized_weight().to(x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"group={self.group}, bias={self.bias is not None}")
