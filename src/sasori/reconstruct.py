from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch
from torch import Tensor

_CANDS: list[tuple[float, float]] = [(float(a), float(b)) for a in (-1, 0, 1) for b in (-1, 0, 1)]

@dataclass
class DualPlane:

    codes1: Tensor
    codes2: Tensor
    scale1: Tensor
    scale2: Tensor
    group: int
    outlier_idx: Tensor | None = None
    outlier_val: Tensor | None = None

    @property
    def shape(self) -> torch.Size:
        return self.codes1.shape

    @property
    def has_outliers(self) -> bool:
        return self.outlier_idx is not None and self.outlier_idx.numel() > 0

    def dequantize(self, dtype: torch.dtype = torch.float32) -> Tensor:
        g = self.group
        s1 = self.scale1.repeat_interleave(g, dim=1)          
        s2 = self.scale2.repeat_interleave(g, dim=1)
        wh = (s1 * self.codes1.to(self.scale1.dtype) + s2 * self.codes2.to(self.scale2.dtype)).contiguous()
        if self.has_outliers:
            flat = wh.view(-1)
            flat[self.outlier_idx] = self.outlier_val.to(flat.dtype)
        return wh.to(dtype)

@torch.no_grad()
def _twn_per_row(w: Tensor, thr_frac: float = 0.7) -> tuple[Tensor, Tensor]:
    a_row = w.abs().mean(dim=1, keepdim=True)
    t = torch.sign(w) * (w.abs() > thr_frac * a_row).to(w.dtype)
    cnt = t.abs().sum(dim=1, keepdim=True).clamp(min=1)
    scale = (w.abs() * t.abs()).sum(dim=1, keepdim=True) / cnt
    return t, scale.squeeze(1)

@torch.no_grad()
def _greedy2_rows(w: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    t1, a1 = _twn_per_row(w)
    r = w - a1.unsqueeze(1) * t1
    t2, a2 = _twn_per_row(r)
    return t1, a1, t2, a2

@torch.no_grad()
def _joint2_rows(
    w: Tensor, niter: int = 50, lam: float = 1e-2, tol: float = 1e-7
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    dev = w.device
    t1, a1, t2, a2 = _greedy2_rows(w)
    c1 = torch.tensor([p[0] for p in _CANDS], device=dev)     
    c2 = torch.tensor([p[1] for p in _CANDS], device=dev)
    prev: float | None = None
    for _ in range(niter):
        g11 = (t1 * t1).sum(1); g12 = (t1 * t2).sum(1); g22 = (t2 * t2).sum(1)
        b1 = (t1 * w).sum(1); b2 = (t2 * w).sum(1)
        det = (g11 + lam) * (g22 + lam) - g12 * g12
        det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        a1 = (b1 * (g22 + lam) - b2 * g12) / det
        a2 = (b2 * (g11 + lam) - b1 * g12) / det
        val = (a1.unsqueeze(0) * c1.unsqueeze(1) + a2.unsqueeze(0) * c2.unsqueeze(1)).unsqueeze(2)  
        idx = (w.unsqueeze(0) - val).pow_(2).argmin(dim=0)     
        t1 = c1[idx]; t2 = c2[idx]
        cur = (w - (a1.unsqueeze(1) * t1 + a2.unsqueeze(1) * t2)).pow(2).mean().item()
        if prev is not None and abs(prev - cur) < tol * max(prev, 1e-12):
            break
        prev = cur
    return t1, a1, t2, a2

@torch.no_grad()
def quantize_matrix(
    weight: Tensor, group: int = 128, niter: int = 50, lam: float = 1e-2, outlier_frac: float = 0.0
) -> DualPlane:
    w = weight.float()
    out, inn = w.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g
    wg = w.reshape(out * ng, g)
    t1, a1, t2, a2 = _joint2_rows(wg, niter=niter, lam=lam)
    dp = DualPlane(
        codes1=t1.reshape(out, inn).to(torch.int8),
        codes2=t2.reshape(out, inn).to(torch.int8),
        scale1=a1.reshape(out, ng).float(),
        scale2=a2.reshape(out, ng).float(),
        group=g,
    )
    if outlier_frac > 0:
        k = int(round(outlier_frac * w.numel()))
        if k > 0:
            thr = w.abs().flatten().kthvalue(w.numel() - k).values
            idx = (w.abs() >= thr).flatten().nonzero(as_tuple=False).squeeze(1)
            dp.outlier_idx = idx.to(torch.int64)
            dp.outlier_val = w.flatten()[idx].to(torch.float16)
    return dp

@dataclass
class KPlane:

    codes: list[Tensor]
    scales: list[Tensor]
    group: int
    outlier_idx: Tensor | None = None
    outlier_val: Tensor | None = None

    @property
    def K(self) -> int:
        return len(self.codes)

    @property
    def shape(self) -> torch.Size:
        return self.codes[0].shape

    @property
    def has_outliers(self) -> bool:
        return self.outlier_idx is not None and self.outlier_idx.numel() > 0

    @staticmethod
    def from_dualplane(dp: DualPlane) -> "KPlane":
        return KPlane(
            codes=[dp.codes1, dp.codes2],
            scales=[dp.scale1, dp.scale2],
            group=dp.group,
            outlier_idx=dp.outlier_idx,
            outlier_val=dp.outlier_val,
        )

    def dequantize(self, dtype: torch.dtype = torch.float32) -> Tensor:
        g = self.group
        wh = sum(
            s.repeat_interleave(g, dim=1) * c.to(s.dtype) for c, s in zip(self.codes, self.scales)
        ).contiguous()
        if self.has_outliers:
            flat = wh.view(-1)
            flat[self.outlier_idx] = self.outlier_val.to(flat.dtype)
        return wh.to(dtype)

@torch.no_grad()
def _joint_k_rows(
    w: Tensor, K: int, niter: int = 25, lam: float = 1e-2
) -> tuple[list[Tensor], list[Tensor]]:
    dev = w.device
    Ts: list[Tensor] = []
    As: list[Tensor] = []
    r = w.clone()
    for _ in range(K):                                           
        t, a = _twn_per_row(r)
        Ts.append(t)
        As.append(a)
        r = r - a.unsqueeze(1) * t
    cands = torch.tensor(list(itertools.product([-1.0, 0.0, 1.0], repeat=K)), device=dev)  
    eye = lam * torch.eye(K, device=dev)
    for _ in range(niter):
        T = torch.stack(Ts, 0)                                       
        G = torch.einsum("krn,jrn->rkj", T, T) + eye                 
        b = torch.einsum("krn,rn->rk", T, w)                         
        A = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)       
        val = torch.einsum("ck,rk->cr", cands, A)                    
        idx = (w.unsqueeze(0) - val.unsqueeze(2)).pow_(2).argmin(dim=0)   
        Ts = [cands[idx, k] for k in range(K)]
        As = [A[:, k] for k in range(K)]
    return Ts, As

@torch.no_grad()
def quantize_matrix_k(
    weight: Tensor, K: int, group: int = 128, niter: int = 25, lam: float = 1e-2,
    row_chunk: int = 0,
) -> KPlane:
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    w = weight.float()
    out, inn = w.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g
    wg = w.reshape(out * ng, g)
    nrows = wg.shape[0]
    if row_chunk and nrows > row_chunk:
        parts_T: list[list[Tensor]] = [[] for _ in range(K)]
        parts_A: list[list[Tensor]] = [[] for _ in range(K)]
        for s in range(0, nrows, row_chunk):
            ts, as_ = _joint_k_rows(wg[s:s + row_chunk], K, niter=niter, lam=lam)
            for k in range(K):
                parts_T[k].append(ts[k]); parts_A[k].append(as_[k])
        Ts = [torch.cat(parts_T[k], 0) for k in range(K)]
        As = [torch.cat(parts_A[k], 0) for k in range(K)]
    else:
        Ts, As = _joint_k_rows(wg, K, niter=niter, lam=lam)
    return KPlane(
        codes=[T.reshape(out, inn).to(torch.int8) for T in Ts],
        scales=[A.reshape(out, ng).float() for A in As],
        group=g,
    )
