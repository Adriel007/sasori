from __future__ import annotations

import itertools
import os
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

_TWN_THR_DEFAULT = float(os.environ.get("SASORI_TWN_THR", "0.7"))

@torch.no_grad()
def _twn_per_row(w: Tensor, thr_frac: float = _TWN_THR_DEFAULT) -> tuple[Tensor, Tensor]:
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
    offsets: list[Tensor] | None = None
    outlier_idx: Tensor | None = None
    outlier_val: Tensor | None = None
    salient: Tensor | None = None
    ef_used: bool = False

    @property
    def K(self) -> int:
        return len(self.codes)

    @property
    def shape(self) -> torch.Size:
        return self.codes[0].shape

    @property
    def has_outliers(self) -> bool:
        return self.outlier_idx is not None and self.outlier_idx.numel() > 0

    @property
    def has_offsets(self) -> bool:
        return self.offsets is not None and any(o is not None for o in self.offsets)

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
        if self.has_offsets:                                     
            for off in self.offsets:
                if off is not None:
                    wh = wh + off.repeat_interleave(g, dim=1).to(wh.dtype)
        if self.has_outliers:
            flat = wh.view(-1)
            flat[self.outlier_idx] = self.outlier_val.to(flat.dtype)
        return wh.to(dtype)

@torch.no_grad()
def _joint_k_rows(
    w: Tensor, K: int, niter: int = 25, lam: float = 1e-2,
    tol: float = 0.0, loss_out: list | None = None,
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
    prev_mse: float | None = None
    prev_idx: Tensor | None = None
    for _ in range(niter):
        T = torch.stack(Ts, 0)                                       
        G = torch.einsum("krn,jrn->rkj", T, T) + eye                 
        b = torch.einsum("krn,rn->rk", T, w)                         
        A = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)       
        val = torch.einsum("ck,rk->cr", cands, A)                    
        idx = (w.unsqueeze(0) - val.unsqueeze(2)).pow_(2).argmin(dim=0)   
        Ts = [cands[idx, k] for k in range(K)]

        
        T_refit = torch.stack(Ts, 0)
        G_refit = torch.einsum("krn,jrn->rkj", T_refit, T_refit) + eye
        b_refit = torch.einsum("krn,rn->rk", T_refit, w)
        A_refit = torch.linalg.solve(G_refit, b_refit.unsqueeze(-1)).squeeze(-1)
        As = [A_refit[:, k] for k in range(K)]
        if tol > 0.0 or loss_out is not None:
            recon = sum(As[k].unsqueeze(1) * Ts[k] for k in range(K))
            mse = (w - recon).pow(2).mean().item()
            if loss_out is not None:
                changed = 1.0 if prev_idx is None else (idx != prev_idx).float().mean().item()
                loss_out.append({"mse": mse, "changed_frac": changed})
                prev_idx = idx
            if tol > 0.0 and prev_mse is not None and abs(prev_mse - mse) < tol * max(prev_mse, 1e-12):
                break
            prev_mse = mse
    return Ts, As

@torch.no_grad()
def _wls_alpha_mu(
    w: Tensor, t: Tensor, s: Tensor | None, lam: float
) -> tuple[Tensor, Tensor]:
    tt = t * t
    if s is None:
        rows, n = w.shape
        S0 = w.new_full((rows,), float(n))
        St = t.sum(1); Stt = tt.sum(1)
        Sw = w.sum(1); Stw = (t * w).sum(1)
    else:
        S0 = s.sum(1)
        St = (s * t).sum(1); Stt = (s * tt).sum(1)
        Sw = (s * w).sum(1); Stw = (s * t * w).sum(1)
    Stt_r = Stt + lam
    det = Stt_r * S0 - St * St
    det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)   
    alpha = (S0 * Stw - St * Sw) / det
    mu = (Stt_r * Sw - St * Stw) / det
    return alpha, mu

@torch.no_grad()
def _asym1_rows(
    w: Tensor, s: Tensor | None = None, niter: int = 25, lam: float = 1e-2, tol: float = 0.0,
) -> tuple[Tensor, Tensor, Tensor]:
    rows, n = w.shape
    if s is None:
        mu = w.mean(1)
    else:
        mu = (s * w).sum(1) / s.sum(1).clamp(min=1e-12)
    t, alpha = _twn_per_row(w - mu.unsqueeze(1))                 
    prev_mse: float | None = None
    prev_t: Tensor | None = None
    for _ in range(niter):
        r = w - mu.unsqueeze(1)                                  
        a = alpha.unsqueeze(1)
        errs = torch.stack([(r + a).pow(2), r.pow(2), (r - a).pow(2)], dim=0)   
        t = errs.argmin(dim=0).to(w.dtype) - 1.0
        if prev_t is not None and torch.equal(t, prev_t):
            break                                               
        alpha, mu = _wls_alpha_mu(w, t, s, lam)                 
        diff = (w - (alpha.unsqueeze(1) * t + mu.unsqueeze(1))).pow(2)
        mse = (diff if s is None else s * diff).mean().item()
        if tol > 0.0 and prev_mse is not None and abs(prev_mse - mse) < tol * max(prev_mse, 1e-12):
            prev_t = t
            break
        prev_mse = mse
        prev_t = t
    neg = alpha < 0                                              
    alpha = alpha.abs()
    t = torch.where(neg.unsqueeze(1), -t, t)
    return t, alpha, mu

@torch.no_grad()
def _quantize_asym1(
    w: Tensor, g: int, ng: int, H: Tensor | None = None,
    niter: int = 25, lam: float = 1e-2, tol: float = 0.0,
) -> KPlane:
    out, inn = w.shape
    wg = w.reshape(out * ng, g)
    if H is not None:
        s_diag = torch.diagonal(H).to(device=w.device, dtype=w.dtype)   
        s_wg = s_diag.reshape(ng, g).repeat(out, 1)                     
    else:
        s_wg = None
    t, alpha, mu = _asym1_rows(wg, s_wg, niter=niter, lam=lam, tol=tol)
    return KPlane(
        codes=[t.reshape(out, inn).to(torch.int8)],
        scales=[alpha.reshape(out, ng).float()],
        offsets=[mu.reshape(out, ng).float()],
        group=g,
    )

@torch.no_grad()
def _gptq_error_feedback_asym1(
    w: Tensor, g: int, ng: int, H: Tensor, percdamp: float = 0.01,
    niter: int = 25, lam: float = 1e-2, blocksize: int = 128,
) -> KPlane:
    dev = w.device
    out, inn = w.shape
    wg = w.reshape(out * ng, g)
    _, alpha_r, mu_r = _asym1_rows(wg, None, niter=niter, lam=lam)   
    alpha = alpha_r.reshape(out, ng).to(device=dev, dtype=w.dtype)   
    mu = mu_r.reshape(out, ng).to(device=dev, dtype=w.dtype)
    codes = torch.zeros(out, inn, dtype=torch.int8, device=dev)

    Hd = H.to(torch.float64).clone()
    d0 = torch.diagonal(Hd)
    dead = d0 == 0
    if dead.any():
        Hd[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diagonal(Hd))
    di = torch.arange(inn, device=dev)
    Hd[di, di] += damp
    L = torch.linalg.cholesky(Hd)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True).to(w.dtype)      

    if blocksize < 1:
        raise ValueError(f"ef_block must be >= 1, got {blocksize}")
    Wwork = w.clone()

    for start in range(0, inn, blocksize):
        end = min(start + blocksize, inn)
        errors = []
        for c in range(start, end):
            gi = c // g
            alpha_c = alpha[:, gi]                                   
            mu_c = mu[:, gi]
            degen = alpha_c.abs() < 1e-12                            
            safe = torch.where(degen, torch.ones_like(alpha_c), alpha_c)
            t_c = ((Wwork[:, c] - mu_c) / safe).round().clamp_(-1.0, 1.0)
            t_c = torch.where(degen, torch.zeros_like(t_c), t_c)
            deq_c = mu_c + alpha_c * t_c
            codes[:, c] = t_c.to(torch.int8)
            err = (Wwork[:, c] - deq_c) / Hinv[c, c]
            errors.append(err)
            if c + 1 < end:
                Wwork[:, c + 1:end] -= torch.outer(err, Hinv[c, c + 1:end])
        if end < inn:
            Wwork[:, end:] -= torch.stack(errors, dim=1) @ Hinv[start:end, end:]
    return KPlane(codes=[codes], scales=[alpha.float()], offsets=[mu.float()], group=g, ef_used=True)

@torch.no_grad()
def quantize_matrix_k(
    weight: Tensor, K: int, group: int = 128, niter: int = 25, lam: float = 1e-2,
    row_chunk: int = 0, tol: float = 0.0,
    H: Tensor | None = None, percdamp: float = 0.01, asym: bool = False, ef: bool = False,
    ef_block: int = 128,
) -> KPlane:
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    w = weight.float()
    out, inn = w.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g
    if asym:
        if K != 1:
            raise ValueError(f"asym single-plane offset is implemented only for K=1, got K={K}")
        if ef:
            if H is None:
                raise ValueError("ef=True (asymmetric error-feedback) requires the layer Hessian H "
                                 "(E[x x^T]); got H=None")
            return _gptq_error_feedback_asym1(
                w, g, ng, H, percdamp=percdamp, niter=niter, lam=lam, blocksize=ef_block,
            )
        return _quantize_asym1(w, g, ng, H=H, niter=niter, lam=lam, tol=tol)
    if ef:
        raise ValueError("ef=True is only supported for the asymmetric single-plane (asym=True, K=1); "
                         "the symmetric K>=1 error-feedback is selected by passing H (H is not None)")
    if H is not None:
        return _gptq_error_feedback_k(w, K, g, H, percdamp=percdamp, niter=niter, lam=lam,
                                      blocksize=ef_block)
    wg = w.reshape(out * ng, g)
    nrows = wg.shape[0]
    if row_chunk and nrows > row_chunk:
        parts_T: list[list[Tensor]] = [[] for _ in range(K)]
        parts_A: list[list[Tensor]] = [[] for _ in range(K)]
        for s in range(0, nrows, row_chunk):
            ts, as_ = _joint_k_rows(wg[s:s + row_chunk], K, niter=niter, lam=lam, tol=tol)
            for k in range(K):
                parts_T[k].append(ts[k]); parts_A[k].append(as_[k])
        Ts = [torch.cat(parts_T[k], 0) for k in range(K)]
        As = [torch.cat(parts_A[k], 0) for k in range(K)]
    else:
        Ts, As = _joint_k_rows(wg, K, niter=niter, lam=lam, tol=tol)
    return KPlane(
        codes=[T.reshape(out, inn).to(torch.int8) for T in Ts],
        scales=[A.reshape(out, ng).float() for A in As],
        group=g,
    )

@torch.no_grad()
def quantize_k_prefix_constrained(
    weight: Tensor, prefix: KPlane,
    niter: int = 25, lam: float = 1e-2, tol: float = 0.0, row_chunk: int = 0,
) -> KPlane:
    w = weight.float()
    if w.ndim != 2:
        raise ValueError(f"weight must be rank-2 [out, in], got shape {tuple(w.shape)}")
    if prefix.K < 1:
        raise ValueError("prefix must contain at least one plane")
    if prefix.has_offsets:
        raise ValueError("prefix-constrained fitting currently supports symmetric KPlane prefixes only")

    out, inn = w.shape
    g = prefix.group
    if g <= 0 or inn % g:
        raise ValueError(f"prefix group {g} must divide input width {inn}")
    ng = inn // g
    if len(prefix.codes) != len(prefix.scales):
        raise ValueError("prefix codes/scales length mismatch")
    for k, (codes_k, scales_k) in enumerate(zip(prefix.codes, prefix.scales)):
        if tuple(codes_k.shape) != (out, inn):
            raise ValueError(
                f"prefix codes[{k}] shape {tuple(codes_k.shape)} != expected {(out, inn)}"
            )
        if tuple(scales_k.shape) != (out, ng):
            raise ValueError(
                f"prefix scales[{k}] shape {tuple(scales_k.shape)} != expected {(out, ng)}"
            )

    wg = w.reshape(out * ng, g)
    prefix_g = sum(
        A.reshape(out * ng, 1) * T.reshape(out * ng, g).to(A.dtype)
        for T, A in zip(prefix.codes, prefix.scales)
    )
    residual_g = wg - prefix_g  

    
    
    nrows = residual_g.shape[0]
    if row_chunk and nrows > row_chunk:
        ts_parts: list[Tensor] = []
        as_parts: list[Tensor] = []
        for start in range(0, nrows, row_chunk):
            ts, as_ = _joint_k_rows(
                residual_g[start:start + row_chunk], K=1, niter=niter, lam=lam, tol=tol,
            )
            ts_parts.append(ts[0])
            as_parts.append(as_[0])
        T_res = torch.cat(ts_parts, 0)
        A_res = torch.cat(as_parts, 0)
    else:
        Ts_res, As_res = _joint_k_rows(residual_g, K=1, niter=niter, lam=lam, tol=tol)
        T_res, A_res = Ts_res[0], As_res[0]

    codes = [c.clone() for c in prefix.codes] + [
        T_res.reshape(out, inn).to(torch.int8)
    ]
    scales = [s.clone() for s in prefix.scales] + [
        A_res.reshape(out, ng).float()
    ]

    return KPlane(codes=codes, scales=scales, group=g)

@torch.no_grad()
def _gptq_error_feedback_k(
    w: Tensor, K: int, g: int, H: Tensor, percdamp: float = 0.01,
    niter: int = 25, lam: float = 1e-2, blocksize: int = 128,
) -> KPlane:
    dev = w.device
    out, inn = w.shape
    
    kp = quantize_matrix_k(w, K, group=g, niter=niter, lam=lam)

    

    if torch.count_nonzero(H - torch.diag_embed(torch.diagonal(H))) == 0:
        return KPlane(codes=kp.codes, scales=kp.scales, group=kp.group, ef_used=True)

    
    
    scales = [s.to(dev, dtype=torch.float64).clone() for s in kp.scales]  
    cands = torch.tensor(list(itertools.product((-1.0, 0.0, 1.0), repeat=K)),
                         device=dev, dtype=torch.float64)         
    codes = [torch.zeros(out, inn, dtype=torch.int8, device=dev) for _ in range(K)]
    ar = torch.arange(out, device=dev)

    

    Hd = H.to(dev, torch.float64).clone()
    d0 = torch.diagonal(Hd)
    dead = d0 == 0
    if dead.any():
        Hd[dead, dead] = 1.0
    base_diag = torch.mean(torch.diagonal(Hd))
    di = torch.arange(inn, device=dev)

    
    
    L = None
    for _pd in (percdamp, 0.1, 1.0):
        Hd_try = Hd.clone()
        Hd_try[di, di] += _pd * base_diag
        try:
            L = torch.linalg.cholesky(Hd_try)
            break
        except torch.linalg.LinAlgError:
            continue
    if L is None:
        raise torch.linalg.LinAlgError(f"H not positive-definite even at percdamp=1.0 (in={inn})")
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)                 

    if blocksize < 1:
        raise ValueError(f"ef_block must be >= 1, got {blocksize}")
    Wwork = w.clone()
    Wwork = w.to(torch.float64)

    
    
    for start in range(0, inn, blocksize):
        end = min(start + blocksize, inn)
        errors = []
        for c in range(start, end):                              
            gi = c // g
            scales_c = torch.stack([scales[k][:, gi] for k in range(K)], dim=1)
            vals = cands @ scales_c.t()
            best = (Wwork[:, c].unsqueeze(0) - vals).pow_(2).argmin(dim=0)
            code_c = cands[best]
            deq_c = vals[best, ar]
            for k in range(K):
                codes[k][:, c] = code_c[:, k].to(torch.int8)
            err = (Wwork[:, c] - deq_c) / Hinv[c, c]
            errors.append(err)
            if c + 1 < end:
                Wwork[:, c + 1:end] -= torch.outer(err, Hinv[c, c + 1:end])
        if end < inn:
            Wwork[:, end:] -= torch.stack(errors, dim=1) @ Hinv[start:end, end:]
    return KPlane(codes=codes, scales=[s.float() for s in scales], group=g, ef_used=True)

def bpw_salient2(in_features, group, p_frac, out_features=None):
    base = 2.0 + 16.0 / group
    if in_features:
        inn = int(in_features)
        k = max(0, min(inn, int(round(p_frac * inn))))
        p_eff = k / inn
    else:
        p_eff = float(p_frac)
    mask = (1.0 / out_features) if out_features else 0.0
    return round(base * (1.0 + p_eff) + mask, 4)

@torch.no_grad()
def _gptq_error_feedback_salient2(
    w: Tensor, g: int, H: Tensor, salient: Tensor,
    scale1: Tensor, off1: Tensor | None, scale2: Tensor, percdamp: float = 0.01,
) -> KPlane:
    dev = w.device
    out, inn = w.shape
    scale1 = scale1.to(device=dev, dtype=w.dtype)
    scale2 = scale2.to(device=dev, dtype=w.dtype)
    mu1 = off1.to(device=dev, dtype=w.dtype) if off1 is not None else None
    salient = salient.to(dev)
    codes1 = torch.zeros(out, inn, dtype=torch.int8, device=dev)
    codes2 = torch.zeros(out, inn, dtype=torch.int8, device=dev)
    cand2 = torch.tensor(list(itertools.product((-1.0, 0.0, 1.0), repeat=2)),
                         device=dev, dtype=w.dtype)              

    Hd = H.to(torch.float64).clone()
    d0 = torch.diagonal(Hd)
    dead = d0 == 0
    if dead.any():
        Hd[dead, dead] = 1.0
    damp = percdamp * torch.mean(torch.diagonal(Hd))
    di = torch.arange(inn, device=dev)
    Hd[di, di] += damp
    L = torch.linalg.cholesky(Hd)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True).to(w.dtype)

    Wwork = w.clone()
    for c in range(inn):
        gi = c // g
        a1 = scale1[:, gi]; a2 = scale2[:, gi]
        m1 = mu1[:, gi] if mu1 is not None else None
        base = Wwork[:, c] if m1 is None else (Wwork[:, c] - m1)   
        if bool(salient[c]):                                      
            vals = cand2 @ torch.stack([a1, a2], dim=0)           
            best = (base.unsqueeze(0) - vals).pow_(2).argmin(dim=0)   
            t1 = cand2[best, 0]; t2 = cand2[best, 1]
            deq_off = a1 * t1 + a2 * t2
        else:                                                     
            degen = a1.abs() < 1e-12
            safe = torch.where(degen, torch.ones_like(a1), a1)
            t1 = (base / safe).round().clamp_(-1.0, 1.0)
            t1 = torch.where(degen, torch.zeros_like(t1), t1)
            t2 = torch.zeros_like(t1)
            deq_off = a1 * t1
        deq_c = deq_off if m1 is None else (m1 + deq_off)
        codes1[:, c] = t1.to(torch.int8); codes2[:, c] = t2.to(torch.int8)
        d = Hinv[c, c]
        err = (Wwork[:, c] - deq_c) / d
        if c + 1 < inn:
            Wwork[:, c + 1:] -= torch.outer(err, Hinv[c, c + 1:])
    offsets = [mu1.float(), None] if mu1 is not None else None
    return KPlane(codes=[codes1, codes2], scales=[scale1.float(), scale2.float()],
                  group=g, offsets=offsets, salient=salient, ef_used=True)

@torch.no_grad()
def quantize_matrix_salient2(
    weight: Tensor, group: int = 256, H: Tensor | None = None, p_frac: float = 0.10,
    plane1_asym: bool = False, niter: int = 25, lam: float = 1e-2, ef: bool = False,
    saliency: str = "weight",
) -> KPlane:
    w = weight.float()
    out, inn = w.shape
    g = group if (group > 0 and inn % group == 0) else inn
    ng = inn // g

    if saliency not in {"weight", "residual"}:
        raise ValueError(f"saliency must be 'weight' or 'residual', got {saliency!r}")
    k = max(0, min(inn, int(round(p_frac * inn))))
    salient = torch.zeros(inn, dtype=torch.bool, device=w.device)

    def select(columns: Tensor) -> None:
        if k == 0:
            return
        score = columns.pow(2).sum(dim=0)
        if H is not None:
            score = score * torch.diagonal(H).to(device=w.device, dtype=w.dtype)
        salient[torch.topk(score, k).indices] = True

    
    if saliency == "weight":
        select(w)

    kp1: KPlane | None = None
    if saliency == "residual" and k > 0:
        kp1 = quantize_matrix_k(w, 1, group=g, niter=niter, lam=lam,
                                H=(H if plane1_asym else None), asym=plane1_asym)
        select(w - kp1.dequantize(torch.float32))

    if ef:                                                            
        if H is None:
            raise ValueError("ef=True (salient-2 error-feedback) requires the layer Hessian H "
                             "(E[x x^T]); got H=None")

        if kp1 is None:
            kp1 = quantize_matrix_k(w, 1, group=g, niter=niter, lam=lam, asym=plane1_asym)
        scale1 = kp1.scales[0]
        off1 = kp1.offsets[0] if kp1.has_offsets else None
        resid = w - kp1.dequantize(torch.float32)
        resid[:, ~salient] = 0.0                                      
        Ts, As = _joint_k_rows(resid.reshape(out * ng, g), 1, niter=niter, lam=lam)
        scale2 = As[0].reshape(out, ng).float()
        return _gptq_error_feedback_salient2(w, g, H, salient, scale1, off1, scale2, percdamp=0.01)

    if k == 0:                                                        
        kp = quantize_matrix_k(w, 1, group=g, niter=niter, lam=lam,
                               H=(H if plane1_asym else None), asym=plane1_asym)
        kp.salient = salient
        return kp
    if k == inn and not plane1_asym:                                  
        kp = quantize_matrix_k(w, 2, group=g, niter=niter, lam=lam)
        kp.salient = salient
        return kp

    if kp1 is None:
        kp1 = quantize_matrix_k(w, 1, group=g, niter=niter, lam=lam,
                                H=(H if plane1_asym else None), asym=plane1_asym)
    codes1, scale1 = kp1.codes[0], kp1.scales[0]
    off1 = kp1.offsets[0] if kp1.has_offsets else None
    resid = w - kp1.dequantize(torch.float32)

    resid_masked = resid.clone()
    resid_masked[:, ~salient] = 0.0                                   
    Ts, As = _joint_k_rows(resid_masked.reshape(out * ng, g), 1, niter=niter, lam=lam)
    codes2 = Ts[0].reshape(out, inn).to(torch.int8)
    scale2 = As[0].reshape(out, ng).float()
    codes2[:, ~salient] = 0                                           

    offsets = [off1, None] if off1 is not None else None
    return KPlane(codes=[codes1, codes2], scales=[scale1, scale2],
                  group=g, offsets=offsets, salient=salient)

@torch.no_grad()
def lowrank_residual_svd(W: Tensor, kp: KPlane, r: int) -> tuple[Tensor, Tensor]:
    if r < 1:
        raise ValueError(f"lowrank_residual_svd: rank r must be >= 1, got {r}")
    W = W.float()
    R = W - kp.dequantize(torch.float32).to(W.device)                
    r = min(int(r), min(R.shape))
    Uu, S, Vh = torch.linalg.svd(R, full_matrices=False)             
    U = (Uu[:, :r] * S[:r]).contiguous()                            
    Vrow = Vh[:r, :].contiguous()                                   
    return U, Vrow
