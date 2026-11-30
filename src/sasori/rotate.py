from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
from torch import Tensor

from .calibrate import collect_hessians, quantize_model_data_aware_

__all__ = [
    "fuse_rotation_", "fuse_rotation_gated_", "fuse_rotB_", "build_residual_Q", "build_head_R2",
    "Recipe", "RECIPES", "get_recipe", "list_recipes", "quantize_model_with_recipe_",
    "hadamard_kron", "apply_hadamard_kron", "fwht_lastdim",
]

def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0

def _hadamard_pow2(n: int, dev, dtype) -> Tensor:
    H = torch.ones(1, 1, device=dev, dtype=dtype)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / (n ** 0.5)

def _random_ortho(n: int, gen, dev, dtype) -> Tensor:
    A = torch.randn(n, n, generator=gen, device=dev, dtype=torch.float32)
    Q, R = torch.linalg.qr(A)
    s = torch.sign(torch.diagonal(R))
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (Q * s.unsqueeze(0)).to(dtype)

def _factor_pow2(n: int) -> tuple[int, int]:
    p = 1
    while n % (p * 2) == 0:
        p *= 2
    return p, n // p

def _real_ortho3(dev, dtype=torch.float32) -> Tensor:
    s3 = 1.0 / math.sqrt(3.0)
    a = math.sqrt(2.0 / 3.0)
    b = 1.0 / math.sqrt(2.0)                      
    return torch.tensor([[s3,  a,      0.0],
                         [s3, -a / 2,  b],
                         [s3, -a / 2, -b]], device=dev, dtype=dtype)

def _real_ortho7(dev, dtype=torch.float32) -> Tensor:
    n = 7
    dc = 1.0 / math.sqrt(n)
    amp = math.sqrt(2.0 / n)
    rows = []
    for j in range(n):
        row = [dc]
        for k in range(1, n // 2 + 1):                        
            ang = 2.0 * math.pi * k * j / n
            row.append(amp * math.cos(ang))                   
            row.append(amp * math.sin(ang))                   
        rows.append(row)
    return torch.tensor(rows, device=dev, dtype=dtype)

def _small_ortho(r: int, dev, dtype=torch.float32) -> Tensor:
    if r == 1:
        return torch.ones(1, 1, device=dev, dtype=dtype)
    if r == 3:
        return _real_ortho3(dev, dtype)
    if r == 7:
        return _real_ortho7(dev, dtype)
    raise NotImplementedError(
        f"non-pow2 Kronecker factor r={r} is not a supported deployable order (only r in { 1,3,7} ); "
        f"a general r needs a stored small dense factor (out of scope: the non-pow2 MoE/FFN in-dims here "
        f"are moe_intermediate=768=256*3 and Mistral 14336=2048*7). Refusing rather than falling back to a "
        f"dense (non-deployable) rotation.")

def _kron_signs(inn: int, seed: int, dev) -> Tensor:
    gen = torch.Generator().manual_seed((int(seed) & 0xFFFF) * 100069 + int(inn))   
    return (torch.randint(0, 2, (inn,), generator=gen) * 2 - 1).to(dev)

def fwht_lastdim(x: Tensor) -> Tensor:
    n = x.shape[-1]
    assert _is_pow2(n), f"fwht_lastdim needs a power-of-two last dim, got {n}"
    lead = x.shape[:-1]
    y = x.clone()
    h = 1
    while h < n:
        y = y.reshape(*lead, n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*lead, n)
        h *= 2
    return y

def hadamard_kron(inn: int, seed: int, dev, dtype=torch.float32) -> tuple[Tensor, tuple[int, int]]:
    p, r = _factor_pow2(inn)
    Hp = _hadamard_pow2(p, dev, dtype)                       
    Mr = _small_ortho(r, dev, dtype)
    signs = _kron_signs(inn, seed, dev).to(dtype)
    R = torch.kron(Hp.contiguous(), Mr.contiguous()) * signs.unsqueeze(0)   
    assert R.shape == (inn, inn), f"hadamard_kron shape {tuple(R.shape)} != ({inn}, {inn})"
    return R, (p, r)

def apply_hadamard_kron(x: Tensor, inn: int, seed: int, transpose: bool = False) -> Tensor:
    dev, dtype = x.device, x.dtype
    p, r = _factor_pow2(inn)
    Mr = _small_ortho(r, dev, dtype)
    signs = _kron_signs(inn, seed, dev).to(dtype)
    lead = x.shape[:-1]
    if not transpose:                                        
        u = (x * signs).reshape(*lead, p, r)
        u = fwht_lastdim(u.transpose(-1, -2)) / math.sqrt(p)     
        u = u.transpose(-1, -2)
        y = u @ Mr.transpose(-1, -2)
        return y.reshape(*lead, inn)
    
    v = x.reshape(*lead, p, r)
    v = fwht_lastdim(v.transpose(-1, -2)) / math.sqrt(p)
    v = v.transpose(-1, -2)
    y = (v @ Mr).reshape(*lead, inn)
    return y * signs

def build_residual_Q(d: int, seed: int, dev, dtype=torch.float32) -> Tensor:
    gen = torch.Generator(device=dev).manual_seed((int(seed) & 0xFFFF) * 100003 + int(d))
    return _random_ortho(d, gen, dev, dtype)

def build_head_R2(hd: int, seed: int, dev, dtype=torch.float32) -> Tensor:
    gen = torch.Generator(device=dev).manual_seed((int(seed) & 0xFFFF) * 100057 + int(hd))
    if _is_pow2(hd):
        Hd = _hadamard_pow2(hd, dev, dtype)
        signs = torch.randint(0, 2, (hd,), generator=gen, device=dev).to(dtype) * 2 - 1
        return Hd * signs.unsqueeze(0)
    print(f"[rotate] WARNING: head_dim={hd} is not 2^k -> R2 dense orthogonal (not a fast transform)",
          flush=True)
    return _random_ortho(hd, gen, dev, dtype)

def _locate(model) -> dict:
    cfg = model.config
    base = getattr(model, "model", None)
    assert base is not None and hasattr(base, "layers"), "unexpected structure (no model.model.layers)"
    hd = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    layers = []
    for i, lyr in enumerate(base.layers):
        at, mlp = lyr.self_attn, lyr.mlp
        for req in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert hasattr(at, req), f"layer {i} missing {req}"
        for req in ("gate_proj", "up_proj", "down_proj"):
            assert hasattr(mlp, req), f"layer {i} missing {req}"

        assert not hasattr(at, "v_norm"), (
            f"layer {i} has a per-head v_norm: the V->O R2 rotation would not be function-preserving "
            f"(v is normed after the rotation); unsupported, ABORT (no silent skip)")
        layers.append({"ln1": lyr.input_layernorm, "ln2": lyr.post_attention_layernorm,
                       "q": at.q_proj, "k": at.k_proj, "v": at.v_proj, "o": at.o_proj,
                       "gate": mlp.gate_proj, "up": mlp.up_proj, "down": mlp.down_proj})
    return {"cfg": cfg, "hidden": cfg.hidden_size, "nh": cfg.num_attention_heads,
            "nkv": getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads, "hd": hd,
            "ffn": cfg.intermediate_size, "layers": layers,
            "norm": base.norm, "embed": base.embed_tokens, "lm_head": model.lm_head}

@torch.no_grad()
def _untie_lm_head_(model, arch) -> bool:
    lm, emb = arch["lm_head"], arch["embed"]
    tied = lm.weight.data_ptr() == emb.weight.data_ptr()
    if tied:
        lm.weight = nn.Parameter(lm.weight.detach().clone())
        model.config.tie_word_embeddings = False
        if hasattr(model, "_tied_weights_keys"):
            model._tied_weights_keys = []
    return tied

@torch.no_grad()
def _absorb_gamma_(linear, gamma: Tensor) -> None:
    linear.weight.data.mul_(gamma.to(linear.weight.dtype).unsqueeze(0))

@torch.no_grad()
def _fuse_rmsnorm_(arch) -> None:
    for L in arch["layers"]:
        g1 = L["ln1"].weight.data.clone()
        for m in (L["q"], L["k"], L["v"]):
            _absorb_gamma_(m, g1)
        L["ln1"].weight.data.fill_(1.0)
        g2 = L["ln2"].weight.data.clone()
        for m in (L["gate"], L["up"]):
            _absorb_gamma_(m, g2)
        L["ln2"].weight.data.fill_(1.0)
    gN = arch["norm"].weight.data.clone()
    _absorb_gamma_(arch["lm_head"], gN)
    arch["norm"].weight.data.fill_(1.0)

@torch.no_grad()
def _rot_reader_(linear, Q: Tensor) -> None:
    W = linear.weight.data
    linear.weight.data.copy_((W.float() @ Q).to(W.dtype))

@torch.no_grad()
def _rot_writer_(linear, Q: Tensor) -> None:
    W = linear.weight.data
    linear.weight.data.copy_((Q.t() @ W.float()).to(W.dtype))
    if getattr(linear, "bias", None) is not None:
        b = linear.bias.data
        linear.bias.data.copy_((Q.t() @ b.float()).to(b.dtype))

@torch.no_grad()
def _apply_residual_Q_(arch, Q: Tensor) -> None:
    for L in arch["layers"]:
        for m in (L["q"], L["k"], L["v"], L["gate"], L["up"]):
            _rot_reader_(m, Q)
        for m in (L["o"], L["down"]):
            _rot_writer_(m, Q)
    Wl = arch["lm_head"].weight.data
    arch["lm_head"].weight.data.copy_((Wl.float() @ Q).to(Wl.dtype))       
    We = arch["embed"].weight.data
    arch["embed"].weight.data.copy_((We.float() @ Q).to(We.dtype))         

@torch.no_grad()
def _apply_R2_(arch, R2: Tensor) -> None:
    nh, nkv, hd = arch["nh"], arch["nkv"], arch["hd"]
    for L in arch["layers"]:
        vw = L["v"].weight.data                                    
        vw2 = vw.float().view(nkv, hd, -1)
        vw2 = torch.einsum("ij,hjd->hid", R2.t(), vw2)             
        L["v"].weight.data.copy_(vw2.reshape(nkv * hd, -1).to(vw.dtype))
        if getattr(L["v"], "bias", None) is not None:
            vb = L["v"].bias.data.float().view(nkv, hd)
            vb = torch.einsum("ij,hj->hi", R2.t(), vb)
            L["v"].bias.data.copy_(vb.reshape(nkv * hd).to(L["v"].bias.dtype))
        ow = L["o"].weight.data                                    
        ow2 = ow.float().view(-1, nh, hd)
        ow2 = torch.einsum("dhj,ji->dhi", ow2, R2)                 
        L["o"].weight.data.copy_(ow2.reshape(-1, nh * hd).to(ow.dtype))

@torch.no_grad()
def fuse_rotation_(model, seed: int = 0, r2_on: bool = True, dev=None) -> dict:
    arch = _locate(model)
    dev = dev or next(model.parameters()).device
    tied = _untie_lm_head_(model, arch)
    _fuse_rmsnorm_(arch)
    Q = build_residual_Q(arch["hidden"], seed, dev)
    _apply_residual_Q_(arch, Q)
    meta = {"seed": int(seed), "r2_on": bool(r2_on), "untied_lm_head": bool(tied),
            "hidden": arch["hidden"], "nh": arch["nh"], "nkv": arch["nkv"], "head_dim": arch["hd"],
            "Q": "dense-Haar-ortho (d_model)", "overhead": "zero (fully fused)"}
    if r2_on:
        R2 = build_head_R2(arch["hd"], seed, dev)
        _apply_R2_(arch, R2)
        meta["R2"] = f"Hadamard(head_dim={arch['hd']})"
    else:
        meta["R2"] = "OFF"
    return meta

@torch.no_grad()
def _build_down_H(inn: int, seed: int, dev, dtype=torch.float32, signs: bool = True,
                  mr_mode: str = "fixed") -> tuple[Tensor, Tensor, Tensor, tuple[int, int]]:
    p, r = _factor_pow2(inn)
    Hp = _hadamard_pow2(p, dev, dtype) if _is_pow2(p) else _random_ortho(
        p, torch.Generator(device=dev).manual_seed((int(seed) & 0xFFFF) * 100069 + int(inn)), dev, dtype)
    if mr_mode == "fixed":
        Mr = _small_ortho(r, dev, dtype)              
    elif mr_mode == "stored":
        gen = torch.Generator(device=dev).manual_seed((int(seed) & 0xFFFF) * 100069 + int(inn))
        Mr = _random_ortho(r, gen, dev, dtype) if r > 1 else torch.ones(1, 1, device=dev, dtype=dtype)
    else:
        raise ValueError(f"mr_mode inválido: {mr_mode!r} (fixed|stored)")
    R = torch.kron(Hp.contiguous(), Mr.contiguous())
    if signs:
        sign_vec = _kron_signs(inn, seed, dev).to(dtype)      
        R = R * sign_vec.unsqueeze(0)                         
    else:
        sign_vec = torch.ones(inn, device=dev, dtype=dtype)
    assert R.shape == (inn, inn), f"down_H shape {tuple(R.shape)} != ({inn},{inn})"
    return R, sign_vec, Mr, (p, r)

@torch.no_grad()
def _install_down_online_hook_(arch, R: Tensor) -> list:
    Rd = R.detach()
    handles = []

    def mk_hook():
        def hook(_m, args):
            a = args[0]
            a2 = (a.float() @ Rd.to(a.device)).to(a.dtype)
            return (a2,) + tuple(args[1:])
        return hook

    for L in arch["layers"]:
        handles.append(L["down"].register_forward_pre_hook(mk_hook()))
    return handles

@torch.no_grad()
def fuse_rotB_(model, seed: int = 0, r2_on: bool = True, dev=None, signs: bool = True,
               mr_mode: str = "fixed", install_online_hook: bool = False) -> dict:
    if mr_mode not in ("fixed", "stored"):
        raise ValueError(f"mr_mode inválido: {mr_mode!r} (fixed|stored)")
    dev = dev or next(model.parameters()).device
    meta = dict(fuse_rotation_(model, seed=seed, r2_on=r2_on, dev=dev))      
    arch = _locate(model)                                                    
    inn = arch["ffn"]                                                        
    R, sign_vec, Mr, (p, r) = _build_down_H(inn, seed, dev, signs=signs, mr_mode=mr_mode)
    for L in arch["layers"]:
        dw = L["down"].weight.data
        L["down"].weight.data.copy_((dw.float() @ R.to(dw.device)).to(dw.dtype))   
    meta["arm"] = "rotB"
    meta["down_H"] = {"inn": int(inn), "p_hadamard": int(p), "r_factor": int(r), "mr_mode": mr_mode,
                      "signs": bool(signs), "seed": int(seed), "form": "H_p (x) M_r . diag(signs)"}
    meta["companion"] = {                                                    
        "sign_vec": sign_vec.detach().to(torch.float32).cpu(),              
        "Mr": Mr.detach().to(torch.float32).cpu(),                          
        "p_hadamard": int(p), "r_factor": int(r), "inn": int(inn), "seed": int(seed)}
    meta["handles"] = _install_down_online_hook_(arch, R) if install_online_hook else []
    meta["online_transform"] = "R^T x on the down_proj input (post-SiLU-GLU; kernel op, NOT fusible)"
    return meta

@torch.no_grad()
def _logits_fp32(model, ids: Tensor) -> Tensor:
    dev = next(model.parameters()).device
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    return model(ids.to(dev)).logits.float().detach()

@torch.no_grad()
def fuse_rotation_gated_(model, seed: int = 0, r2_on: bool = True, dev=None,
                         gate_inputs: list | None = None, tol: float = 1e-2) -> dict:
    base = [_logits_fp32(model, x) for x in gate_inputs] if gate_inputs else None
    meta = fuse_rotation_(model, seed=seed, r2_on=r2_on, dev=dev)
    if base is not None:
        md = max((_logits_fp32(model, x) - b).abs().max().item()
                 for x, b in zip(gate_inputs, base))
        meta["max_dlogit"] = md
        assert md <= tol, (
            f"rotA fusion is NOT function-preserving on this model (max|Δlogit|={md:.3e} > tol "
            f"{tol:.1e}): the orthogonal rotation is not fully absorbed — likely an unhandled per-head "
            f"norm or a lost lm_head untie. ABORT (root-cause, no silent skip; do not quantize).")
    return meta

def _bpw_packed(K: int, group: int) -> float:
    return round(2.0 * K + 16.0 * K / group, 4)

_TODO_QUALITY = "TODO(main): número final R7 (R7-6 ship-point)"
_TODO_GPU_MIN = "TODO(main): número final R7 (R7-6 wall-time de quantização)"

@dataclass(frozen=True)
class Recipe:
    name: str
    K: int
    group: int
    rotate: bool
    error_feedback: bool
    ncalib: int
    bpw: float
    fakequant: bool
    r2: bool = True
    quality: str = _TODO_QUALITY
    produce_gpu_min: str = _TODO_GPU_MIN
    notes: str = ""

RECIPES: dict[str, Recipe] = {

    
    "k3-safe": Recipe(
        name="k3-safe", K=3, group=256, rotate=False, error_feedback=True, ncalib=512,
        bpw=_bpw_packed(3, 256), fakequant=True,
        quality=("TODO(main): número final R7 (R7-6). Prelim R6-1: MATH-500 0.68 vs FP 0.71 "
                 "= 95.8%FP (N=200, Qwen2.5-1.5B) — the no-caveat operating point."),
        notes="K=3 recovers ~FP on reasoning/code/agentic at any g; keep g=256 (finer g only adds "
              "bits). Error-feedback with a 512-seq calibration set (R4 stabilizes the K3 gap)."),
    
    "k2-deploy": Recipe(
        name="k2-deploy", K=2, group=256, rotate=True, error_feedback=True, ncalib=512,
        bpw=_bpw_packed(2, 256), fakequant=True,
        quality=("TODO(main): número final R7 (R7-6 multi-seed ship-point). Prelim R6-3: rotA+EF "
                 "0.465±0.004 = 78.8%FP GSM8K (N=200, 3 seeds, Qwen2.5-1.5B)."),
        notes="rotA = QuaRot-style residual Q + per-head R2 fused (zero inference cost) + error-"
              "feedback. Rescues the K2 collapse and collapses the seed variance. Distill NOT needed "
              "(R6-7: data-free rot+EF already ~91%FP, a CE adapter adds nothing)."),
    
    "k2-min": Recipe(
        name="k2-min", K=2, group=256, rotate=False, error_feedback=False, ncalib=0,
        bpw=4.4375, fakequant=False,
        quality=("TODO(main): número final R7 (R7-6). Prelim R6-1: MATH-500 0.525 = 73.9%FP "
                 "(loses ~26% on hard reasoning vs K3-6.19bpw) — prefer K=3 for math/agentic."),
        notes="q4k6 = K2 with mixed 4/6-bit scale packing (~4.44 bpw; exact packing 4.4375/4.5/4.625 "
              "pending R7-4). Smallest footprint. Applied at GGUF export (kernel, R6-2 bit-exact), "
              "NOT the torch fake-quant path -> quantize_model_with_recipe_ refuses it."),
    
    "moe": Recipe(
        name="moe", K=3, group=256, rotate=False, error_feedback=False, ncalib=0,
        bpw=_bpw_packed(3, 256), fakequant=True,
        quality=("TODO(main): número final R7 (R7-1/R7-1d). Prelim: 30B-A3B TQ3P pilot HumanEval "
                 "0.86 ≈ FP 0.88 (data-free); K=2 for MoE is the open R7-1 question."),
        notes="MoE: DATA-FREE (no error-feedback). R6-5 (negative): EF reconstructs better but flips "
              "the sensitive MoE router and collapses the eval; the symmetric data-free fit preserves "
              "routing. Do NOT rotate MoE attention either. K=3 = validated safe point; K=2 pending R7-1."),
}

def get_recipe(name: str) -> Recipe:
    if name not in RECIPES:
        raise KeyError(f"unknown recipe {name!r}; available: {sorted(RECIPES)}")
    return RECIPES[name]

def list_recipes() -> list[str]:
    return sorted(RECIPES)

@torch.no_grad()
def quantize_model_with_recipe_(
    model, recipe: str | Recipe, tokenizer=None, texts=None, seed: int = 0, dev=None,
) -> dict:
    spec = get_recipe(recipe) if isinstance(recipe, str) else recipe
    if not spec.fakequant:
        raise NotImplementedError(
            f"recipe {spec.name!r} is export-only (q4k6 scale packing is applied at GGUF export, "
            f"not the torch fake-quant path); use the GGUF export path, not quantize_model_with_recipe_")
    out: dict = {"recipe": spec.name, "rotation": None, "quant": None}
    if spec.rotate:
        out["rotation"] = fuse_rotation_(model, seed=seed, r2_on=spec.r2, dev=dev)
    if spec.error_feedback:
        if texts is None:
            raise ValueError(
                f"recipe {spec.name!r} uses error-feedback; pass a calibration `texts` corpus "
                f"(strings + tokenizer, or pre-tokenized id Tensors)")
        hessians = collect_hessians(model, tokenizer, texts, n_seqs=spec.ncalib)
    else:
        hessians = {}
    out["quant"] = quantize_model_data_aware_(model, spec.K, spec.group, hessians)
    return out
