from __future__ import annotations

import math
import statistics
from statistics import NormalDist

from .predict_k import LOG2_3, probit_retention  

__all__ = [
    "analyze_model", "extract_features", "predict_recipes", "classify_regime",
    "predict_data_free", "go_from_band", "campaign_points", "calibration_todo",
    "RECIPES", "CAMPAIGN_POINTS",
]

_NORM = NormalDist()

RECIPES = ("data_free", "rotA_ef", "rotB_ef")

_RESIDUAL_LEAVES = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")  
_FFN_INTER_LEAF = "down_proj"        
_ATTN_OUT_LEAF = "o_proj"            
_SKIP_LEAVES = ("lm_head", "embed_tokens")
_ROUTER_LEAVES = ("gate", "router", "gating")   

CAMPAIGN_POINTS = [
    
    {"model": "Qwen2.5-1.5B", "family": "qwen2.5", "K": 2, "recipe": "data_free", "task": "math",
     "retention": 0.03, "moe": False, "note": "R2/R5 data-free K2 collapse"},
    {"model": "Qwen2.5-1.5B", "family": "qwen2.5", "K": 2, "recipe": "ef_pure", "task": "math",
     "retention": 0.55, "moe": False, "note": "EF (fullH) without rotation"},
    {"model": "Qwen2.5-1.5B", "family": "qwen2.5", "K": 2, "recipe": "rotA_ef", "task": "math",
     "retention": 0.788, "moe": False, "note": "R6-3 deployable rotA + EF, std 0.004"},
    {"model": "Qwen2.5-1.5B", "family": "qwen2.5", "K": 2, "recipe": "rotB_ef", "task": "math",
     "retention": 0.828, "moe": False, "note": "R6-3 rotB + EF"},
    {"model": "Qwen2.5-1.5B", "family": "qwen2.5", "K": 2, "recipe": "learned", "task": "math",
     "retention": 0.825, "moe": False, "note": "learned rotation (Cayley) — ~rotB"},
    
    {"model": "Qwen3-14B", "family": "qwen3", "K": 2, "recipe": "data_free", "task": "math",
     "retention": 0.74, "moe": False, "note": "R6-1 q4k6 4.44bpw on MATH-500 (discriminating)"},
    {"model": "Qwen3-14B", "family": "qwen3", "K": 3, "recipe": "data_free", "task": "math",
     "retention": 0.96, "moe": False, "note": "R6-1 K3-g256 6.19bpw"},
    
    {"model": "Qwen3-30B-A3B", "family": "qwen3-moe", "K": 2, "recipe": "data_free", "task": "math",
     "retention": 0.75, "moe": True, "note": "R6-5 data-free N=200"},
    {"model": "Qwen3-30B-A3B", "family": "qwen3-moe", "K": 2, "recipe": "ef_attn", "task": "math",
     "retention": 0.37, "moe": True, "note": "R6-5 EF on attention -> router-flip collapse"},
    {"model": "Qwen3-30B-A3B", "family": "qwen3-moe", "K": 2, "recipe": "rotA_ef", "task": "math",
     "retention": 0.09, "moe": True, "note": "R6-5 rotA -> deeper collapse"},
    
    {"model": "Mistral-7B-v0.3", "family": "mistral", "K": 2, "recipe": "data_free", "task": "math",
     "retention": 1.00, "moe": False, "note": "abs-low weights -> data-free already ~FP"},
    {"model": "Mistral-7B-v0.3", "family": "mistral", "K": 2, "recipe": "ef_pure", "task": "math",
     "retention": 0.18, "moe": False, "note": "EF without rotation HURTS (dissociation)"},
    {"model": "Mistral-7B-v0.3", "family": "mistral", "K": 2, "recipe": "rotA_ef", "task": "math",
     "retention": 0.33, "moe": False, "note": "rotA insufficient — FFN-intermediate outliers"},
    {"model": "Mistral-7B-v0.3", "family": "mistral", "K": 2, "recipe": "rotB_ef", "task": "math",
     "retention": 0.94, "moe": False, "note": "rotB recovers -> needs the fuller rotation"},
    
    {"model": "Phi-4-mini", "family": "phi", "K": 3, "recipe": "data_free", "task": "math",
     "retention": 0.96, "moe": False, "note": "K3 near-FP"},
    {"model": "Qwen2.5-Coder-7B", "family": "qwen2.5", "K": 2, "recipe": "data_free", "task": "code",
     "retention": 0.65, "moe": False, "note": "R3 code data-free"},
    {"model": "Qwen2.5-Coder-7B", "family": "qwen2.5", "K": 2, "recipe": "ef_code", "task": "code",
     "retention": 0.82, "moe": False, "note": "R3 EF on code +12pp (seed-stable)"},

    {"model": "Llama-3.1-8B", "family": "llama", "K": 2, "recipe": "data_free", "task": "math",
     "retention": 1.0, "moe": False, "note": "base fraco; data-free preserva (abs baixo)"},
    {"model": "Llama-3.1-8B", "family": "llama", "K": 2, "recipe": "rotA_ef", "task": "math",
     "retention": 0.765, "moe": False, "note": "rotA+EF FUNCIONA (outlier-driven, Paper C); NÃO só-Qwen"},
]

_CAMPAIGN_PROVENANCE = (
    "ptkq-opt campaign R2..R7 (sasori/bench + RODADA*-RESULTADOS.md). Retentions are quantized/FP "
    "on the task metric (gsm8k=math, MATH-500 where noted, humaneval=code). n~6-8 models => PRIOR."
)

_K2_ROT_CEILING = 0.85

_K2_ROTA_PARTIAL = 0.38

_MOE_EF_ATTN = 0.25

_KURT_RATIO_TAU: float | None = None

_HALF_DEFAULT = 0.18        
_HALF_RECIPE = 0.20         
_HALF_DISSOCIATION = 0.30   
_HALF_EXTRAPOLATE = 0.35    

_SQNR_LOW_DB = 2.0

_CAVEAT = (
    "PRIOR to save compute, NOT an oracle: calibrated on ~6-8 models (ptkq-opt), uncertainty is "
    "large and every retention is a band. Confidence is capped at 'medium'; recalibrate as the "
    "quantizability probe measures more models. Never treat a number here as a guarantee."
)

def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def _band(mid: float, half: float) -> dict:
    return {"lo": round(_clamp01(mid - half), 4), "mid": round(_clamp01(mid), 4),
            "hi": round(_clamp01(mid + half), 4), "half_width": round(half, 4)}

def _logistic(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))

def _get(features: dict, *path, default=None):
    cur = features
    for k in path:
        if not isinstance(cur, dict) or k not in cur or cur[k] is None:
            return default
        cur = cur[k]
    return cur

def predict_data_free(sqnr_k2, sqnr_k3, K: int, theta: float, sigma: float,
                      r_inf: float = 1.0, gamma_fallback: float | None = None) -> dict:
    if sqnr_k2 is None:
        return {**_band(0.5, _HALF_EXTRAPOLATE), "basis": "no SQNR measured", "estimable": False}
    if sqnr_k3 is not None:
        gamma = sqnr_k3 - sqnr_k2
        a = sqnr_k2 - 2.0 * gamma
        half = _HALF_DEFAULT
        basis = "probit(SQNR-late K2,K3)"
    elif gamma_fallback is not None:
        gamma = gamma_fallback
        a = sqnr_k2 - 2.0 * gamma
        half = _HALF_DEFAULT + 0.07   
        basis = "probit(SQNR-late K2 + calib gamma)"
    else:
        return {**_band(0.5, _HALF_EXTRAPOLATE), "basis": "SQNR K2 only, no gamma", "estimable": False}
    mid = probit_retention(a, gamma, float(K), theta, sigma, r_inf)
    return {**_band(mid, half), "basis": basis, "estimable": True,
            "gamma_est": round(gamma, 3), "offset_a": round(a, 3)}

def classify_regime(features: dict, df_mid: float, target: float) -> dict:
    is_moe = bool(_get(features, "is_moe", default=False))
    mu_w = _get(features, "mu_w", "overall", "median")
    kurt_ratio = _get(features, "act", "kurt_ratio_ffn_over_residual")
    sqnr_k2 = _get(features, "sqnr_late_db", "K2")
    signals = {"is_moe": is_moe, "mu_w_median": mu_w, "kurt_ratio": kurt_ratio,
               "sqnr_k2_db": sqnr_k2, "df_mid": round(df_mid, 4)}
    if is_moe:
        return {"regime": "moe", "signals": signals, "analog": "Qwen3-30B-A3B"}
    if df_mid >= target:
        return {"regime": "data_free_ok", "signals": signals, "analog": "Mistral-7B / Phi-4-mini"}
    return {"regime": "collapse_recoverable", "signals": signals, "analog": "Qwen2.5-1.5B"}

def go_from_band(band: dict, target: float) -> str:
    if band["lo"] >= target:
        return "go"
    if band["mid"] >= target:
        return "go"          
    if band["hi"] >= target:
        return "borderline"
    return "no_go"

def _recipe_for_collapse(kurt_ratio, tau):
    rotB_mid = _K2_ROT_CEILING
    if kurt_ratio is not None and tau is not None:
        if kurt_ratio <= tau:                       
            return "rotA_ef", _K2_ROT_CEILING, rotB_mid, (
                "HYPOTHESIS: low kurt(FFN)/kurt(residual) => outliers live in the residual stream, "
                "rotA (residual rotation) suffices — cheaper than rotB.")
        return "rotB_ef", _K2_ROTA_PARTIAL, rotB_mid, (
            "HYPOTHESIS: high kurt(FFN)/kurt(residual) => outliers live in the FFN intermediate "
            "(down_proj input), rotA's blind spot; rotB needed (cf. Mistral rotA 0.33 vs rotB 0.94).")
    
    return "rotB_ef", None, rotB_mid, (
        "SPECULATION: kurt-ratio boundary not yet calibrated (TODO(main)); recommending the safer, "
        "fuller rotB_ef. rotA_ef may suffice (cheaper) and is worth a smoke test.")

def predict_recipes(features: dict, K: int = 2, task: str = "math", target: float = 0.90,
                    calib: dict | None = None) -> dict:
    theta, sigma, r_inf, gamma_fb, calib_status = _resolve_calib(task, calib)

    sqnr_k2 = _get(features, "sqnr_late_db", "K2")
    sqnr_k3 = _get(features, "sqnr_late_db", "K3")
    is_moe = bool(_get(features, "is_moe", default=False))
    kurt_ratio = _get(features, "act", "kurt_ratio_ffn_over_residual")
    mu_w = _get(features, "mu_w", "overall", "median")

    df = predict_data_free(sqnr_k2, sqnr_k3, K, theta, sigma, r_inf, gamma_fb)
    df_mid = df["mid"]
    reg = classify_regime(features, df_mid, target)
    regime = reg["regime"]

    rationale: list[str] = []
    recipes: dict[str, dict] = {}
    features_complete = all(v is not None for v in (sqnr_k2, kurt_ratio, mu_w)) and (sqnr_k3 is not None)

    if regime == "moe":
        
        recipes["data_free"] = {**_band(df_mid, _HALF_DEFAULT + 0.05),
                                "basis": df["basis"] + " (MoE: band widened, r_inf ceiling not fit)"}
        recipes["rotA_ef"] = {**_band(_MOE_EF_ATTN, _HALF_RECIPE),
                              "basis": "campaign: EF/rotA on MoE attention -> router-flip collapse (R6-5)"}
        recipes["rotB_ef"] = {**_band(_MOE_EF_ATTN, _HALF_DISSOCIATION),
                              "basis": "extrapolation: full rotation on MoE untested; collapse risk"}
        recommended = "data_free"
        rationale.append("FACT (R6-5): on Qwen3-30B-A3B, EF on attention dropped 0.75->0.37 and rotA "
                         "to 0.09 — the router is sensitive; better-but-biased reconstruction flips top-k.")
        rationale.append("RECOMMENDATION: data-free for MoE; if it misses the target, raise K (e.g. K3) "
                         "rather than adding EF/rotation on attention. EF-only-on-experts is untested "
                         "(open R7 question).")
    elif regime == "data_free_ok":
        
        recipes["data_free"] = {**_band(df_mid, _HALF_DEFAULT), "basis": df["basis"]}
        recipes["rotA_ef"] = {**_band(0.6, _HALF_DISSOCIATION),
                              "basis": "dissociation: EF may hurt when data-free is already ~FP "
                                       "(Mistral data-free 1.0 -> EF 0.18 / rotA 0.33)"}
        recipes["rotB_ef"] = {**_band(_K2_ROT_CEILING, _HALF_RECIPE),
                              "basis": "rotB+EF = the reliable full-rotation recoverer (Mistral 0.94)"}
        recommended = "data_free"
        rationale.append("FACT: data-free retention is predicted at/above target => ternarize data-free "
                         "first (cheapest). HYPOTHESIS: adding EF here can HURT — on Mistral-7B, whose "
                         "weights are abs-low, data-free was ~FP but EF collapsed it to 0.18.")
        rationale.append("If data-free actually misses on eval, prefer rotB_ef over ef_pure/rotA_ef.")
    else:  
        rec_recipe, rotA_mid, rotB_mid, note = _recipe_for_collapse(kurt_ratio, _KURT_RATIO_TAU)
        recipes["data_free"] = {**_band(df_mid, _HALF_DEFAULT), "basis": df["basis"]}
        rotA_half = _HALF_RECIPE if rotA_mid is not None else _HALF_DISSOCIATION
        recipes["rotA_ef"] = {**_band(rotA_mid if rotA_mid is not None else 0.6, rotA_half),
                              "basis": "collapse regime: rotA+EF; " + (
                                  "reaches ceiling" if rotA_mid == _K2_ROT_CEILING else "may be partial")}
        recipes["rotB_ef"] = {**_band(rotB_mid, _HALF_RECIPE),
                              "basis": "collapse regime: rotB+EF (fuller rotation) — reliable recoverer"}
        recommended = rec_recipe
        rationale.append("FACT: data-free is predicted below target (collapse regime, like Qwen2.5-1.5B "
                         "K2 at 0.03). EF + rotation is needed to recover (Qwen rotA/rotB ~0.79/0.83).")
        rationale.append(note)

    if mu_w is not None:
        rationale.append(f"CONTEXT: weight incoherence mu(W) median={mu_w:.3f} "
                         f"({'high -> outlier-heavy, quantizes worse data-free' if mu_w > 6.0 else 'moderate'}) "
                         "[QuIP# 2402.04396]. Secondary signal; SQNR drives the data-free estimate.")

    rec_band = recipes[recommended]
    go = go_from_band(rec_band, target)

    if regime == "moe":
        confidence = "medium"   
    elif features_complete:
        confidence = "medium"
    else:
        confidence = "low"

    missing = [k for k, v in (("sqnr_k2", sqnr_k2), ("sqnr_k3", sqnr_k3),
                              ("kurt_ratio", kurt_ratio), ("mu_w", mu_w)) if v is None]
    if missing:
        rationale.append("UNCERTAINTY: features missing " + ",".join(missing) +
                         " -> bands widened, confidence lowered.")

    return {
        "K": K, "task": task, "target": target,
        "regime": regime, "regime_analog": reg["analog"], "signals": reg["signals"],
        "pred_retention_per_recipe": {r: recipes.get(r) for r in RECIPES},
        "recommended_recipe": recommended,
        "recommended_band": {k: rec_band[k] for k in ("lo", "mid", "hi")},
        "confidence": confidence,
        "go_no_go": go,
        "rationale": rationale,
        "is_prior": True,
        "caveat": _CAVEAT,
        "calib_status": calib_status,
        "features_complete": features_complete,
    }

def _resolve_calib(task: str, calib: dict | None):
    if calib is None:
        from .predict_k import _load_calib  
        try:
            calib = _load_calib(None)
        except FileNotFoundError:
            calib = {}
    tasks = calib.get("tasks", {}) if isinstance(calib, dict) else {}
    tcal = tasks.get(task) or tasks.get("math") or {}
    theta = float(tcal.get("theta_db", 5.85))
    sigma = float(tcal.get("sigma_db", 4.10))
    r_inf = float(tcal.get("r_inf", 1.0))
    gamma_fb = calib.get("gamma_universal_db_per_plane") if isinstance(calib, dict) else None
    gamma_fb = float(gamma_fb) if gamma_fb else None
    return theta, sigma, r_inf, gamma_fb, (calib.get("_status", "") if isinstance(calib, dict) else "")

def campaign_points(model: str | None = None, recipe: str | None = None) -> list[dict]:
    pts = CAMPAIGN_POINTS
    if model is not None:
        pts = [p for p in pts if p["model"] == model]
    if recipe is not None:
        pts = [p for p in pts if p["recipe"] == recipe]
    return [dict(p) for p in pts]

def calibration_todo() -> dict:
    return {
        "provenance": _CAMPAIGN_PROVENANCE,
        "unknowns": {
            "_KURT_RATIO_TAU": ("boundary of kurt(FFN)/kurt(residual) separating rotA-suffices (Qwen) "
                                "from needs-rotB (Mistral). Measure the ratio on Qwen2.5-1.5B and "
                                "Mistral-7B-v0.3 with the probe, set tau between them."),
            "_K2_ROT_CEILING/_K2_ROTA_PARTIAL/_MOE_EF_ATTN": ("re-fit the recovered ceilings per family "
                                "once features are measured; current values are campaign-averaged priors."),
            "band_half_widths": "shrink only if a held-out model validates tighter than the current priors.",
            "Llama-3.1-8B": "append its data_free/rotA_ef/rotB_ef points to CAMPAIGN_POINTS (running now).",
            "r_inf_moe": "MoE data-free ceiling (<1) is not fit; MoE bands are widened instead.",
        },
        "how": ("run scripts/rd6_probes.py --probe quantizability on each calibration model to get "
                "features, then fit feature->retention against CAMPAIGN_POINTS (extend "
                "scripts/calibrate_k_predictor.py)."),
    }

def _is_moe(model) -> bool:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int) and v > 1:
                return True
        archs = getattr(cfg, "architectures", None) or []
        if any("moe" in str(a).lower() for a in archs):
            return True
        if "moe" in str(getattr(cfg, "model_type", "")).lower():
            return True
    for name, _ in model.named_modules():
        if ".experts." in name:
            return True
    return False

def _site_of(leaf: str) -> str | None:
    if leaf in _RESIDUAL_LEAVES:
        return "residual"
    if leaf == _FFN_INTER_LEAF:
        return "ffn_intermediate"
    if leaf == _ATTN_OUT_LEAF:
        return "attn_output"
    return None

def _target_linears(model, skip_experts: bool):
    import torch.nn as nn
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in _SKIP_LEAVES or leaf in _ROUTER_LEAVES:
            continue
        if skip_experts and ".experts." in name:
            continue
        if min(mod.weight.shape) < 64:
            continue
        out.append((name, mod, leaf, _site_of(leaf)))
    return out

def _incoherence_W(W) -> float:
    n, m = W.shape
    fro = W.norm().item()
    if fro <= 0:
        return 0.0
    return float(W.abs().max().item() * math.sqrt(n * m) / fro)

def _act_stats(x) -> tuple[float, float]:
    xm = x.reshape(-1, x.shape[-1]).float()
    n, d = xm.shape
    flat = xm.reshape(-1)
    mu = flat.mean()
    var = flat.var(unbiased=False)
    if var.item() <= 0:
        kurt = 0.0
    else:
        kurt = float((((flat - mu) ** 4).mean() / (var ** 2)).item() - 3.0)
    fro = xm.norm().item()
    inc = 0.0 if fro <= 0 else float(xm.abs().max().item() * math.sqrt(n * d) / fro)
    return kurt, inc

def _agg(vals) -> dict | None:
    vals = [v for v in vals if v is not None and math.isfinite(v)]
    if not vals:
        return None
    vs = sorted(vals)
    p90 = vs[min(len(vs) - 1, int(math.ceil(0.9 * len(vs)) - 1))]
    return {"median": round(statistics.median(vs), 4), "p90": round(p90, 4), "n": len(vs)}

def extract_features(model, tokenizer, calib_texts=None, n_calib: int = 128, seqlen: int = 512,
                     sqnr_Ks=(2, 3), group: int = 256, late_frac: float = 0.333,
                     device: str | None = None, measure_sqnr: bool = True) -> dict:
    import torch

    dev = device or (next(model.parameters()).device)
    is_moe = _is_moe(model)
    targets = _target_linears(model, skip_experts=is_moe)
    if not targets:
        raise RuntimeError("no target projection Linears found (q/k/v/o/gate/up/down_proj); "
                           "unsupported module naming?")
    if calib_texts is None:
        calib_texts = _wikitext_texts(n_calib, seqlen, tokenizer)

    mu_by_leaf: dict[str, list] = {}
    mu_by_site: dict[str, list] = {}
    mu_overall: list = []
    for name, mod, leaf, site in targets:
        W = mod.weight.data.float()
        mu = _incoherence_W(W)
        mu_overall.append(mu)
        mu_by_leaf.setdefault(leaf, []).append(mu)
        if site is not None:
            mu_by_site.setdefault(site, []).append(mu)

    kurt_site: dict[str, list] = {"residual": [], "ffn_intermediate": [], "attn_output": []}
    mux_site: dict[str, list] = {"residual": [], "ffn_intermediate": [], "attn_output": []}
    handles = []

    def _mk(site):
        def hook(_mod, inp, _out):
            if not inp or inp[0] is None:
                return
            k, m = _act_stats(inp[0].detach())
            kurt_site[site].append(k)
            mux_site[site].append(m)
        return hook

    for name, mod, leaf, site in targets:
        if site is not None:
            handles.append(mod.register_forward_hook(_mk(site)))
    try:
        with torch.no_grad():
            for text in calib_texts:
                ids = tokenizer(text, return_tensors="pt", truncation=True,
                                max_length=seqlen).input_ids.to(dev)
                if ids.numel() == 0:
                    continue
                model(ids)
    finally:
        for h in handles:
            h.remove()

    act = {}
    for site in ("residual", "ffn_intermediate", "attn_output"):
        act[site] = {"kurtosis": _agg(kurt_site[site]), "mu_x": _agg(mux_site[site])}
    kr = _get({"act": act}, "act", "residual", "kurtosis", "median")
    kf = _get({"act": act}, "act", "ffn_intermediate", "kurtosis", "median")
    
    act["kurt_ratio_ffn_over_residual"] = (round(kf / kr, 4)
                                           if (kr is not None and kr > 0 and kf is not None) else None)
    mr = _get({"act": act}, "act", "residual", "mu_x", "median")
    mf = _get({"act": act}, "act", "ffn_intermediate", "mu_x", "median")
    act["mu_x_ratio_ffn_over_residual"] = (round(mf / mr, 4)
                                           if (mr not in (None, 0) and mf is not None) else None)
    if is_moe:
        act["_moe_note"] = ("MoE: expert-internal Linears skipped (router-gated / fused) -> "
                            "ffn_intermediate site null; the KEY kurt-ratio is unavailable, rely on "
                            "is_moe regime (R6-5).")

    sqnr = {f"K{K}": None for K in sqnr_Ks}
    sqnr_err = None
    if measure_sqnr:
        try:
            sqnr = _measure_sqnr_late(model, tokenizer, calib_texts, sqnr_Ks, group, late_frac,
                                      seqlen, dev)
        except Exception as e:   
            sqnr_err = f"{type(e).__name__}: {e}"

    return {
        "model": getattr(getattr(model, "config", None), "name_or_path", None) or "unknown",
        "arch": (getattr(getattr(model, "config", None), "architectures", None) or ["?"])[0],
        "is_moe": is_moe,
        "n_targets": len(targets),
        "mu_w": {
            "overall": _agg(mu_overall),
            "by_leaf": {k: _agg(v) for k, v in mu_by_leaf.items()},
            "by_site": {k: _agg(v) for k, v in mu_by_site.items()},
        },
        "act": act,
        "sqnr_late_db": {"K2": sqnr.get("K2"), "K3": sqnr.get("K3"), **sqnr},
        "_probe_meta": {
            "n_calib": len(calib_texts), "seqlen": seqlen, "group": group, "late_frac": late_frac,
            "sqnr_Ks": list(sqnr_Ks), "sqnr_error": sqnr_err,
            "sites": {"residual": list(_RESIDUAL_LEAVES), "ffn_intermediate": [_FFN_INTER_LEAF],
                      "attn_output": [_ATTN_OUT_LEAF]},
            "note": ("features are aggregates (median/p90) over calib forwards; kurt-ratio "
                     "FFN/residual is the KEY recipe feature (rotA-suffices vs needs-rotB HYPOTHESIS)."),
        },
    }

def _wikitext_texts(n: int, seqlen: int, tokenizer) -> list[str]:
    from datasets import load_dataset
    try:                                                          
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    except Exception:                                            
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    buf, texts = [], []
    approx_chars = seqlen * 4
    cur = 0
    for row in ds:
        t = row["text"].strip()
        if not t:
            continue
        buf.append(t)
        cur += len(t)
        if cur >= approx_chars:
            texts.append(" ".join(buf))
            buf, cur = [], 0
            if len(texts) >= n:
                break
    if not texts and buf:
        texts.append(" ".join(buf))
    return texts[:n]

def _measure_sqnr_late(model, tokenizer, calib_texts, Ks, group, late_frac, seqlen, dev) -> dict:
    import torch
    from .reconstruct import quantize_matrix_k

    n_hs = None

    def _late_idx(n_layers):
        thr = (1.0 - late_frac) * n_layers
        idx = [i for i in range(1, n_layers + 1) if i >= thr]  
        return idx or [n_layers]

    fp_hs = []
    sig = {}
    with torch.no_grad():
        for text in calib_texts:
            ids = tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=seqlen).input_ids.to(dev)
            if ids.numel() == 0:
                continue
            o = model(ids, output_hidden_states=True)
            hs = o.hidden_states
            if n_hs is None:
                n_hs = len(hs) - 1  
                late = _late_idx(n_hs)
            snap = {i: hs[i][0].float().cpu() for i in late}
            fp_hs.append(snap)
            for i in late:
                sig[i] = sig.get(i, 0.0) + float(snap[i].pow(2).sum().item())
    if n_hs is None:
        raise RuntimeError("no forwards produced hidden states for SQNR")

    targets = _target_linears(model, skip_experts=_is_moe(model))
    out = {}
    for K in Ks:
        saved = []
        try:
            for _n, mod, _l, _s in targets:
                orig = mod.weight.data
                dev_w = orig.device
                kp = quantize_matrix_k(orig.detach().float(), K, group=group)
                deq = kp.dequantize(orig.dtype)
                saved.append((mod, orig.to("cpu", copy=True), dev_w))  
                mod.weight.data = deq                                  
                del orig, kp, deq
            err = {i: 0.0 for i in late}
            with torch.no_grad():
                for p_idx, text in enumerate(calib_texts):
                    ids = tokenizer(text, return_tensors="pt", truncation=True,
                                    max_length=seqlen).input_ids.to(dev)
                    if ids.numel() == 0:
                        continue
                    o = model(ids, output_hidden_states=True)
                    for i in late:
                        hk = o.hidden_states[i][0].float().cpu()
                        err[i] += float((fp_hs[p_idx][i] - hk).pow(2).sum().item())
            tot_sig, tot_err = sum(sig.values()), sum(err.values())
            out[f"K{K}"] = (round(10.0 * math.log10(tot_sig / tot_err), 3)
                            if tot_err > 0 and tot_sig > 0 else None)
            out[f"K{K}_by_late_layer"] = {   
                str(i): (round(10.0 * math.log10(sig[i] / err[i]), 3)
                         if err[i] > 0 and sig[i] > 0 else None) for i in late}
        finally:
            for mod, orig_cpu, dev_w in saved:
                mod.weight.data = orig_cpu.to(dev_w)                   
    return out

def analyze_model(model, tokenizer, calib_texts=None, K: int = 2, task: str = "math",
                  target: float = 0.90, calib: dict | None = None, **extract_kw) -> dict:
    features = extract_features(model, tokenizer, calib_texts, **extract_kw)
    pred = predict_recipes(features, K=K, task=task, target=target, calib=calib)
    return {"features": features, **pred}
