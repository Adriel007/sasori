from __future__ import annotations

import json
import sys
from pathlib import Path

_MM_KEYS = ("vision_config", "audio_config", "whisper_config", "vision_encoder",
            "vision_tower_config", "mm_projector_config")

_MM_ARCH = ("VLForConditionalGeneration", "VLForCausalLM", "OmniMoeForConditionalGeneration",
            "OmniForConditionalGeneration", "MllamaFor", "Phi4MM", "Phi4Multimodal",
            "MultiModalityCausalLM", "VisionEncoderDecoder", "VisionText2Text")

_TEXT_ALIASES = ("text_config", "llm_config", "lm_config", "language_config")
_MOE_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")

def _as_count(v) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

def _n_experts(cfg: dict) -> int:
    merged = dict(cfg)
    for alias in _TEXT_ALIASES:
        sub = cfg.get(alias)
        if isinstance(sub, dict):
            merged.update(sub)                      
    n = max((_as_count(merged.get(k)) for k in _MOE_KEYS), default=0)
    ffn = merged.get("ffn_config")                  
    if isinstance(ffn, dict):
        n = max(n, _as_count(ffn.get("moe_num_experts")))
    return n

def guard_architecture(hf_dir: str | Path, a) -> None:
    cfg_path = Path(hf_dir) / "config.json"
    if not cfg_path.is_file():                      
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception as e:                          
        print(f"[guard] WARN cannot read {cfg_path}: {e}", file=sys.stderr)
        return
    if not isinstance(cfg, dict):
        return
    archs = " ".join(cfg.get("architectures") or [])
    _ack_mm = getattr(a, "lm_only", False) or getattr(a, "quant_vision", False)
    if (any(k in cfg for k in _MM_KEYS) or any(t in archs for t in _MM_ARCH)) and not _ack_mm:
        raise SystemExit(
            f"multimodal checkpoint detected (architectures={archs!r}): sasori quantizes the TEXT tower "
            "ONLY and emits NO mmproj — the vision/audio tensors are dropped by the conversion package, "
            "so the result would be a text-only model, silently. Choose ONE on purpose: --lm-only "
            "(ternary text tower, no mmproj — make it separately with `convert_hf_to_gguf.py --mmproj`), "
            "or --quant-vision (full-VLM: ternary text tower + a ternary mmproj emitted as a sibling).")
    n_exp = _n_experts(cfg)
    if n_exp > 1 and (getattr(a, "rot", False) or getattr(a, "rotb", False)):
        flag = "--rotb" if getattr(a, "rotb", False) else "--rot"
        raise SystemExit(
            f"{flag} on a MoE checkpoint ({n_exp} experts): the output-side fused rotation is MEASURED at "
            "-46 to -59pp retention (R7/R8/R9 — quantizing densified weights flips 37-51% of the router "
            "top-8). There is NO supported rotated-MoE recipe today: the input-side fold-local path that "
            "preserves the gate is designed but not built (`--moe` refuses on purpose). Quantize the MoE "
            "data-free (drop the rotation flag) — that is the measured-good recipe.")
