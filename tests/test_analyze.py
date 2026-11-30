from __future__ import annotations

import os
import subprocess
import sys
import types

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
sys.path.insert(0, _SRC)

try:
    import sasori.analyze as A  
except ModuleNotFoundError as _e:      
    if _e.name != "torch":
        raise
    for _k in [m for m in list(sys.modules) if m == "sasori" or m.startswith("sasori.")]:
        del sys.modules[_k]
    _pkg = types.ModuleType("sasori")
    _pkg.__path__ = [os.path.join(_SRC, "sasori")]
    sys.modules["sasori"] = _pkg
    import sasori.predict_k  
    import sasori.analyze as A  

from sasori.analyze import (  
    RECIPES, calibration_todo, campaign_points, classify_regime, go_from_band,
    predict_data_free, predict_recipes,
)

_CALIB = {"tasks": {"math": {"theta_db": 5.85, "sigma_db": 4.10, "r_inf": 1.0}},
          "gamma_universal_db_per_plane": 14.86, "_status": "test-calib"}

def _feat(sqnr_k2=None, sqnr_k3=None, is_moe=False, kurt_ratio=None, mu_w=5.0,
          kurt_res=8.0, kurt_ffn=None):
    ffn = {"kurtosis": ({"median": kurt_ffn} if kurt_ffn is not None else None)}
    return {
        "is_moe": is_moe,
        "mu_w": {"overall": ({"median": mu_w} if mu_w is not None else None)},
        "act": {
            "residual": {"kurtosis": {"median": kurt_res}},
            "ffn_intermediate": ffn,
            "kurt_ratio_ffn_over_residual": kurt_ratio,
        },
        "sqnr_late_db": {"K2": sqnr_k2, "K3": sqnr_k3},
    }

def test_import_is_torch_free():

    code = (
        "import sys; sys.path.insert(0, %r); import sasori.analyze; "
        "assert 'torch' not in sys.modules, 'torch pulled by sasori.analyze'" % _SRC
    )
    subprocess.run([sys.executable, "-c", code], check=True)

def test_band_clamps_and_orders():
    b = A._band(0.95, 0.30)
    assert b["hi"] == 1.0 and 0.0 <= b["lo"] <= b["mid"] <= b["hi"] <= 1.0
    b2 = A._band(-0.1, 0.05)
    assert b2["lo"] == 0.0 and b2["mid"] == 0.0

def test_go_from_band_thresholds():
    assert go_from_band({"lo": 0.92, "mid": 0.95, "hi": 0.98}, 0.90) == "go"
    assert go_from_band({"lo": 0.80, "mid": 0.92, "hi": 0.99}, 0.90) == "go"       
    assert go_from_band({"lo": 0.50, "mid": 0.80, "hi": 0.95}, 0.90) == "borderline"
    assert go_from_band({"lo": 0.10, "mid": 0.30, "hi": 0.55}, 0.90) == "no_go"

def test_predict_data_free_reuses_probit_monotone():
    lo = predict_data_free(-2.0, 3.0, K=2, theta=5.85, sigma=4.10)
    hi = predict_data_free(20.0, 27.0, K=2, theta=5.85, sigma=4.10)
    assert lo["mid"] < 0.2 and hi["mid"] > 0.9        
    assert lo["estimable"] and "probit" in lo["basis"]

def test_predict_data_free_k2_only_widens_band():
    both = predict_data_free(2.0, 9.0, K=2, theta=5.85, sigma=4.10)
    k2only = predict_data_free(2.0, None, K=2, theta=5.85, sigma=4.10, gamma_fallback=14.86)
    assert k2only["half_width"] > both["half_width"]  

def test_predict_data_free_no_sqnr_not_estimable():
    r = predict_data_free(None, None, K=2, theta=5.85, sigma=4.10)
    assert r["estimable"] is False and r["half_width"] >= 0.30

def test_classify_regime_moe_wins():
    r = classify_regime(_feat(sqnr_k2=20.0, is_moe=True), df_mid=0.99, target=0.90)
    assert r["regime"] == "moe"

def test_classify_regime_collapse_vs_ok():
    assert classify_regime(_feat(), df_mid=0.03, target=0.90)["regime"] == "collapse_recoverable"
    assert classify_regime(_feat(), df_mid=0.99, target=0.90)["regime"] == "data_free_ok"

def test_classify_regime_tolerates_missing_features():
    r = classify_regime({}, df_mid=0.5, target=0.90)          
    assert r["regime"] in ("collapse_recoverable", "data_free_ok", "moe")

def _assert_contract(pred):
    for key in ("pred_retention_per_recipe", "recommended_recipe", "confidence", "go_no_go",
                "rationale", "is_prior", "caveat"):
        assert key in pred, key
    assert pred["is_prior"] is True
    assert pred["confidence"] in ("low", "medium"), "confidence must never be high/certain"
    assert pred["go_no_go"] in ("go", "borderline", "no_go")
    assert pred["recommended_recipe"] in RECIPES
    
    cav = pred["caveat"].lower()
    assert "prior" in cav and "oracle" in cav
    
    for r in RECIPES:
        band = pred["pred_retention_per_recipe"][r]
        assert band is not None and 0.0 <= band["lo"] <= band["mid"] <= band["hi"] <= 1.0
        assert band["half_width"] > 0.0
    assert isinstance(pred["rationale"], list) and pred["rationale"]

def test_moe_recommends_data_free_and_flags_collapse():
    pred = predict_recipes(_feat(sqnr_k2=6.0, sqnr_k3=13.0, is_moe=True), K=2, calib=_CALIB)
    _assert_contract(pred)
    assert pred["regime"] == "moe"
    assert pred["recommended_recipe"] == "data_free"
    
    assert pred["pred_retention_per_recipe"]["rotA_ef"]["mid"] < 0.5
    assert any("router" in s.lower() for s in pred["rationale"])

def test_data_free_ok_recommends_data_free_and_warns_ef_can_hurt():
    pred = predict_recipes(_feat(sqnr_k2=20.0, sqnr_k3=27.0), K=2, target=0.90, calib=_CALIB)
    _assert_contract(pred)
    assert pred["regime"] == "data_free_ok"
    assert pred["recommended_recipe"] == "data_free"
    assert pred["go_no_go"] == "go"
    assert any("hurt" in s.lower() for s in pred["rationale"])   

def test_collapse_recommends_rotation_and_data_free_is_no_go():
    pred = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=3.0), K=2, target=0.90, calib=_CALIB)
    _assert_contract(pred)
    assert pred["regime"] == "collapse_recoverable"
    assert pred["recommended_recipe"] in ("rotA_ef", "rotB_ef")
    assert pred["pred_retention_per_recipe"]["data_free"]["hi"] < 0.90   

def test_kurt_ratio_switches_rotA_vs_rotB(monkeypatch):
    monkeypatch.setattr(A, "_KURT_RATIO_TAU", 2.0)              
    low = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=3.0, kurt_ratio=1.0, kurt_ffn=8.0),
                          K=2, target=0.90, calib=_CALIB)
    high = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=3.0, kurt_ratio=5.0, kurt_ffn=40.0),
                           K=2, target=0.90, calib=_CALIB)
    assert low["recommended_recipe"] == "rotA_ef"
    assert high["recommended_recipe"] == "rotB_ef"

def test_default_tau_is_uncalibrated_and_prefers_safe_rotB():
    assert A._KURT_RATIO_TAU is None                             
    pred = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=3.0, kurt_ratio=5.0), K=2, calib=_CALIB)
    assert pred["recommended_recipe"] == "rotB_ef"
    assert any("not yet calibrated" in s.lower() or "todo(main)" in s.lower() for s in pred["rationale"])

def test_missing_features_lowers_confidence():
    full = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=3.0, kurt_ratio=1.0, mu_w=5.0), calib=_CALIB)
    sparse = predict_recipes(_feat(sqnr_k2=-2.0, sqnr_k3=None, kurt_ratio=None, mu_w=None), calib=_CALIB)
    assert sparse["confidence"] == "low"
    assert full["features_complete"] and not sparse["features_complete"]

def test_never_asserts_certainty_across_regimes():
    for f in (_feat(sqnr_k2=6.0, sqnr_k3=13.0, is_moe=True),
              _feat(sqnr_k2=20.0, sqnr_k3=27.0),
              _feat(sqnr_k2=-2.0, sqnr_k3=3.0),
              _feat()):                                          
        pred = predict_recipes(f, calib=_CALIB)
        assert pred["confidence"] != "high"
        assert pred["is_prior"] is True

def test_campaign_points_filter_and_coverage():
    all_pts = campaign_points()
    models = {p["model"] for p in all_pts}
    assert {"Qwen2.5-1.5B", "Mistral-7B-v0.3", "Qwen3-30B-A3B"} <= models
    
    mis = {p["recipe"]: p["retention"] for p in campaign_points("Mistral-7B-v0.3")}
    assert mis["rotA_ef"] < mis["rotB_ef"]
    
    moe = {p["recipe"]: p["retention"] for p in campaign_points("Qwen3-30B-A3B")}
    assert moe["ef_attn"] < moe["data_free"]

def test_calibration_todo_lists_open_weights():
    todo = calibration_todo()
    assert "_KURT_RATIO_TAU" in todo["unknowns"]
    assert "Llama-3.1-8B" in todo["unknowns"]
