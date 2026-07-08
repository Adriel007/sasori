from __future__ import annotations

import math
import os
import sys
from statistics import NormalDist

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.predict_k import predict_from_sqnr, probit_retention  

_N = NormalDist()

def _manual_R(sqnr2, sqnr3, K, theta, sigma, r_inf=1.0):
    gamma = sqnr3 - sqnr2
    a = sqnr2 - 2.0 * gamma
    return r_inf * _N.cdf((a + gamma * K - theta) / sigma)

def _manual_kmin(sqnr2, sqnr3, theta, sigma, target, r_inf=1.0):
    gamma = sqnr3 - sqnr2
    a = sqnr2 - 2.0 * gamma
    z = _N.inv_cdf(target / r_inf)
    raw = math.ceil((theta + sigma * z - a) / gamma - 1e-9)
    return max(2, min(5, raw))

def test_gamma_and_offset_definition():
    out = predict_from_sqnr(2.0, 8.0, theta=3.4, sigma=2.5, target=0.95)
    assert out["gamma"] == pytest.approx(6.0)
    assert out["offset_a"] == pytest.approx(2.0 - 2 * 6.0)   

@pytest.mark.parametrize("sqnr2,sqnr3,theta,sigma,target", [
    (2.0, 8.0, 3.4, 2.5, 0.95),
    (1.0, 5.0, 0.0, 3.0, 0.90),
    (-4.0, 2.0, 9.0, 3.0, 0.95),
    (6.0, 12.0, 3.4, 2.5, 0.99),
    (0.0, 7.0, 5.0, 2.0, 0.80),
])
def test_suggested_k_matches_manual_formula(sqnr2, sqnr3, theta, sigma, target):
    out = predict_from_sqnr(sqnr2, sqnr3, theta, sigma, target=target)
    assert out["suggested_K"] == _manual_kmin(sqnr2, sqnr3, theta, sigma, target)

@pytest.mark.parametrize("sqnr2,sqnr3,theta,sigma", [
    (2.0, 8.0, 3.4, 2.5),
    (-4.0, 2.0, 9.0, 3.0),
])
def test_predicted_R_curve_matches_manual(sqnr2, sqnr3, theta, sigma):
    out = predict_from_sqnr(sqnr2, sqnr3, theta, sigma, target=0.95)
    for K in range(2, 6):
        assert out["predicted_R"][K] == pytest.approx(
            _manual_R(sqnr2, sqnr3, K, theta, sigma), abs=1e-12)

def test_suggested_k_is_smallest_reaching_target():
    out = predict_from_sqnr(2.0, 8.0, theta=3.4, sigma=2.5, target=0.95)
    K = out["suggested_K"]
    assert out["predicted_R"][K] >= 0.95
    if K > 2:
        assert out["predicted_R"][K - 1] < 0.95

def test_probit_retention_consistency():
    
    out = predict_from_sqnr(1.0, 5.0, theta=0.0, sigma=3.0, target=0.9)
    a, gamma = out["offset_a"], out["gamma"]
    for K in range(2, 6):
        assert probit_retention(a, gamma, K, 0.0, 3.0) == pytest.approx(out["predicted_R"][K])

def test_clamp_low_when_k2_already_passes():
    
    out = predict_from_sqnr(20.0, 27.0, theta=3.4, sigma=2.5, target=0.95)
    assert out["suggested_K"] == 2
    assert out["predicted_R"][2] >= 0.95
    assert out["warning"] is None

def test_ceiling_within_range_warns_and_clamps_high():
    
    out = predict_from_sqnr(-30.0, -28.0, theta=20.0, sigma=2.0, target=0.95)
    assert out["suggested_K"] == 5
    assert out["predicted_R"][5] < 0.95
    assert out["warning"] is not None and "ceiling" in out["warning"]

def test_r_inf_ceiling_below_target_warns():
    
    out = predict_from_sqnr(5.0, 12.0, theta=3.4, sigma=2.5, target=0.95, r_inf=0.90)
    assert out["warning"] is not None and "ceiling" in out["warning"]
    assert all(R <= 0.90 for R in out["predicted_R"].values())
    assert out["suggested_K"] == 5

def test_degenerate_gamma_non_positive_warns():
    
    out = predict_from_sqnr(10.0, 8.0, theta=3.4, sigma=2.5, target=0.95)
    assert out["gamma"] == pytest.approx(-2.0)
    assert out["warning"] is not None and "gamma_hat" in out["warning"]

def test_invalid_params_raise():
    with pytest.raises(ValueError):
        predict_from_sqnr(2.0, 8.0, theta=3.4, sigma=0.0, target=0.95)     
    with pytest.raises(ValueError):
        predict_from_sqnr(2.0, 8.0, theta=3.4, sigma=2.5, target=1.0)      
    with pytest.raises(ValueError):
        predict_from_sqnr(2.0, 8.0, theta=3.4, sigma=2.5, target=0.95, r_inf=1.5)
