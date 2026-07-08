from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.reconstruct import quantize_matrix  

_REF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "ternary-boost", "scripts",
)
sys.path.insert(0, _REF)
try:
    import ptqtp  
    HAVE_REF = hasattr(ptqtp, "reconstruct_parts")
except Exception:  
    HAVE_REF = False

def _llm_like(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g) * 0.05
    w += (torch.rand(out, inn, generator=g) < 0.01) * torch.randn(out, inn, generator=g) * 0.5
    return w

SHAPES = [(256, 512, 32), (128, 768, 128), (64, 256, 64), (100, 300, 300)]  

@pytest.mark.parametrize("out,inn,g", SHAPES)
def test_codes_are_ternary_and_shaped(out, inn, g):
    dp = quantize_matrix(_llm_like(out, inn), group=g, niter=30)
    ng = inn // g if inn % g == 0 else 1
    assert dp.codes1.dtype == torch.int8 and dp.codes2.dtype == torch.int8
    assert set(dp.codes1.unique().tolist()) <= {-1, 0, 1}
    assert set(dp.codes2.unique().tolist()) <= {-1, 0, 1}
    assert dp.codes1.shape == (out, inn) and dp.scale1.shape == (out, ng)

@pytest.mark.parametrize("out,inn,g", SHAPES)
def test_dequantize_roundtrips_to_own_codes(out, inn, g):
    dp = quantize_matrix(_llm_like(out, inn), group=g, niter=30)
    wh = dp.dequantize()
    
    s1 = dp.scale1.repeat_interleave(dp.group, dim=1)
    s2 = dp.scale2.repeat_interleave(dp.group, dim=1)
    manual = s1 * dp.codes1.float() + s2 * dp.codes2.float()
    assert torch.equal(wh, manual)

@pytest.mark.skipif(not HAVE_REF, reason="reference ptqtp.reconstruct_parts not importable")
@pytest.mark.parametrize("out,inn,g", SHAPES)
def test_equivalent_to_reference_oracle(out, inn, g):
    w = _llm_like(out, inn)
    wh_sasori = quantize_matrix(w, group=g, niter=30).dequantize()
    wh_ref = ptqtp.reconstruct(w, "joint2", group=g, niter=30)
    assert torch.allclose(wh_sasori, wh_ref, atol=0.0, rtol=0.0),        f"max|Δ|={(wh_sasori - wh_ref).abs().max().item():.3e}"
