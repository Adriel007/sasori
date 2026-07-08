from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.linear import DualTernaryLinear  
from sasori.pack import pack_dualplane  
from sasori.reconstruct import quantize_matrix  

_REF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "ternary-boost", "scripts",
)
sys.path.insert(0, _REF)
try:
    import ptqtp  
    HAVE_REF = True
except Exception:  
    HAVE_REF = False

def _llm_like(out, inn, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g) * 0.05
    w += (torch.rand(out, inn, generator=g) < 0.02) * torch.randn(out, inn, generator=g) * 0.8
    return w

def test_outlier_stored_and_count():
    w = _llm_like(128, 256)
    dp = quantize_matrix(w, group=64, niter=20, outlier_frac=0.01)
    assert dp.has_outliers
    k = round(0.01 * w.numel())
    assert dp.outlier_idx.numel() >= k and dp.outlier_idx.dtype == torch.int64
    assert dp.outlier_val.dtype == torch.float16

def test_outliers_lower_error():
    w = _llm_like(128, 256)

    e0 = (quantize_matrix(w, group=64, niter=20).dequantize() - w).norm()
    e1 = (quantize_matrix(w, group=64, niter=20, outlier_frac=0.03).dequantize() - w).norm()
    assert e1 < e0

@pytest.mark.skipif(not HAVE_REF, reason="reference ptqtp not importable")
@pytest.mark.parametrize("of", [0.005, 0.02])
def test_equivalent_to_reference_with_outliers(of):
    w = _llm_like(256, 512)
    wh = quantize_matrix(w, group=128, niter=30, outlier_frac=of).dequantize()
    wh_ref = ptqtp.reconstruct(w, "joint2", group=128, niter=30, outlier_frac=of)
    
    assert (wh - wh_ref).abs().max() < 1e-3 * w.abs().max()

def test_pack_refuses_outliers_loudly():
    dp = quantize_matrix(_llm_like(64, 128), group=64, niter=20, outlier_frac=0.02)
    with pytest.raises(NotImplementedError):
        pack_dualplane(dp)

def test_outlier_sidecar_roundtrip():
    from sasori.pack import pack_outliers, unpack_outliers
    idx = torch.tensor([3, 17, 9001, 250000], dtype=torch.int64)
    val = torch.tensor([0.41, -1.3, 2.7, -0.05])
    i2, v2 = unpack_outliers(pack_outliers(idx, val))
    assert torch.equal(i2, idx)
    assert torch.equal(v2, val.half().float())
    
    ie, ve = unpack_outliers(pack_outliers(None, None))
    assert ie.numel() == 0 and ve.numel() == 0

def test_pack_kplane_full_roundtrip():
    from sasori.pack import pack_kplane_full, unpack_kplane_full
    from sasori.reconstruct import KPlane
    g = 128
    dp = quantize_matrix(_llm_like(64, 512), group=g, niter=20, outlier_frac=0.02)
    kp = KPlane.from_dualplane(dp)
    assert kp.has_outliers
    blocks, side = pack_kplane_full(kp)
    kp2 = unpack_kplane_full(blocks, side, 64, 512, g, 2)
    assert kp2.has_outliers
    
    ref = KPlane([dp.codes1, dp.codes2], [dp.scale1.half().float(), dp.scale2.half().float()], g,
                 outlier_idx=dp.outlier_idx, outlier_val=dp.outlier_val)
    assert torch.equal(kp2.dequantize(), ref.dequantize())

def test_linear_with_outliers_state_dict_roundtrip():
    lin = nn.Linear(256, 128)
    lin.weight.data *= 0.05
    ql = DualTernaryLinear.from_linear(lin, group=64, niter=20, outlier_frac=0.02)
    assert ql.outlier_idx.numel() > 0
    ql2 = DualTernaryLinear(
        torch.zeros(128, 256, dtype=torch.int8), torch.zeros(128, 256, dtype=torch.int8),
        torch.zeros(128, 4, dtype=torch.float16), torch.zeros(128, 4, dtype=torch.float16),
        group=64, in_features=256, out_features=128, bias=lin.bias.data,
    )
    ql2.load_state_dict(ql.state_dict())
    assert torch.equal(ql.dequantized_weight(), ql2.dequantized_weight())
