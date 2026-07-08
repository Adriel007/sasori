from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.pack import (  
    _pack_trits_2bit, _unpack_trits_2bit, bytes_per_block, pack_dualplane, unpack_dualplane,
)
from sasori.reconstruct import DualPlane, quantize_matrix  

def _llm_like(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g) * 0.05
    w += (torch.rand(out, inn, generator=g) < 0.01) * torch.randn(out, inn, generator=g) * 0.5
    return w

def test_trit_primitive_roundtrip():
    codes = np.random.RandomState(0).randint(-1, 2, size=4096).astype(np.int8)
    packed = _pack_trits_2bit(codes)
    assert packed.dtype == np.uint8 and packed.size == codes.size // 4
    back = _unpack_trits_2bit(packed, codes.size)
    assert np.array_equal(back, codes)

@pytest.mark.parametrize("out,inn,g", [(64, 256, 128), (128, 512, 128), (32, 768, 128)])
def test_block_layout_size(out, inn, g):
    data = pack_dualplane(quantize_matrix(_llm_like(out, inn), group=g, niter=20))
    assert len(data) == out * (inn // g) * bytes_per_block(g)
    assert bytes_per_block(g) == g // 2 + 4          

@pytest.mark.parametrize("out,inn,g", [(64, 256, 128), (128, 512, 128), (32, 768, 128)])
def test_pack_unpack_roundtrip(out, inn, g):
    dp = quantize_matrix(_llm_like(out, inn), group=g, niter=20)
    dp2 = unpack_dualplane(pack_dualplane(dp), out, inn, g)
    
    assert torch.equal(dp2.codes1, dp.codes1) and torch.equal(dp2.codes2, dp.codes2)
    assert torch.equal(dp2.scale1, dp.scale1.half().float())
    assert torch.equal(dp2.scale2, dp.scale2.half().float())

    ref = DualPlane(dp.codes1, dp.codes2, dp.scale1.half().float(), dp.scale2.half().float(), g)
    assert torch.equal(dp2.dequantize(), ref.dequantize())
    
    assert (dp2.dequantize() - dp.dequantize()).abs().max() < 1e-3 * dp.dequantize().abs().max()
