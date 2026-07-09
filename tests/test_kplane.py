from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.pack import (  
    bytes_per_block_k, pack_dualplane, pack_kplane, unpack_kplane,
)
from sasori.reconstruct import KPlane, quantize_matrix, quantize_matrix_k  

def _llm_like(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g) * 0.05
    w += (torch.rand(out, inn, generator=g) < 0.01) * torch.randn(out, inn, generator=g) * 0.5
    return w

def _nrmse(w: torch.Tensor, wh: torch.Tensor) -> float:
    return (w - wh).norm().item() / w.norm().clamp(min=1e-9).item()

@pytest.mark.parametrize("out,inn", [(64, 256), (128, 512), (32, 768)])
def test_kplane_k2_equals_dualplane(out, inn):
    dp = quantize_matrix(_llm_like(out, inn), group=256, niter=20)
    kp = KPlane.from_dualplane(dp)
    assert kp.K == 2
    assert pack_kplane(kp) == pack_dualplane(dp)          
    
    assert torch.equal(kp.dequantize(), dp.dequantize())

@pytest.mark.parametrize("g,K", [(256, 3), (128, 3), (64, 2), (32, 4), (32, 1)])
def test_kplane_block_size(g, K):
    nsub = 256 // g                                       
    assert bytes_per_block_k(256, K, g) == K * 64 + K * nsub * 2
    kp = quantize_matrix_k(_llm_like(64, 512), K, group=g, niter=10)   
    data = pack_kplane(kp)
    assert len(data) == 64 * (512 // 256) * bytes_per_block_k(256, K, g)
    if g == 256 and K == 3:                               
        assert bytes_per_block_k(256, 3, 256) == 198
        assert 198 * 8 / 256 == pytest.approx(6.1875)

@pytest.mark.parametrize("out,inn,g,K", [
    (64, 256, 256, 3), (128, 512, 128, 3), (32, 768, 256, 3),
    (64, 256, 256, 1), (48, 512, 64, 1), (64, 512, 32, 4), (48, 512, 128, 4), (64, 512, 64, 2),
])
def test_kplane_roundtrip(out, inn, g, K):
    kp = quantize_matrix_k(_llm_like(out, inn), K, group=g, niter=15)
    kp2 = unpack_kplane(pack_kplane(kp), out, inn, g, K)
    assert kp2.K == K
    for k in range(K):                                   
        assert torch.equal(kp2.codes[k], kp.codes[k])
        assert torch.equal(kp2.scales[k], kp.scales[k].half().float())
    
    ref = KPlane([kp.codes[k] for k in range(K)], [kp.scales[k].half().float() for k in range(K)], g)
    assert torch.equal(kp2.dequantize(), ref.dequantize())

@pytest.mark.parametrize("rows,inn,rc", [(512, 1024, 50000), (2000, 768, 4000), (300, 2048, 100)])
def test_chunking_bit_identical(rows, inn, rc):
    w = _llm_like(rows, inn)
    a = quantize_matrix_k(w, 3, group=256, niter=20, row_chunk=0)
    b = quantize_matrix_k(w, 3, group=256, niter=20, row_chunk=rc)
    for k in range(3):
        assert torch.equal(a.codes[k], b.codes[k]) and torch.equal(a.scales[k], b.scales[k])
    assert torch.equal(a.dequantize(), b.dequantize())

def test_kplane_nrmse_monotone():
    w = _llm_like(128, 512)
    e = [_nrmse(w, quantize_matrix_k(w, K, group=128, niter=25).dequantize()) for K in (1, 2, 3)]
    assert e[0] > e[1] > e[2]                             
    assert e[2] < 0.5 * e[0]
