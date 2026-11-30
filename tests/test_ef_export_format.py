from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.pack import QK_SUPER, bytes_per_block_k, pack_kplane  
from sasori.reconstruct import quantize_matrix_k  

def _w(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, inn, generator=g) * 0.05

def _aniso_H(inn: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(inn, 2 * inn, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(inn, inn, generator=g))
    d = torch.ones(inn)
    d[torch.randperm(inn, generator=g)[: max(2, inn // 32)]] = 5.0     
    X = Q @ (d.unsqueeze(1) * Z)
    return X @ X.t()

SHAPES = [(64, 256, 256), (128, 256, 64), (64, 512, 128)]

@pytest.mark.parametrize("out,inn,g", SHAPES)
@pytest.mark.parametrize("K", [2, 3])
def test_ef_pack_same_format_and_lower_weighted_error(out, inn, g, K):
    w = _w(out, inn)
    H = _aniso_H(inn)

    kp_df = quantize_matrix_k(w, K, group=g)              
    kp_ef = quantize_matrix_k(w, K, group=g, H=H)         

    b_df = pack_kplane(kp_df)
    b_ef = pack_kplane(kp_ef)
    expected = out * (inn // QK_SUPER) * bytes_per_block_k(QK_SUPER, K, g)
    assert len(b_df) == len(b_ef) == expected

    assert any(not torch.equal(a, b) for a, b in zip(kp_ef.codes, kp_df.codes))

    def werr(kp) -> float:
        e = w - kp.dequantize()
        return torch.einsum("oi,ij,oj->", e, H, e).item()

    assert werr(kp_ef) <= werr(kp_df) * (1 + 1e-6)

    assert kp_ef.ef_used and not kp_df.ef_used
    for c in kp_ef.codes:
        assert c.dtype == torch.int8 and set(c.unique().tolist()) <= {-1, 0, 1}

def test_datafree_pack_unchanged_by_ef_feature():
    w = _w(96, 256, seed=3)
    a = quantize_matrix_k(w, 3, group=64)
    b = quantize_matrix_k(w, 3, group=64, H=None)
    assert pack_kplane(a) == pack_kplane(b)
