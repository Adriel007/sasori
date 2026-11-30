from __future__ import annotations

import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_ROOT, "sasori", "src"))
sys.path.insert(0, os.path.join(_ROOT, "sasori", "scripts"))
from rd2_gptq_ef import gptq_ternary_kplane, gptq_ternary_kplane_batched  

def _aniso_H(inn: int, gen: torch.Generator, n_spike: int = 3, spike: float = 5.0) -> torch.Tensor:
    X = torch.randn(inn, max(inn * 2, 64), generator=gen)
    Q, _ = torch.linalg.qr(torch.randn(inn, inn, generator=gen))
    d = torch.ones(inn)
    d[:min(n_spike, inn)] = spike
    X = Q @ (d.unsqueeze(1) * X)
    return X @ X.t()

def _batch(B: int, out: int, inn: int, seed: int, dead_col: int | None = None):
    gen = torch.Generator().manual_seed(seed)
    Ws, Hs = [], []
    for _ in range(B):
        Ws.append(torch.randn(out, inn, generator=gen))
        H = _aniso_H(inn, gen)
        if dead_col is not None:                       
            H[dead_col, :] = 0.0
            H[:, dead_col] = 0.0
        Hs.append(H)
    return Ws, Hs

@pytest.mark.parametrize(
    "B,out,inn,K,g",
    [
        (3, 16, 32, 2, 16),    
        (4, 24, 48, 3, 16),    
        (5, 8, 64, 2, 64),     
        (2, 32, 96, 3, 32),
        (3, 16, 40, 2, 7),     
    ],
)
def test_batched_matches_unitary(B, out, inn, K, g):
    Ws, Hs = _batch(B, out, inn, seed=B * 13 + K)
    Wb = torch.stack([w.float() for w in Ws])
    Hb = torch.stack(Hs)
    Wh_b, codes_b, scales_b = gptq_ternary_kplane_batched(Wb, Hb, K, g, percdamp=0.01)
    for i in range(B):
        Wh_u, codes_u, scales_u = gptq_ternary_kplane(Ws[i].float(), Hs[i], K, g, percdamp=0.01)
        
        assert (Wh_b[i] - Wh_u).abs().max().item() <= 1e-10, f"Wh mismatch at slice {i}"
        for k in range(K):
            assert torch.equal(codes_b[k][i], codes_u[k]), f"codes[{k}] mismatch at slice {i}"
            assert torch.equal(scales_b[k][i], scales_u[k]), f"scales[{k}] mismatch at slice {i}"

def test_batched_matches_unitary_dead_column():
    B, out, inn, K, g = 3, 16, 32, 2, 16
    Ws, Hs = _batch(B, out, inn, seed=99, dead_col=5)
    Wh_b, codes_b, _ = gptq_ternary_kplane_batched(torch.stack([w.float() for w in Ws]),
                                                   torch.stack(Hs), K, g, percdamp=0.01)
    for i in range(B):
        Wh_u, codes_u, _ = gptq_ternary_kplane(Ws[i].float(), Hs[i], K, g, percdamp=0.01)
        assert (Wh_b[i] - Wh_u).abs().max().item() <= 1e-10
        for k in range(K):
            assert torch.equal(codes_b[k][i], codes_u[k])

def test_output_shapes():
    B, out, inn, K, g = 3, 16, 32, 2, 16
    Ws, Hs = _batch(B, out, inn, seed=1)
    Wh, codes, scales = gptq_ternary_kplane_batched(torch.stack([w.float() for w in Ws]),
                                                    torch.stack(Hs), K, g)
    assert Wh.shape == (B, out, inn)
    assert len(codes) == K and len(scales) == K
    assert codes[0].shape == (B, out, inn) and codes[0].dtype == torch.int8
    assert scales[0].shape == (B, out, inn // g)
