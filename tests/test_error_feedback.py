from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.reconstruct import quantize_matrix_k  

def _llm_like(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inn, generator=g) * 0.05
    w += (torch.rand(out, inn, generator=g) < 0.01) * torch.randn(out, inn, generator=g) * 0.5
    return w

def _make_X_aniso(inn: int, T: int, n_spike: int, spike_var: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(inn, T, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(inn, inn, generator=g))
    d = torch.ones(inn)
    idx = torch.randperm(inn, generator=g)[:n_spike]
    d[idx] = spike_var ** 0.5
    return Q @ (d.unsqueeze(1) * Z)

SHAPES = [(128, 256, 32), (64, 128, 128), (96, 192, 64)]

@pytest.mark.parametrize("out,inn,g", SHAPES)
@pytest.mark.parametrize("K", [2, 3])
def test_default_path_bit_identical(out, inn, g, K):
    w = _llm_like(out, inn)
    a = quantize_matrix_k(w, K, group=g)
    b = quantize_matrix_k(w, K, group=g, H=None)
    assert torch.equal(a.dequantize(), b.dequantize())
    for ca, cb in zip(a.codes, b.codes):
        assert torch.equal(ca, cb)
    for sa, sb in zip(a.scales, b.scales):
        assert torch.equal(sa, sb)

@pytest.mark.parametrize("out,inn,g", SHAPES)
@pytest.mark.parametrize("K", [2, 3])
def test_ef_identity_H_matches_datafree(out, inn, g, K):
    w = _llm_like(out, inn)
    wh_frob = quantize_matrix_k(w, K, group=g).dequantize()
    wh_ef_I = quantize_matrix_k(w, K, group=g, H=torch.eye(inn)).dequantize()
    match = (wh_ef_I - wh_frob).abs().le(1e-5).float().mean().item()
    assert match >= 0.99, f"H=I EF diverged from data-free (match={match:.4f})"

@pytest.mark.parametrize("K", [2, 3])
def test_ef_identity_is_strictly_invariant_across_block_sizes(K):
    w = _llm_like(64, 256, seed=19)
    H = torch.eye(256)
    ref = quantize_matrix_k(w, K, group=64, H=H, ef_block=1)
    lazy = quantize_matrix_k(w, K, group=64, H=H, ef_block=128)
    assert torch.equal(ref.dequantize(), lazy.dequantize())
    for a, b in zip(ref.codes, lazy.codes):
        assert torch.equal(a, b)

@pytest.mark.parametrize("out,inn,g", SHAPES)
@pytest.mark.parametrize("K", [2, 3])
def test_ef_anisotropic_reduces_weighted_error(out, inn, g, K):
    w = _llm_like(out, inn)
    X = _make_X_aniso(inn, 2 * inn, n_spike=max(2, inn // 32), spike_var=25.0, seed=1)
    H = X @ X.t()

    kp_frob = quantize_matrix_k(w, K, group=g)
    kp_ef = quantize_matrix_k(w, K, group=g, H=H)

    def werr(kp):
        return ((w - kp.dequantize()) @ X).pow(2).sum().item()

    e_frob, e_ef = werr(kp_frob), werr(kp_ef)
    assert e_ef < e_frob * 0.999, f"EF did not reduce weighted error: ef={e_ef:.4g} frob={e_frob:.4g}"

    for c in kp_ef.codes:
        assert c.dtype == torch.int8 and set(c.unique().tolist()) <= {-1, 0, 1}
    manual = sum(s.repeat_interleave(kp_ef.group, dim=1) * c.float()
                 for c, s in zip(kp_ef.codes, kp_ef.scales))
    assert torch.equal(kp_ef.dequantize(), manual)

def test_ef_dead_columns_do_not_break():
    w = _llm_like(64, 128)
    X = _make_X_aniso(128, 256, n_spike=4, spike_var=25.0, seed=2)
    X[10] = 0.0  
    H = X @ X.t()
    kp = quantize_matrix_k(w, 2, group=32, H=H)
    assert torch.isfinite(kp.dequantize()).all()

@pytest.mark.parametrize("K", [2, 3])
def test_lazy_block_matches_column_reference(K):
    w = _llm_like(96, 256, seed=13)
    X = _make_X_aniso(256, 512, n_spike=8, spike_var=25.0, seed=14)
    H = X @ X.t()
    ref = quantize_matrix_k(w, K, group=64, H=H, ef_block=1).dequantize()
    lazy = quantize_matrix_k(w, K, group=64, H=H, ef_block=128).dequantize()
    rel = (lazy - ref).norm() / ref.norm().clamp_min(1e-12)
    assert rel <= 1e-4, f"lazy-block rel-Frobenius diff={rel:.3e}"

def test_lazy_block_asym1_matches_column_reference():
    w = _llm_like(96, 256, seed=15)
    X = _make_X_aniso(256, 512, n_spike=8, spike_var=25.0, seed=16)
    H = X @ X.t()
    ref = quantize_matrix_k(w, 1, group=64, H=H, asym=True, ef=True, ef_block=1).dequantize()
    lazy = quantize_matrix_k(w, 1, group=64, H=H, asym=True, ef=True, ef_block=128).dequantize()
    rel = (lazy - ref).norm() / ref.norm().clamp_min(1e-12)
    assert rel <= 1e-4, f"asym lazy-block rel-Frobenius diff={rel:.3e}"
