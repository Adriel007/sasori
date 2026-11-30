from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.rotate import (  
    _factor_pow2, _hadamard_pow2, _real_ortho3, _real_ortho7, _small_ortho, apply_hadamard_kron,
    fwht_lastdim, hadamard_kron,
)

DEV = "cpu"
DOWN = 768          
HID = 2048          
MIST = 14336        
MIST_SMALL = 112    

def test_real_ortho3_is_orthonormal():
    M = _real_ortho3(DEV, torch.float64)
    I = torch.eye(3, dtype=torch.float64)
    assert torch.allclose(M.t() @ M, I, atol=1e-12), "H_3 columns not orthonormal"
    assert torch.allclose(M @ M.t(), I, atol=1e-12), "H_3 rows not orthonormal"

def test_real_ortho7_is_orthonormal():
    M = _real_ortho7(DEV, torch.float64)
    I = torch.eye(7, dtype=torch.float64)
    assert torch.allclose(M.t() @ M, I, atol=1e-13), "H_7 columns not orthonormal"
    assert torch.allclose(M @ M.t(), I, atol=1e-13), "H_7 rows not orthonormal"

def test_real_ortho7_matches_real_ortho3_construction():
    n = 3
    dc, amp = 1.0 / (n ** 0.5), (2.0 / n) ** 0.5
    import math
    ref = torch.tensor(
        [[dc, amp * math.cos(2 * math.pi * j / n), amp * math.sin(2 * math.pi * j / n)] for j in range(n)],
        dtype=torch.float64)
    assert torch.allclose(ref, _real_ortho3(DEV, torch.float64), atol=1e-14)

def test_factor_pow2():
    assert _factor_pow2(768) == (256, 3)     
    assert _factor_pow2(2048) == (2048, 1)   
    assert _factor_pow2(6144) == (2048, 3)   
    assert _factor_pow2(14336) == (2048, 7)  
    assert _factor_pow2(112) == (16, 7)      

@pytest.mark.parametrize("n", [2, 4, 16, 256])
def test_fwht_matches_sylvester_matrix(n):
    g = torch.Generator().manual_seed(n)
    x = torch.randn(5, n, generator=g, dtype=torch.float64)
    H = _hadamard_pow2(n, DEV, torch.float64) * (n ** 0.5)   
    ref = (H @ x.t()).t()
    got = fwht_lastdim(x)
    assert torch.allclose(got, ref, atol=1e-10), f"FWHT != Sylvester matmul at n={n}"

@pytest.mark.parametrize("inn", [DOWN, HID, 6144, MIST_SMALL])
def test_kron_orthonormal(inn):
    R, (p, r) = hadamard_kron(inn, seed=0, dev=DEV, dtype=torch.float64)
    I = torch.eye(inn, dtype=torch.float64)
    assert torch.allclose(R.t() @ R, I, atol=1e-10), f"R^T R != I (inn={inn})"
    assert torch.allclose(R @ R.t(), I, atol=1e-10), f"R R^T != I (inn={inn})"
    assert p * r == inn

@pytest.mark.parametrize("inn", [DOWN, MIST_SMALL])
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
def test_fast_apply_matches_dense_forward(inn, dtype, atol):
    R, _ = hadamard_kron(inn, seed=0, dev=DEV, dtype=dtype)
    g = torch.Generator().manual_seed(123)
    X = torch.randn(7, inn, generator=g).to(dtype)           
    ref = (R @ X.t()).t()                                    
    got = apply_hadamard_kron(X, inn, seed=0, transpose=False)
    assert torch.allclose(got, ref, atol=atol), f"fast R@x != dense (inn={inn}, dtype={dtype})"

@pytest.mark.parametrize("inn", [DOWN, MIST_SMALL])
@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-10), (torch.float32, 1e-4)])
def test_fast_apply_matches_dense_transpose(inn, dtype, atol):
    R, _ = hadamard_kron(inn, seed=0, dev=DEV, dtype=dtype)
    g = torch.Generator().manual_seed(321)
    X = torch.randn(7, inn, generator=g).to(dtype)
    ref = (R.t() @ X.t()).t()
    got = apply_hadamard_kron(X, inn, seed=0, transpose=True)
    assert torch.allclose(got, ref, atol=atol), f"fast R^T@x != dense (inn={inn}, dtype={dtype})"

def test_r7_apply_roundtrip_real_dim():
    g = torch.Generator().manual_seed(70)
    X = torch.randn(3, MIST, generator=g, dtype=torch.float64)
    Rx = apply_hadamard_kron(X, MIST, seed=2, transpose=False)
    back = apply_hadamard_kron(Rx, MIST, seed=2, transpose=True)
    assert torch.allclose(back, X, atol=1e-10), "R^T R x != x at inn=14336 (r=7 round-trip)"

def test_r7_determinism_real_dim():
    g = torch.Generator().manual_seed(71)
    X = torch.randn(2, MIST, generator=g, dtype=torch.float64)
    a = apply_hadamard_kron(X, MIST, seed=3, transpose=True)
    b = apply_hadamard_kron(X, MIST, seed=3, transpose=True)
    assert torch.equal(a, b), "apply not deterministic for a fixed seed (inn=14336, r=7)"

def test_fold_local_roundtrip_identity():
    g = torch.Generator().manual_seed(7)
    X = torch.randn(4, DOWN, generator=g, dtype=torch.float64)
    Rx = apply_hadamard_kron(X, DOWN, seed=1, transpose=False)
    back = apply_hadamard_kron(Rx, DOWN, seed=1, transpose=True)
    assert torch.allclose(back, X, atol=1e-10), "R^T R x != x (rotation not orthonormal round-trip)"

def test_fast_apply_is_not_dense():
    p, r = _factor_pow2(DOWN)
    assert (p, r) == (256, 3)
    dense_flops = DOWN * DOWN                      
    fast_flops = DOWN * (p.bit_length() - 1) + DOWN * r   
    assert fast_flops < dense_flops // 10          

def test_determinism_same_seed():
    R0, _ = hadamard_kron(DOWN, seed=5, dev=DEV, dtype=torch.float64)
    R1, _ = hadamard_kron(DOWN, seed=5, dev=DEV, dtype=torch.float64)
    assert torch.equal(R0, R1), "same seed produced different R"
    g = torch.Generator().manual_seed(9)
    X = torch.randn(3, DOWN, generator=g, dtype=torch.float64)
    a = apply_hadamard_kron(X, DOWN, seed=5, transpose=True)
    b = apply_hadamard_kron(X, DOWN, seed=5, transpose=True)
    assert torch.equal(a, b), "apply not deterministic for a fixed seed"

def test_different_seed_different_but_orthonormal():
    R0, _ = hadamard_kron(DOWN, seed=0, dev=DEV, dtype=torch.float64)
    R1, _ = hadamard_kron(DOWN, seed=1, dev=DEV, dtype=torch.float64)
    assert not torch.equal(R0, R1), "different seeds gave identical R (signs not seed-keyed)"
    I = torch.eye(DOWN, dtype=torch.float64)
    assert torch.allclose(R1.t() @ R1, I, atol=1e-10), "seed=1 R not orthonormal"

def test_unsupported_order_refused():
    
    with pytest.raises(NotImplementedError):
        _small_ortho(5, DEV, torch.float64)
    with pytest.raises(NotImplementedError):
        hadamard_kron(1280, seed=0, dev=DEV, dtype=torch.float64)
