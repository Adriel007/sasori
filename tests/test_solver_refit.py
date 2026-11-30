
from __future__ import annotations

import sys
import os

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from sasori.reconstruct import _joint_k_rows  

def _random_group(rows: int = 64, n: int = 128, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, n, generator=g) * 0.05
    w += (torch.rand(rows, n, generator=g) < 0.02) * torch.randn(rows, n, generator=g) * 0.5
    return w

def _solve_scales(w: torch.Tensor, Ts: list[torch.Tensor], lam: float) -> list[torch.Tensor]:
    K = len(Ts)
    dev = w.device
    T = torch.stack(Ts, 0)                              
    G = torch.einsum("krn,jrn->rkj", T, T)              
    G = G + lam * torch.eye(K, device=dev)               
    b = torch.einsum("krn,rn->rk", T, w)                 
    A = torch.linalg.solve(G, b.unsqueeze(-1)).squeeze(-1)  
    return [A[:, k] for k in range(K)]

def _objective(w: torch.Tensor, Ts: list[torch.Tensor],
               As: list[torch.Tensor], lam: float) -> float:
    recon = sum(A.unsqueeze(1) * T for A, T in zip(As, Ts))
    mse = (w - recon).pow(2).sum().item()
    ridge = lam * sum((A * A).sum().item() for A in As)
    return mse + ridge

@pytest.mark.parametrize("K", [2, 3])
def test_returned_scales_are_optimal_for_returned_codes(K):
    lam = 1e-2
    for seed in range(200):
        w = _random_group(rows=48, n=128, seed=seed)
        Ts, As = _joint_k_rows(w, K, niter=3, lam=lam)
        As_opt = _solve_scales(w, Ts, lam)
        for k in range(K):
            ok = torch.allclose(As[k], As_opt[k], atol=1e-6, rtol=1e-5)
            assert ok, (
                f"STALE — seed={seed} K={K} k={k}: returned scale[{k}] is NOT the "
                f"least-squares solution for the returned codes. "
                f"max|Δ|={(As[k] - As_opt[k]).abs().max().item():.4e}"
            )

@pytest.mark.parametrize("K", [2, 3])
def test_refit_preserves_or_improves_objective(K):
    lam = 1e-2
    for seed in range(200):
        w = _random_group(rows=48, n=128, seed=seed)
        Ts, As = _joint_k_rows(w, K, niter=3, lam=lam)
        As_refit = _solve_scales(w, Ts, lam)
        J_stale = _objective(w, Ts, As, lam)
        J_refit = _objective(w, Ts, As_refit, lam)
        assert J_refit <= J_stale + 1e-9, (
            f"seed={seed}: J_λ(refit)={J_refit:.6e} > J_λ(stale)={J_stale:.6e}"
        )

@pytest.mark.parametrize("K", [2, 3])
def test_loss_out_mse_matches_consistent_reconstruction(K):
    lam = 1e-2
    mismatches = 0
    for seed in range(100):
        w = _random_group(rows=48, n=128, seed=seed)
        loss_out: list[dict] = []
        Ts, As_returned = _joint_k_rows(w, K, niter=5, lam=lam, loss_out=loss_out)
        
        As_opt = _solve_scales(w, Ts, lam)
        
        recon_consistent = sum(A.unsqueeze(1) * T for A, T in zip(As_opt, Ts))
        mse_consistent = (w - recon_consistent).pow(2).mean().item()
        
        reported_mse = loss_out[-1]["mse"]
        if abs(reported_mse - mse_consistent) > 1e-6 * max(abs(mse_consistent), 1e-12):
            mismatches += 1

    assert mismatches == 0, (
        f"loss_out mse ≠ consistent mse in {mismatches}/100 groups — "
        f"the diagnostic mse is from the stale (As_old, Ts_new) pair, "
        f"not the consistent (As_opt, Ts_new) pair"
    )

@pytest.mark.parametrize("K", [2, 3])
def test_loss_out_mse_non_increasing(K):
    lam = 1e-2
    violations = 0
    total_steps = 0
    for seed in range(100):
        w = _random_group(rows=64, n=256, seed=seed)
        loss_out: list[dict] = []
        _joint_k_rows(w, K, niter=25, lam=lam, loss_out=loss_out)
        mse_seq = [d["mse"] for d in loss_out]
        for i in range(1, len(mse_seq)):
            total_steps += 1

            if mse_seq[i] > mse_seq[i - 1] * (1.0 + 1e-9) + 1e-12:
                violations += 1
    frac = violations / max(total_steps, 1)
    assert frac <= 0.05, (
        f"Unregularized mse increased in {violations}/{total_steps} steps "
        f"({frac:.1%}) — should be ≤5% (ridge trade-off at plateau). "
        f"The proof covers J_λ; this test closes the gap to the unregularized "
        f"mse that drives the early-stop criterion (tol)."
    )

@pytest.mark.parametrize("K", [2, 3])
def test_chunked_path_returns_consistent_pair(K):
    lam = 1e-2
    for seed in range(100):
        w = _random_group(rows=80, n=256, seed=seed)
        mid = 40
        Ts0, As0 = _joint_k_rows(w[:mid], K, niter=3, lam=lam)
        Ts1, As1 = _joint_k_rows(w[mid:], K, niter=3, lam=lam)
        Ts_all = [torch.cat([Ts0[k], Ts1[k]], 0) for k in range(K)]
        As_all = [torch.cat([As0[k], As1[k]], 0) for k in range(K)]
        As_opt = _solve_scales(w, Ts_all, lam)
        for k in range(K):
            ok = torch.allclose(As_all[k], As_opt[k], atol=1e-6, rtol=1e-5)
            assert ok, (
                f"STALE CHUNKED — seed={seed} K={K} k={k}: concatenated scale[{k}] "
                f"is NOT optimal for the returned codes. "
                f"max|Δ|={(As_all[k] - As_opt[k]).abs().max().item():.4e}"
            )

def test_refit_does_not_degrade_vs_old_behavior():
    lam = 1e-2
    n_worse = 0
    for seed in range(200):
        w = _random_group(rows=48, n=128, seed=seed)
        for K in (2, 3):
            
            Ts, As_stale = _joint_k_rows(w, K, niter=5, lam=lam)
            As_opt = _solve_scales(w, Ts, lam)
            J_stale = _objective(w, Ts, As_stale, lam)
            J_opt = _objective(w, Ts, As_opt, lam)
            if J_opt > J_stale + 1e-9:
                n_worse += 1
    assert n_worse == 0, (
        f"Refit increased objective in {n_worse} cases — "
        f"mathematically impossible; check _solve_scales"
    )

def test_actorder_smoke():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rd2_gptq_ef",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "rd2_gptq_ef.py"),
    )
    if spec is None or spec.loader is None:
        pytest.skip("rd2_gptq_ef.py not importable")
    rd2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd2)

    w = _random_group(rows=32, n=64, seed=99)
    
    x = torch.randn(256, 64, generator=torch.Generator().manual_seed(100))
    H = x.t() @ x

    for K in (2, 3):
        
        Wh, codes, scales = rd2.gptq_ternary_kplane(
            w, H, K, group=32, percdamp=0.01, actorder=True, diagH=False,
        )
        assert Wh.shape == w.shape
        assert torch.isfinite(Wh).all()
        assert len(codes) == K
        
        mse = (w - Wh).pow(2).mean().item()
        assert mse < 1.0, f"actorder=True K={K} MSE={mse:.4f} unreasonable"

    Wh_default, _, _ = rd2.gptq_ternary_kplane(
        w, H, 2, group=32, percdamp=0.01, actorder=False, diagH=False,
    )
    assert torch.isfinite(Wh_default).all()

def test_actorder_bit_identical_when_H_presorted():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "rd2_gptq_ef",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "scripts", "rd2_gptq_ef.py"),
    )
    if spec is None or spec.loader is None:
        pytest.skip("rd2_gptq_ef.py not importable")
    rd2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd2)

    inn = 64
    diag_vals = torch.linspace(10.0, 1.0, inn)  
    H = torch.diag(diag_vals)
    
    g = torch.Generator().manual_seed(42)
    H = H + 0.01 * torch.randn(inn, inn, generator=g)
    H = H @ H.t()  

    w = _random_group(rows=32, n=inn, seed=77)

    for K in (2, 3):
        Wh_off, codes_off, scales_off = rd2.gptq_ternary_kplane(
            w, H, K, group=32, percdamp=0.01, actorder=False, diagH=False,
        )
        Wh_on, codes_on, scales_on = rd2.gptq_ternary_kplane(
            w, H, K, group=32, percdamp=0.01, actorder=True, diagH=False,
        )
        
        assert torch.allclose(Wh_off, Wh_on, atol=0.0, rtol=0.0),            f"K={K}: actorder=True ≠ actorder=False with identity permutation"
        for k in range(K):
            assert torch.equal(codes_off[k], codes_on[k]),                f"K={K} k={k}: codes differ"
            assert torch.allclose(scales_off[k], scales_on[k], atol=0.0, rtol=0.0),                f"K={K} k={k}: scales differ"
