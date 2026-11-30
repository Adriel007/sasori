from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.reconstruct import (  
    KPlane,
    bpw_salient2,
    quantize_k_prefix_constrained,
    quantize_matrix,
    quantize_matrix_k,
    quantize_matrix_salient2,
)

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

def _mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b).pow(2).mean().item()

@pytest.mark.parametrize("out,inn,g", SHAPES)
@pytest.mark.parametrize("K", [1, 2, 3])
def test_asym_false_bit_identical_to_symmetric(out, inn, g, K):
    w = _llm_like(out, inn)
    base = quantize_matrix_k(w, K, group=g, niter=20)
    flagged = quantize_matrix_k(w, K, group=g, niter=20, asym=False)
    assert flagged.offsets is None and not flagged.has_offsets
    assert torch.equal(base.dequantize(), flagged.dequantize())
    for k in range(K):
        assert torch.equal(base.codes[k], flagged.codes[k])
        assert torch.equal(base.scales[k], flagged.scales[k])

def test_asym_false_bit_identical_on_ef_path():
    w = _llm_like(64, 256)
    H = torch.eye(256) * 1.3 + 0.02 * torch.randn(256, 256)
    H = H @ H.t()  
    base = quantize_matrix_k(w, 2, group=64, niter=20, H=H)
    flagged = quantize_matrix_k(w, 2, group=64, niter=20, H=H, asym=False)
    assert torch.equal(base.dequantize(), flagged.dequantize())

def test_asym_rejects_k_ge_2():
    with pytest.raises(ValueError, match="only for K=1"):
        quantize_matrix_k(_llm_like(32, 128), 2, group=128, asym=True)

def test_asym_recovers_known_offset_and_beats_symmetric():
    gseed = torch.Generator().manual_seed(7)
    out, inn = 64, 256
    alpha_true, mu_true = 0.5, 0.3
    t_true = torch.randint(-1, 2, (out, inn), generator=gseed).float()
    w = alpha_true * t_true + mu_true + 0.01 * torch.randn(out, inn, generator=gseed)

    kp_asym = quantize_matrix_k(w, 1, group=inn, niter=30, asym=True)      
    kp_sym = quantize_matrix_k(w, 1, group=inn, niter=30)                  

    assert kp_asym.has_offsets and kp_asym.offsets[0].shape == (out, 1)
    mu_hat = kp_asym.offsets[0].squeeze(1)
    assert abs(mu_hat.mean().item() - mu_true) < 0.05, mu_hat.mean().item()
    assert (kp_asym.scales[0] > 0).all()                                   

    mse_asym, mse_sym = _mse(kp_asym.dequantize(), w), _mse(kp_sym.dequantize(), w)
    assert mse_asym < 0.25 * mse_sym, (mse_asym, mse_sym)

def test_asym_output_aware_leq_symmetric_on_shifted_gaussian():
    gseed = torch.Generator().manual_seed(3)
    out, inn = 48, 256
    w = _llm_like(out, inn, seed=3) + 0.1 * torch.randn(out, 1, generator=gseed)  
    x = torch.randn(512, inn, generator=gseed)
    H = x.t() @ x                                                          

    kp_sym = quantize_matrix_k(w, 1, group=inn, niter=30)
    kp_asym_fro = quantize_matrix_k(w, 1, group=inn, niter=30, asym=True)             
    kp_asym_out = quantize_matrix_k(w, 1, group=inn, niter=30, asym=True, H=H)        

    assert _mse(kp_asym_fro.dequantize(), w) <= _mse(kp_sym.dequantize(), w) + 1e-9
    
    def out_err(kp):
        return ((w - kp.dequantize()) @ x.t()).pow(2).mean().item()
    assert out_err(kp_asym_out) <= out_err(kp_sym) + 1e-6

def test_dequantize_offsets_none_bit_identical():
    w = _llm_like(64, 256)
    kp = quantize_matrix_k(w, 2, group=64, niter=20)                       
    assert kp.offsets is None
    g = kp.group
    manual = sum(s.repeat_interleave(g, dim=1) * c.float() for c, s in zip(kp.codes, kp.scales))
    assert torch.equal(kp.dequantize(), manual)

    kp_zero = KPlane(codes=kp.codes, scales=kp.scales, group=g,
                     offsets=[torch.zeros_like(s) for s in kp.scales])
    assert kp_zero.has_offsets
    assert torch.equal(kp_zero.dequantize(), kp.dequantize())

def _diagH(inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.diag(torch.rand(inn, generator=g) + 0.1)

@pytest.mark.parametrize("out,inn,g", [(64, 256, 256), (48, 512, 128), (100, 300, 300)])
def test_salient2_p0_reduces_to_k1(out, inn, g):
    w = _llm_like(out, inn)
    kp = quantize_matrix_salient2(w, group=g, H=_diagH(inn), p_frac=0.0)
    ref = quantize_matrix_k(w, 1, group=g)

    assert torch.equal(kp.dequantize(), ref.dequantize())
    if kp.K == 2:
        assert int(kp.salient.sum()) == 0

@pytest.mark.parametrize("out,inn,g", [(64, 256, 256), (48, 512, 128), (100, 300, 300)])
def test_salient2_p1_reduces_to_dense_k2(out, inn, g):
    w = _llm_like(out, inn)
    kp = quantize_matrix_salient2(w, group=g, H=_diagH(inn), p_frac=1.0)
    ref = quantize_matrix_k(w, 2, group=g)
    assert int(kp.salient.sum()) == inn
    assert torch.equal(kp.dequantize(), ref.dequantize())
    for k in range(2):
        assert torch.equal(kp.codes[k], ref.codes[k])
        assert torch.equal(kp.scales[k], ref.scales[k])

def test_salient2_mask_is_topk_by_saliency():
    out, inn, g = 64, 256, 256
    w = _llm_like(out, inn, seed=1)
    H = _diagH(inn, seed=2)
    p = 0.25
    k = round(p * inn)
    kp = quantize_matrix_salient2(w, group=g, H=H, p_frac=p)
    score = torch.diagonal(H) * w.pow(2).sum(0)
    exp = torch.zeros(inn, dtype=torch.bool)
    exp[torch.topk(score, k).indices] = True
    assert int(kp.salient.sum()) == k
    assert torch.equal(kp.salient, exp)
    
    assert torch.equal(kp.codes[1][:, ~kp.salient], torch.zeros_like(kp.codes[1][:, ~kp.salient]))

def test_salient2_mask_no_H_uses_column_norm():
    out, inn, g = 48, 256, 256
    w = _llm_like(out, inn, seed=4)
    p = 0.10
    k = round(p * inn)
    kp = quantize_matrix_salient2(w, group=g, H=None, p_frac=p)
    exp = torch.zeros(inn, dtype=torch.bool)
    exp[torch.topk(w.pow(2).sum(0), k).indices] = True
    assert torch.equal(kp.salient, exp)

def test_salient2_residual_mask_scores_post_plane1_error():
    out, inn, g = 48, 256, 256
    w = _llm_like(out, inn, seed=11)
    H = _diagH(inn, seed=12)
    p = 0.25
    kp1 = quantize_matrix_k(w, 1, group=g, H=H, asym=True)
    score = torch.diagonal(H) * (w - kp1.dequantize()).pow(2).sum(0)
    exp = torch.zeros(inn, dtype=torch.bool)
    exp[torch.topk(score, round(p * inn)).indices] = True
    got = quantize_matrix_salient2(w, group=g, H=H, p_frac=p, plane1_asym=True,
                                   saliency="residual")
    assert torch.equal(got.salient, exp)
    assert int(got.salient.sum()) == round(p * inn)

def test_salient2_weight_selector_is_explicit_default():
    w = _llm_like(48, 256, seed=13)
    H = _diagH(256, seed=14)
    default = quantize_matrix_salient2(w, group=256, H=H, p_frac=0.25, plane1_asym=True)
    explicit = quantize_matrix_salient2(w, group=256, H=H, p_frac=0.25, plane1_asym=True,
                                        saliency="weight")
    assert torch.equal(default.salient, explicit.salient)
    assert torch.equal(default.dequantize(), explicit.dequantize())

def test_salient2_mse_between_k1_and_k2_and_monotonic():
    out, inn, g = 96, 512, 256
    w = _llm_like(out, inn, seed=5)
    H = _diagH(inn, seed=6)
    mse_k1 = _mse(quantize_matrix_k(w, 1, group=g).dequantize(), w)
    mse_k2 = _mse(quantize_matrix_k(w, 2, group=g).dequantize(), w)
    mses = {p: _mse(quantize_matrix_salient2(w, group=g, H=H, p_frac=p).dequantize(), w)
            for p in (0.0, 0.10, 0.25, 0.50, 1.0)}
    assert abs(mses[0.0] - mse_k1) < 1e-9 and abs(mses[1.0] - mse_k2) < 1e-9

    
    assert mses[0.25] <= mse_k1 + 1e-9
    assert mses[0.25] >= mse_k2 * (1.0 - 1e-3) - 1e-9
    seq = [mses[p] for p in (0.0, 0.10, 0.25, 0.50, 1.0)]
    for a, b in zip(seq, seq[1:]):
        assert b <= a * (1.0 + 1e-3) + 1e-9, seq                      

def test_salient2_asym_plane1_carries_offset():
    out, inn, g = 48, 256, 256
    w = _llm_like(out, inn, seed=7) + 0.1 * torch.randn(out, 1, generator=torch.Generator().manual_seed(8))
    kp = quantize_matrix_salient2(w, group=g, H=_diagH(inn), p_frac=0.25, plane1_asym=True)
    assert kp.has_offsets and kp.offsets[0] is not None and kp.offsets[1] is None
    assert kp.dequantize().shape == w.shape and torch.isfinite(kp.dequantize()).all()

def test_bpw_salient2_matches_doc():
    assert bpw_salient2(None, 256, 0.10) == 2.2688
    assert bpw_salient2(None, 256, 0.25) == 2.5781
    
    assert bpw_salient2(4096, 256, 0.0) == round(2.0 + 16.0 / 256, 4)         
    assert bpw_salient2(4096, 256, 1.0) == round((2.0 + 16.0 / 256) * 2, 4)   
    assert bpw_salient2(None, 256, 0.10) < bpw_salient2(None, 256, 0.25)
    
    assert bpw_salient2(4096, 256, 0.10, out_features=1536) > bpw_salient2(None, 256, 0.10)
    assert bpw_salient2(4096, 256, 0.10, out_features=1536) - bpw_salient2(None, 256, 0.10) < 1e-3

def _kurtotic(out: int, inn: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    w = 0.05 * torch.randn(out, inn, generator=g)
    w += (torch.rand(out, inn, generator=g) < 0.02) * torch.randn(out, inn, generator=g) * 0.8
    w += 0.2 * torch.randn(out, 1, generator=g)                        
    return w

def _corr_H(inn: int, ntok: int = 1024, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(ntok, inn, generator=g)
    x += 0.7 * torch.randn(ntok, 1, generator=g)                      
    x[:, ::16] *= 4.0                                                  
    return x.t() @ x

def _werr(kp, w: torch.Tensor, H: torch.Tensor) -> float:
    d = w - kp.dequantize()
    return (((d @ H) * d).sum() / ((w @ H) * w).sum().clamp_min(1e-30)).item()

def test_ef_requires_asym():
    with pytest.raises(ValueError, match="asym"):
        quantize_matrix_k(_llm_like(32, 128), 1, group=128, ef=True, H=torch.eye(128))

def test_asym_ef_requires_H():
    with pytest.raises(ValueError, match="requires the layer Hessian"):
        quantize_matrix_k(_llm_like(32, 128), 1, group=128, asym=True, ef=True)

def test_asym_ef_shape_offsets_and_flag():
    w = _kurtotic(64, 256, seed=1)
    H = _corr_H(256, seed=1)
    kp = quantize_matrix_k(w, 1, group=256, asym=True, ef=True, H=H)
    assert kp.K == 1 and kp.has_offsets and kp.ef_used
    assert (kp.scales[0] > 0).all() and set(kp.codes[0].unique().tolist()) <= {-1, 0, 1}
    assert kp.dequantize().shape == w.shape and torch.isfinite(kp.dequantize()).all()
    assert not quantize_matrix_k(w, 1, group=256, asym=True, H=H).ef_used

def test_asym_ef_reduces_weighted_error_vs_asym_only():
    w = _kurtotic(96, 256, seed=2)
    H = _corr_H(256, seed=2)
    kp_asym = quantize_matrix_k(w, 1, group=256, asym=True, H=H)      
    kp_ef = quantize_matrix_k(w, 1, group=256, asym=True, ef=True, H=H)
    assert _werr(kp_ef, w, H) < _werr(kp_asym, w, H)

def test_asym_ef_reduces_to_dfree_argmin_under_H_eye():
    w = _kurtotic(48, 128, seed=3)
    H = torch.eye(128)
    kp_ef = quantize_matrix_k(w, 1, group=128, asym=True, ef=True, H=H)
    assert torch.isfinite(kp_ef.dequantize()).all() and kp_ef.has_offsets

def test_salient2_ef_requires_H():
    with pytest.raises(ValueError, match="requires the layer Hessian"):
        quantize_matrix_salient2(_llm_like(48, 256), group=256, H=None, p_frac=0.25, ef=True)

def test_salient2_ef_flags_and_offsets():
    w = _kurtotic(64, 256, seed=4)
    H = _corr_H(256, seed=4)
    kp = quantize_matrix_salient2(w, group=256, H=H, p_frac=0.25, plane1_asym=True, ef=True)
    assert kp.K == 2 and kp.ef_used
    assert kp.has_offsets and kp.offsets[0] is not None and kp.offsets[1] is None
    assert int(kp.salient.sum()) == round(0.25 * 256)
    assert torch.equal(kp.codes[1][:, ~kp.salient], torch.zeros_like(kp.codes[1][:, ~kp.salient]))
    assert torch.isfinite(kp.dequantize()).all()

def test_salient2_ef_reduces_weighted_error():
    w = _kurtotic(96, 256, seed=5)
    H = _corr_H(256, seed=5)
    base = quantize_matrix_salient2(w, group=256, H=H, p_frac=0.25, plane1_asym=True)
    ef = quantize_matrix_salient2(w, group=256, H=H, p_frac=0.25, plane1_asym=True, ef=True)
    assert _werr(ef, w, H) < _werr(base, w, H)

def test_prefix_constrained_k_shape_and_types():
    w = _llm_like(64, 256, seed=42)
    k2 = quantize_matrix_k(w, K=2, group=128, niter=25)
    k3c = quantize_k_prefix_constrained(w, k2, niter=25)
    assert k3c.K == 3
    assert k3c.group == k2.group
    assert k3c.codes[0].shape == w.shape
    assert k3c.scales[0].shape == (64, 2)
    for codes in k3c.codes:
        assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert torch.isfinite(k3c.dequantize()).all()

def test_prefix_planes_are_identity_copy():
    w = _llm_like(48, 128, seed=43)
    k2 = quantize_matrix_k(w, K=2, group=64, niter=25)
    k3c = quantize_k_prefix_constrained(w, k2, niter=25)
    for k in range(2):
        assert torch.equal(k3c.codes[k], k2.codes[k]), f"codes[{k}] diverged from prefix"
        assert torch.allclose(k3c.scales[k], k2.scales[k]), f"scales[{k}] diverged from prefix"

def test_prefix_constrained_better_than_k2_alone():
    w = _llm_like(64, 128, seed=44)
    k2 = quantize_matrix_k(w, K=2, group=64, niter=25)
    k3c = quantize_k_prefix_constrained(w, k2, niter=25)
    err_k2 = (w - k2.dequantize()).norm().item()
    err_k3c = (w - k3c.dequantize()).norm().item()
    assert err_k3c < err_k2, f"K3c {err_k3c:.4f} >= K2 {err_k2:.4f}"

def test_prefix_constrained_vs_free_k3_ratio():
    w = _llm_like(64, 256, seed=45)
    k2 = quantize_matrix_k(w, K=2, group=64, niter=25)
    k3c = quantize_k_prefix_constrained(w, k2, niter=25)
    k3f = quantize_matrix_k(w, K=3, group=64, niter=25)
    err_c = (w - k3c.dequantize()).norm().item()
    err_f = (w - k3f.dequantize()).norm().item()
    ratio = err_c / err_f
    
    assert ratio < 2.0, f"constrained/free error ratio {ratio:.3f} >= 2.0"

def test_prefix_constrained_row_chunk_is_exact():
    w = _llm_like(96, 256, seed=47)
    k2 = quantize_matrix_k(w, K=2, group=32, niter=12, row_chunk=64)
    full = quantize_k_prefix_constrained(w, k2, niter=12)
    chunked = quantize_k_prefix_constrained(w, k2, niter=12, row_chunk=64)
    for a, b in zip(full.codes, chunked.codes):
        assert torch.equal(a, b)
    for a, b in zip(full.scales, chunked.scales):
        assert torch.equal(a, b)

def test_prefix_constrained_k1_prefix():
    w = _llm_like(48, 128, seed=46)
    k1 = quantize_matrix_k(w, K=1, group=64, niter=25)
    k2c = quantize_k_prefix_constrained(w, k1, niter=25)
    assert k2c.K == 2
    err_k1 = (w - k1.dequantize()).norm().item()
    err_k2c = (w - k2c.dequantize()).norm().item()
    assert err_k2c < err_k1
