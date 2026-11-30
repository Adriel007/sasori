from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from sasori.reconstruct import quantize_matrix_k  

def _driver_module():
    path = ROOT / "scripts" / "convert_direct.py"
    spec = importlib.util.spec_from_file_location("_convert_direct_regroup_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

def _mlp(x, gate, up, down):
    return torch.nn.functional.silu(x @ gate.t()) * (x @ up.t()) @ down.t()

def test_mlp_permutation_symmetry_is_exact():
    torch.manual_seed(7)
    hidden, inter = 32, 96
    gate = torch.randn(inter, hidden, dtype=torch.float64)
    up = torch.randn(inter, hidden, dtype=torch.float64)
    down = torch.randn(hidden, inter, dtype=torch.float64)
    x = torch.randn(5, hidden, dtype=torch.float64)

    perm = torch.randperm(inter)
    ref = _mlp(x, gate, up, down)
    got = _mlp(x, gate[perm, :], up[perm, :], down[:, perm])

    
    assert torch.allclose(ref, got, rtol=0, atol=1e-12)

def test_row_permutation_commutes_with_the_quantizer():
    torch.manual_seed(11)
    out, inn, g = 24, 64, 32
    w = torch.randn(out, inn)
    x = torch.randn(256, inn)
    H = x.t() @ x
    perm = torch.randperm(out)

    ref = quantize_matrix_k(w, 2, group=g, niter=8, H=H)
    permuted = quantize_matrix_k(w[perm, :].contiguous(), 2, group=g, niter=8, H=H)
    for a, b in zip(permuted.codes, ref.codes):
        assert torch.equal(a, b[perm, :])
    for a, b in zip(permuted.scales, ref.scales):
        assert torch.equal(a, b[perm, :])

def test_diag_h_sort_homogenizes_the_shared_scale_groups():
    torch.manual_seed(13)
    inn, g = 512, 128
    
    d = torch.rand(inn).pow(4) * 1000 + 1e-3
    H = torch.diag(d)

    driver = _driver_module()
    perms = driver._mlp_regroup_perms({"blk.0.ffn_down.weight": H}, "cpu")
    assert set(perms) == {0}
    perm = perms[0]

    def mean_within_group_spread(v):
        gr = v.reshape(-1, g)
        return float((gr.max(dim=1).values / gr.min(dim=1).values).mean())

    assert mean_within_group_spread(d[perm]) < mean_within_group_spread(d) / 10
    
    assert torch.equal(torch.sort(perm).values, torch.arange(inn))

def test_regroup_perms_only_key_on_dense_ffn_down():
    driver = _driver_module()
    H = torch.eye(8)
    perms = driver._mlp_regroup_perms(
        {"blk.3.ffn_down.weight": H, "blk.3.ffn_down_exps.weight": H,
         "blk.3.attn_output.weight": H, "blk.3.ffn_gate.weight": H}, "cpu")
    assert set(perms) == {3}

def test_writer_refuses_an_unpaired_regroup():
    text = (ROOT / "scripts" / "convert_direct.py").read_text()
    assert "this GGUF would be numerically WRONG" in text
    assert "--regroup-mlp requires --ef" in text

def test_a_cross_layer_permutation_mixup_is_detectable():
    torch.manual_seed(3)
    driver = _driver_module()
    hidden, inter = 16, 48
    Hs = {f"blk.{i}.ffn_down.weight": torch.diag(torch.rand(inter) * 100 + 1) for i in (0, 1)}
    perms = driver._mlp_regroup_perms(Hs, "cpu")
    p0, p1 = perms[0], perms[1]
    assert not torch.equal(p0, p1), "distinct diag(H) must give distinct permutations"

    gate = torch.randn(inter, hidden, dtype=torch.float64)
    up = torch.randn(inter, hidden, dtype=torch.float64)
    down = torch.randn(hidden, inter, dtype=torch.float64)
    x = torch.randn(4, hidden, dtype=torch.float64)
    ref = _mlp(x, gate, up, down)

    assert (_mlp(x, gate[p0, :], up[p0, :], down[:, p0]) - ref).abs().max() < 1e-10

    for label, wrong in (
        ("gate from another layer", _mlp(x, gate[p1, :], up[p0, :], down[:, p0])),
        ("down from another layer", _mlp(x, gate[p0, :], up[p0, :], down[:, p1])),
        ("down not permuted at all", _mlp(x, gate[p0, :], up[p0, :], down)),
    ):
        assert (wrong - ref).abs().max() > 1.0, f"the gate is blind to: {label}"
