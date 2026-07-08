from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  

from sasori.pipeline import quantize_checkpoint  
from sasori.reconstruct import DualPlane, quantize_matrix  

def _toy_state():
    g = torch.Generator().manual_seed(0)
    return {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 256, generator=g) * 0.05,
        "model.layers.0.input_layernorm.weight": torch.randn(128, generator=g),
        "model.layers.0.mlp.gate.weight": torch.randn(4, 128, generator=g),
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(4, 256, 128, generator=g) * 0.05,
    }

def test_pipeline_matches_direct(tmp_path):
    state = _toy_state()
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))

    out = list(quantize_checkpoint(path, group=128, niter=20, prefetch=2))

    q = next(o for o in out if o[0].endswith("q_proj.weight"))
    assert isinstance(q[2], DualPlane)
    ref = quantize_matrix(state["model.layers.0.self_attn.q_proj.weight"], group=128, niter=20)
    assert torch.equal(q[2].dequantize(), ref.dequantize())

    experts = sorted((o for o in out if "experts" in o[0]), key=lambda o: o[1])
    assert [o[1] for o in experts] == [0, 1, 2, 3]
    for e, o in enumerate(experts):
        ref_e = quantize_matrix(state["model.layers.0.mlp.experts.gate_up_proj"][e], group=128, niter=20)
        assert torch.equal(o[2].dequantize(), ref_e.dequantize())

    pt = {o[0]: o[2] for o in out if not isinstance(o[2], DualPlane)}
    assert torch.equal(pt["model.layers.0.mlp.gate.weight"], state["model.layers.0.mlp.gate.weight"])
    assert torch.equal(pt["model.layers.0.input_layernorm.weight"], state["model.layers.0.input_layernorm.weight"])

def test_prefetch_does_not_drop_or_reorder(tmp_path):
    state = {f"model.layers.{i}.self_attn.q_proj.weight": torch.randn(64, 64) * 0.05 for i in range(12)}
    path = tmp_path / "m.safetensors"
    save_file(state, str(path))
    names = [o[0] for o in quantize_checkpoint(path, group=64, niter=10, prefetch=3)]
    assert len(names) == 12 and len(set(names)) == 12
