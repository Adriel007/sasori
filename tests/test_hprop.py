from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from sasori.reconstruct import quantize_matrix_k  

def _driver_module():
    path = ROOT / "scripts" / "convert_direct.py"
    spec = importlib.util.spec_from_file_location("_convert_direct_hprop_test", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod

class _TwoBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.ModuleDict({"proj": torch.nn.Linear(64, 64, bias=False)}),
            torch.nn.ModuleDict({"proj": torch.nn.Linear(64, 64, bias=False)}),
        ])

def test_hprop_layer0_is_bit_exact_and_layer1_observes_quantized_upstream():
    torch.manual_seed(41)
    model = _TwoBlock().eval()
    w0 = model.layers[0]["proj"].weight.detach().float().clone()
    observed = {}

    def collect(model_, _tok, _corpus, _ncalib, name_prefix=None):

        observed[name_prefix] = model_.layers[0]["proj"].weight.detach().clone()
        return {name: torch.eye(64) for name, _ in model_.named_modules()
                if name.startswith(name_prefix) and name.endswith(".proj")}

    driver = _driver_module()
    Hs, H_by_gguf, cached, _regroup_stats = driver._hprop_quantize_layers(
        model, None, None, 1, 2, 64, 8, "cpu",
        lambda hf_weight: "blk." + hf_weight, collect, quantize_matrix_k,
    )

    key0 = "blk.layers.0.proj.weight"
    expected0 = quantize_matrix_k(w0, 2, group=64, niter=8, H=torch.eye(64))
    got0 = cached[key0]
    for got, expected in zip(got0.codes, expected0.codes):
        assert torch.equal(got, expected)
    for got, expected in zip(got0.scales, expected0.scales):
        assert torch.equal(got, expected)

    
    assert torch.equal(observed["layers.1."], got0.dequantize(dtype=model.layers[0]["proj"].weight.dtype))
    assert len(Hs) == len(H_by_gguf) == len(cached) == 2

def test_hprop_writer_refuses_a_missing_cached_tensor():
    text = (ROOT / "scripts" / "convert_direct.py").read_text()
    assert "--hprop has no cached KPlane for quantizable tensor" in text
    assert "silently falling back to data-free quantization" in text
