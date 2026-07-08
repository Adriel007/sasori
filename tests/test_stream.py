from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  

from sasori.stream import PassThrough, QuantTask, iter_tasks  

def _toy_state():
    return {
        "model.layers.0.self_attn.q_proj.weight": torch.randn(128, 128),     
        "model.layers.0.input_layernorm.weight": torch.randn(128),           
        "model.layers.0.mlp.gate.weight": torch.randn(8, 128),               
        "model.layers.0.mlp.experts.gate_up_proj": torch.randn(8, 256, 128),  
        "model.embed_tokens.weight": torch.randn(1000, 128),                 
        "lm_head.weight": torch.randn(1000, 128),                            
        "model.layers.0.self_attn.tiny": torch.randn(32, 32),                
    }

def test_task_selection(tmp_path):
    state = _toy_state()
    path = tmp_path / "model.safetensors"
    save_file(state, str(path))

    tasks = list(iter_tasks(path))
    quant = [t for t in tasks if isinstance(t, QuantTask)]
    passt = [t for t in tasks if isinstance(t, PassThrough)]

    qnames = sorted({t.name for t in quant})
    assert qnames == ["model.layers.0.mlp.experts.gate_up_proj", "model.layers.0.self_attn.q_proj.weight"]
    assert sum(1 for t in quant if t.name.endswith("q_proj.weight")) == 1
    expert_tasks = [t for t in quant if "experts" in t.name]
    assert len(expert_tasks) == 8 and sorted(t.expert for t in expert_tasks) == list(range(8))

    pnames = {t.name for t in passt}
    assert "model.layers.0.mlp.gate.weight" in pnames          
    assert "model.embed_tokens.weight" in pnames and "lm_head.weight" in pnames
    assert "model.layers.0.input_layernorm.weight" in pnames
    assert "model.layers.0.self_attn.tiny" in pnames           

    assert len(quant) + len(passt) == len(state) + 8 - 1       

def test_shapes_and_dtype(tmp_path):
    path = tmp_path / "m.safetensors"
    save_file(_toy_state(), str(path))
    for t in iter_tasks(path):
        if isinstance(t, QuantTask):
            assert t.weight.dim() == 2 and min(t.weight.shape) >= 64
