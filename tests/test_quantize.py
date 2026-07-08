from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.linear import DualTernaryLinear  
from sasori.quantize import quantize_model_  

_REF = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "ternary-boost", "scripts",
)
sys.path.insert(0, _REF)
try:
    import ptqtp  
    HAVE_REF = True
except Exception:  
    HAVE_REF = False

class FusedExperts(nn.Module):
    def __init__(self, E, out, inn):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(E, out, inn) * 0.05)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(128, 128)
        self.gate = nn.Linear(128, 8)              
        self.experts = FusedExperts(8, 256, 128)   

class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([Block()])
        self.small = nn.Linear(32, 32)             
        self.lm_head = nn.Linear(128, 100)         

    def forward(self, x):
        return self.layers[0].q_proj(x)

def test_targeting_and_counts():
    m = ToyModel()
    st = quantize_model_(m, group=64, niter=20)
    assert isinstance(m.layers[0].q_proj, DualTernaryLinear)   
    assert isinstance(m.layers[0].gate, nn.Linear)             
    assert isinstance(m.lm_head, nn.Linear) and isinstance(m.small, nn.Linear)  
    assert st.n_linear == 1                                    
    assert st.n_expert_mats == 8                               
    assert 0.0 < st.mean_nrmse < 0.5

def test_forward_runs_and_changes_output():
    torch.manual_seed(0)
    m = ToyModel()
    x = torch.randn(4, 128)
    y_fp = m(x).clone()
    quantize_model_(m, group=64, niter=20)
    y_q = m(x)
    assert y_q.shape == y_fp.shape and torch.isfinite(y_q).all()
    assert not torch.allclose(y_q, y_fp)                       

@pytest.mark.skipif(not HAVE_REF, reason="reference ptqtp not importable")
def test_linear_weight_matches_reference_within_f16():
    torch.manual_seed(1)
    lin = nn.Linear(256, 512)
    lin.weight.data *= 0.05
    ql = DualTernaryLinear.from_linear(lin, group=128, niter=30)
    wh_ref = ptqtp.reconstruct(lin.weight.data, "joint2", group=128, niter=30)
    
    err = (ql.dequantized_weight() - wh_ref).abs().max().item()
    assert err < 1e-3 * wh_ref.abs().max().item()

def test_materialize_cache_same_result():
    from sasori.quantize import materialize_model_
    torch.manual_seed(2)
    m = ToyModel()
    quantize_model_(m, group=64, niter=20)
    x = torch.randn(4, 128)
    y_lazy = m(x).clone()                                       
    assert materialize_model_(m, True) == 1                     
    ql = m.layers[0].q_proj
    y_cached = m(x)
    assert ql._weight_cache is not None                        
    assert torch.equal(y_lazy, y_cached)                       
    materialize_model_(m, False)
    assert ql._weight_cache is None

def test_state_dict_roundtrip():
    lin = nn.Linear(128, 256)
    ql = DualTernaryLinear.from_linear(lin, group=64, niter=20)
    sd = ql.state_dict()
    ql2 = DualTernaryLinear(
        torch.zeros(256, 128, dtype=torch.int8), torch.zeros(256, 128, dtype=torch.int8),
        torch.zeros(256, 2, dtype=torch.float16), torch.zeros(256, 2, dtype=torch.float16),
        group=64, in_features=128, out_features=256,
        bias=torch.zeros(256), compute_dtype=torch.float32,
    )
    ql2.load_state_dict(sd)
    assert torch.equal(ql.dequantized_weight(), ql2.dequantized_weight())
