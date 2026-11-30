from __future__ import annotations

import copy
import math
import os
import sys

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.rotate import (  
    RECIPES, Recipe, build_head_R2, build_residual_Q, fuse_rotation_, fuse_rotation_gated_,
    get_recipe, list_recipes, quantize_model_with_recipe_,
)
from sasori.reconstruct import quantize_matrix_k  

HID, NH, NKV, HDIM, FFN, VOCAB, NL = 64, 4, 2, 16, 128, 48, 2

class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = 1e-6

    def forward(self, x):
        v = x.pow(2).mean(-1, keepdim=True)
        return self.weight * (x * torch.rsqrt(v + self.eps))

class Attn(nn.Module):
    def __init__(self, qk_norm=False, v_norm=False):
        super().__init__()
        self.q_proj = nn.Linear(HID, NH * HDIM, bias=True)
        self.k_proj = nn.Linear(HID, NKV * HDIM, bias=True)
        self.v_proj = nn.Linear(HID, NKV * HDIM, bias=True)
        self.o_proj = nn.Linear(NH * HDIM, HID, bias=False)
        if qk_norm:                                  
            self.q_norm = RMSNorm(HDIM)
            self.k_norm = RMSNorm(HDIM)
        if v_norm:                                   
            self.v_norm = RMSNorm(HDIM)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, NH, HDIM).transpose(1, 2)
        k = self.k_proj(x).view(B, T, NKV, HDIM).transpose(1, 2)
        if hasattr(self, "q_norm"):                  
            q = self.q_norm(q)
            k = self.k_norm(k)
        v = self.v_proj(x).view(B, T, NKV, HDIM).transpose(1, 2)
        rep = NH // NKV
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        att = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(HDIM), dim=-1)
        o = (att @ v).transpose(1, 2).reshape(B, T, NH * HDIM)
        return self.o_proj(o)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HID, FFN, bias=False)
        self.up_proj = nn.Linear(HID, FFN, bias=False)
        self.down_proj = nn.Linear(FFN, HID, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

class Layer(nn.Module):
    def __init__(self, qk_norm=False, v_norm=False):
        super().__init__()
        self.input_layernorm = RMSNorm(HID)
        self.post_attention_layernorm = RMSNorm(HID)
        self.self_attn = Attn(qk_norm=qk_norm, v_norm=v_norm)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))

class Inner(nn.Module):
    def __init__(self, qk_norm=False, v_norm=False):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, HID)
        self.layers = nn.ModuleList([Layer(qk_norm=qk_norm, v_norm=v_norm) for _ in range(NL)])
        self.norm = RMSNorm(HID)

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for L in self.layers:
            x = L(x)
        return self.norm(x)

class Cfg:
    hidden_size = HID
    num_attention_heads = NH
    num_key_value_heads = NKV
    head_dim = HDIM
    intermediate_size = FFN
    tie_word_embeddings = True

class Toy(nn.Module):

    def __init__(self, qk_norm=False, v_norm=False):
        super().__init__()
        self.config = Cfg()
        self.model = Inner(qk_norm=qk_norm, v_norm=v_norm)
        self.lm_head = nn.Linear(HID, VOCAB, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight        

    def forward(self, ids):
        return type("O", (), {"logits": self.lm_head(self.model(ids))})()

def _toy(seed=0, qk_norm=False, v_norm=False):
    torch.manual_seed(seed)
    m = Toy(qk_norm=qk_norm, v_norm=v_norm).float()
    for mod in m.modules():                          
        if isinstance(mod, RMSNorm):
            mod.weight.data.normal_(1.0, 0.2)
    return m

@pytest.mark.parametrize("r2_on", [True, False])
def test_fuse_rotation_preserves_function(r2_on):
    m = _toy()
    ids = torch.randint(0, VOCAB, (2, 6))
    base = m(ids).logits.detach().clone()
    meta = fuse_rotation_(m, seed=0, r2_on=r2_on, dev=torch.device("cpu"))
    rot = m(ids).logits.detach()
    md = (base - rot).abs().max().item()
    assert md < 1e-4, f"r2_on={r2_on}: fusion did not preserve function (max|dlogit|={md:.3e})"
    assert meta["r2_on"] is bool(r2_on)
    assert meta["overhead"].startswith("zero")

def test_fuse_rotation_unties_lm_head():
    m = _toy()
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()  
    meta = fuse_rotation_(m, seed=1, dev=torch.device("cpu"))
    assert meta["untied_lm_head"] is True
    assert m.lm_head.weight.data_ptr() != m.model.embed_tokens.weight.data_ptr()
    assert m.config.tie_word_embeddings is False

@pytest.mark.parametrize("r2_on", [True, False])
def test_fuse_rotation_preserves_function_qk_norm(r2_on):
    m = _toy(qk_norm=True)
    ids = torch.randint(0, VOCAB, (2, 6))
    base = m(ids).logits.detach().clone()
    fuse_rotation_(m, seed=0, r2_on=r2_on, dev=torch.device("cpu"))
    md = (base - m(ids).logits.detach()).abs().max().item()
    assert md < 1e-4, f"qk_norm r2_on={r2_on}: fusion did not preserve function (max|dlogit|={md:.3e})"

def test_fuse_rotation_rejects_v_norm():
    m = _toy(v_norm=True)
    with pytest.raises(AssertionError):
        fuse_rotation_(m, seed=0, dev=torch.device("cpu"))

@pytest.mark.parametrize("qk_norm", [False, True])
def test_fuse_rotation_gated_passes_and_reports(qk_norm):
    m = _toy(qk_norm=qk_norm)
    ids = [torch.randint(0, VOCAB, (1, 6)) for _ in range(3)]
    meta = fuse_rotation_gated_(m, seed=0, dev=torch.device("cpu"), gate_inputs=ids, tol=1e-2)
    assert "max_dlogit" in meta and meta["max_dlogit"] < 1e-4
    assert meta["untied_lm_head"] is True

def test_fuse_rotation_gated_aborts_on_tight_tol():
    m = _toy()
    ids = [torch.randint(0, VOCAB, (1, 6))]
    with pytest.raises(AssertionError):
        fuse_rotation_gated_(m, seed=0, dev=torch.device("cpu"), gate_inputs=ids, tol=1e-12)

def test_fuse_rotation_gated_no_gate_equals_fuse():
    ids = torch.randint(0, VOCAB, (2, 6))
    m1, m2 = _toy(seed=3), _toy(seed=3)
    fuse_rotation_(m1, seed=1, dev=torch.device("cpu"))
    meta = fuse_rotation_gated_(m2, seed=1, dev=torch.device("cpu"), gate_inputs=None)
    assert "max_dlogit" not in meta
    md = (m1(ids).logits - m2(ids).logits).abs().max().item()
    assert md == 0.0, f"gated (no gate) != fuse_rotation_ (max|Δ|={md:.3e})"

def test_builders_orthonormal_and_seeded():
    dev = torch.device("cpu")
    Q = build_residual_Q(HID, seed=0, dev=dev)
    assert (Q.t() @ Q - torch.eye(HID)).abs().max() < 1e-5
    R2 = build_head_R2(HDIM, seed=0, dev=dev)        
    assert (R2.t() @ R2 - torch.eye(HDIM)).abs().max() < 1e-5
    
    assert torch.equal(Q, build_residual_Q(HID, seed=0, dev=dev))
    assert not torch.equal(Q, build_residual_Q(HID, seed=1, dev=dev))

class TinyLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(97, 64)
        self.fc1 = nn.Linear(64, 128, bias=False)
        self.fc2 = nn.Linear(128, 64, bias=False)
        self.lm_head = nn.Linear(64, 97, bias=False)
        g = torch.Generator().manual_seed(0)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.1

    def forward(self, ids):
        return self.lm_head(self.fc2(torch.tanh(self.fc1(self.embed_tokens(ids)))))

def test_no_rotate_recipe_bit_identical_to_datafree():
    spec = get_recipe("moe")
    assert spec.rotate is False and spec.error_feedback is False
    m = TinyLM().eval()
    mq = copy.deepcopy(m)
    out = quantize_model_with_recipe_(mq, "moe")
    assert out["rotation"] is None and out["quant"]["datafree"] == 2 and out["quant"]["ef"] == 0
    for leaf in ("fc1", "fc2"):
        ref = quantize_matrix_k(getattr(m, leaf).weight.data.float(), spec.K,
                                group=spec.group).dequantize(torch.float32)
        assert torch.equal(getattr(mq, leaf).weight.data, ref), f"{leaf} not bit-identical to baseline"
    
    assert torch.equal(mq.lm_head.weight.data, m.lm_head.weight.data)
    assert torch.equal(mq.embed_tokens.weight.data, m.embed_tokens.weight.data)

def test_k2_deploy_rotate_ef_end_to_end():
    m = _toy()
    ids = [torch.randint(0, VOCAB, (24,)) for _ in range(4)]        
    orig = {n: p.detach().clone() for n, p in m.named_parameters() if "gate_proj" in n}
    out = quantize_model_with_recipe_(m, "k2-deploy", tokenizer=None, texts=ids, seed=0)
    assert out["recipe"] == "k2-deploy"
    assert out["rotation"] is not None and out["rotation"]["untied_lm_head"] is True
    assert out["quant"]["linear"] > 0 and out["quant"]["ef"] > 0   
    for n, p in m.named_parameters():
        if "gate_proj" in n:
            assert torch.isfinite(p).all() and not torch.equal(p.data, orig[n])

def test_ef_recipe_requires_texts():
    m = _toy()
    with pytest.raises(ValueError):
        quantize_model_with_recipe_(m, "k3-safe")                  

def test_export_only_recipe_refused():
    m = TinyLM().eval()
    with pytest.raises(NotImplementedError):
        quantize_model_with_recipe_(m, "k2-min")                   

def test_recipe_registry_shape():
    assert set(list_recipes()) == {"k3-safe", "k2-deploy", "k2-min", "moe"}
    for name in list_recipes():
        r = get_recipe(name)
        assert isinstance(r, Recipe) and r.name == name
        assert r.K in (2, 3) and r.group in (32, 64, 128, 256) and r.bpw > 0
        assert "TODO(main)" in r.quality and "TODO(main)" in r.produce_gpu_min  
    
    assert get_recipe("k2-deploy").rotate is True and get_recipe("k2-deploy").error_feedback is True
    assert get_recipe("moe").error_feedback is False           
    assert get_recipe("k2-min").fakequant is False             

def test_get_recipe_unknown_raises():
    with pytest.raises(KeyError):
        get_recipe("nope")
