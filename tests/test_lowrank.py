from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

gguf = pytest.importorskip("gguf")
from sasori.gguf_writer import lr_bpw, write_lora_adapter_gguf  
from sasori.reconstruct import lowrank_residual_svd, quantize_matrix_k  

def _W(out, inn, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, inn, generator=g) * 0.05

def _field(reader, key):
    f = reader.get_field(key)
    return None if f is None else f.contents()

def test_writer_format_roundtrip(tmp_path):
    out, inn, r = 48, 256, 8
    U = torch.randn(out, r)               
    Vrow = torch.randn(r, inn)            
    path = tmp_path / "adap.lora.gguf"
    write_lora_adapter_gguf({"blk.0.attn_q.weight": (U, Vrow)}, path, arch="qwen2")

    rd = gguf.GGUFReader(str(path))
    
    assert _field(rd, "general.type") == "adapter"
    assert _field(rd, "adapter.type") == "lora"
    assert float(_field(rd, "adapter.lora.alpha")) == float(r)

    by = {t.name: t for t in rd.tensors}
    ta = by["blk.0.attn_q.weight.lora_a"]                
    tb = by["blk.0.attn_q.weight.lora_b"]                
    assert ta.tensor_type == gguf.GGMLQuantizationType.F16
    assert tb.tensor_type == gguf.GGMLQuantizationType.F16
    
    assert tuple(int(x) for x in ta.shape) == (inn, r)
    assert tuple(int(x) for x in tb.shape) == (r, out)
    
    assert np.array_equal(np.asarray(ta.data).reshape(r, inn),
                          Vrow.numpy().astype(np.float16))
    assert np.array_equal(np.asarray(tb.data).reshape(out, r),
                          U.numpy().astype(np.float16))

def test_writer_rejects_mixed_rank_and_empty(tmp_path):
    with pytest.raises(ValueError):
        write_lora_adapter_gguf({}, tmp_path / "e.gguf")
    mixed = {"a.weight": (torch.randn(8, 4), torch.randn(4, 16)),      
             "b.weight": (torch.randn(8, 6), torch.randn(6, 16))}      
    with pytest.raises(ValueError):                                    
        write_lora_adapter_gguf(mixed, tmp_path / "m.gguf")
    
    write_lora_adapter_gguf(mixed, tmp_path / "ok.gguf", alpha=4.0)

def test_writer_rejects_bad_orientation(tmp_path):
    
    with pytest.raises(ValueError):
        write_lora_adapter_gguf({"w": (torch.randn(8, 4), torch.randn(5, 16))}, tmp_path / "b.gguf")

def test_lowrank_reduces_residual():
    out, inn, r = 64, 512, 16
    W = _W(out, inn)
    kp = quantize_matrix_k(W, 2, group=256, niter=20)
    dq = kp.dequantize(torch.float32)
    U, Vrow = lowrank_residual_svd(W, kp, r)
    assert tuple(U.shape) == (out, r) and tuple(Vrow.shape) == (r, inn)

    base_err = (W - dq).norm().item()
    lr_err = (W - (dq + U @ Vrow)).norm().item()
    assert lr_err < base_err                                          
    
    g = torch.Generator().manual_seed(1)
    Ur = torch.randn(out, r, generator=g); Vr = torch.randn(r, inn, generator=g)
    assert lr_err <= (W - (dq + Ur @ Vr)).norm().item()

def test_orientation_identity_lora_b_at_lora_a(tmp_path):
    out, inn, r = 64, 256, 12
    W = _W(out, inn, seed=3)
    kp = quantize_matrix_k(W, 2, group=256, niter=20)
    U, Vrow = lowrank_residual_svd(W, kp, r)

    path = str(tmp_path / "o.lora.gguf")
    write_lora_adapter_gguf({"blk.0.ffn_down.weight": (U, Vrow)}, path, arch="qwen2")
    rd = gguf.GGUFReader(path)
    by = {t.name: t for t in rd.tensors}
    la = np.asarray(by["blk.0.ffn_down.weight.lora_a"].data).reshape(r, inn).astype(np.float32)  
    lb = np.asarray(by["blk.0.ffn_down.weight.lora_b"].data).reshape(out, r).astype(np.float32)  

    got = lb @ la                                                     
    ref = (U.numpy().astype(np.float16).astype(np.float32)
           @ Vrow.numpy().astype(np.float16).astype(np.float32))     
    assert np.max(np.abs(got - ref)) <= 1e-4                         
    
    dq = kp.dequantize(torch.float32).numpy()
    assert np.linalg.norm(W.numpy() - (dq + got)) < np.linalg.norm(W.numpy() - dq)

def test_lr_bpw_matches_formula():
    out, inn, r = 64, 256, 8
    U = torch.zeros(out, r); Vrow = torch.zeros(r, inn)
    expect = 16 * r * (out + inn) / (out * inn)                       
    assert abs(lr_bpw({"w": (U, Vrow)}) - expect) < 1e-9

def test_inject_emits_sibling_adapter(tmp_path):
    from sasori.convert import _adapter_path, inject_tqkp
    from sasori.gguf_writer import write_gguf

    src = tmp_path / "f16.gguf"
    write_gguf(src, arch="qwen2", tensors={                          
        "blk.0.attn_q.weight": _W(64, 256).numpy().astype(np.float16),
        "blk.0.attn_norm.weight": np.ones(64, np.float16),
        "output.weight": np.zeros((8, 256), np.float16),             
    })

    dst = tmp_path / "base.tq2p.gguf"
    inject_tqkp(str(src), str(dst), K=2, group=256, niter=15, device="cpu",
                lowrank=True, lr_rank=8)

    ap = _adapter_path(str(dst))
    assert os.path.exists(ap) and ap == str(dst)[:-5] + ".lora.gguf"

    rd = gguf.GGUFReader(ap)
    names = {t.name for t in rd.tensors}
    assert names == {"blk.0.attn_q.weight.lora_a", "blk.0.attn_q.weight.lora_b"}  
    assert _field(rd, "adapter.type") == "lora"
    assert float(_field(rd, "adapter.lora.alpha")) == 8.0
