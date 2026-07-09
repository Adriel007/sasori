from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")

gguf = pytest.importorskip("gguf")
from sasori.gguf_writer import (  
    TQ2P_TYPE_ID, dualplane_to_tq2p_bytes, register_tq2p, write_gguf,
)
from sasori.reconstruct import quantize_matrix  

def _llm_like(out, inn, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, inn, generator=g) * 0.05

def test_register_tq2p_idempotent():
    t1 = register_tq2p(256)
    t2 = register_tq2p(256)
    assert t1 is t2 and int(t1) == TQ2P_TYPE_ID
    assert gguf.GGMLQuantizationType(TQ2P_TYPE_ID).name == "TQ2P"

def test_write_read_roundtrip(tmp_path):
    dp = quantize_matrix(_llm_like(64, 256), group=256, niter=20)     
    norm = np.ones(64, dtype=np.float16)
    raw_expected = dualplane_to_tq2p_bytes(dp)

    path = tmp_path / "toy.gguf"
    write_gguf(path, arch="sasori-toy",
               tensors={"blk.0.attn_q.weight": dp, "blk.0.attn_norm.weight": norm},
               metadata={"sasori.method": "tq2p", "sasori.group": 256})

    r = gguf.GGUFReader(str(path))
    by_name = {t.name: t for t in r.tensors}

    qt = by_name["blk.0.attn_q.weight"]
    assert qt.tensor_type == gguf.GGMLQuantizationType.TQ2P
    assert tuple(int(x) for x in qt.shape) == (256, 64)              
    assert np.array_equal(np.asarray(qt.data).reshape(-1), raw_expected.reshape(-1))

    nt = by_name["blk.0.attn_norm.weight"]
    assert nt.tensor_type == gguf.GGMLQuantizationType.F16
    assert np.array_equal(np.asarray(nt.data).reshape(-1), norm)

    assert r.get_field("sasori.method").contents() == "tq2p"
    assert int(r.get_field("sasori.group").contents()) == 256

def test_writer_refuses_outliers(tmp_path):
    dp = quantize_matrix(_llm_like(64, 256), group=256, niter=20, outlier_frac=0.02)
    with pytest.raises(NotImplementedError):
        write_gguf(tmp_path / "x.gguf", arch="x", tensors={"w": dp})

def test_tq3p_kplane_roundtrip(tmp_path):
    from sasori.gguf_writer import TQ3P_TYPE_ID, kplane_to_tqkp_bytes
    from sasori.reconstruct import quantize_matrix_k

    kp = quantize_matrix_k(_llm_like(128, 1024), 3, group=256, niter=15)
    exp = kplane_to_tqkp_bytes(kp)
    path = tmp_path / "tq3p.gguf"
    write_gguf(path, arch="sasori-toy",
               tensors={"blk.0.attn_q.weight": kp, "token_embd.weight": np.zeros((8, 4), np.float16)},
               metadata={"sasori.method": "tq3p", "llama.block_count": 1})
    r = gguf.GGUFReader(str(path))
    qt = next(t for t in r.tensors if t.name == "blk.0.attn_q.weight")
    assert int(qt.tensor_type) == TQ3P_TYPE_ID == 43
    assert gguf.GGMLQuantizationType(TQ3P_TYPE_ID).name == "TQ3P"
    assert np.array_equal(np.asarray(qt.data).reshape(exp.shape), exp)

def test_tqkp_g_variable_roundtrip(tmp_path):
    from sasori.gguf_writer import kplane_to_tqkp_bytes
    from sasori.ggml_types import BY_KG
    from sasori.reconstruct import quantize_matrix_k

    kp = quantize_matrix_k(_llm_like(64, 512), 2, group=64, niter=15)   
    exp = kplane_to_tqkp_bytes(kp)
    tid = BY_KG[(2, 64)].ggml_id
    path = tmp_path / "tq2p_g64.gguf"
    write_gguf(path, arch="sasori-toy",
               tensors={"blk.0.attn_q.weight": kp, "token_embd.weight": np.zeros((8, 4), np.float16)},
               metadata={"sasori.group": 64})
    r = gguf.GGUFReader(str(path))
    qt = next(t for t in r.tensors if t.name == "blk.0.attn_q.weight")
    assert int(qt.tensor_type) == tid
    assert gguf.GGMLQuantizationType(tid).name == "TQ2P_G64"
    assert np.array_equal(np.asarray(qt.data).reshape(exp.shape), exp)
