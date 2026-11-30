from __future__ import annotations

import copy
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori.calibrate import collect_hessians, quantize_model_data_aware_  
from sasori.reconstruct import quantize_matrix_k  

VOCAB, D = 97, 64

class TinyLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB, D)
        self.fc1 = nn.Linear(D, 2 * D, bias=False)
        self.fc2 = nn.Linear(2 * D, D, bias=False)
        self.small = nn.Linear(D, 16, bias=False)   
        self.lm_head = nn.Linear(D, VOCAB, bias=False)
        g = torch.Generator().manual_seed(0)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.1

    def forward(self, ids):
        h = torch.tanh(self.fc1(self.embed_tokens(ids)))
        h = self.fc2(h)
        _ = self.small(h)                           
        return self.lm_head(h)

def _texts(n: int = 6, T: int = 32, seed: int = 1) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (T,), generator=g) for _ in range(n)]

class FakeTok:

    def __call__(self, text, return_tensors="pt", truncation=True, max_length=512):
        ids = torch.tensor([[ord(c) % VOCAB for c in text[:max_length]]])
        return SimpleNamespace(input_ids=ids)

def test_collect_shapes_symmetry_psd():
    m = TinyLM().eval()
    Hs = collect_hessians(m, None, _texts(), n_seqs=6, max_length=32)
    assert set(Hs) == {"fc1", "fc2"}                
    for name, inn in (("fc1", D), ("fc2", 2 * D)):
        H = Hs[name]
        assert H.shape == (inn, inn) and H.dtype == torch.float32
        assert torch.allclose(H, H.t(), atol=1e-5)
        ev = torch.linalg.eigvalsh(H.double())
        assert ev.min().item() >= -1e-5, f"{name} not PSD (min eig {ev.min().item():.3e})"

def test_collect_normalization_matches_manual():
    m = TinyLM().eval()
    texts = _texts()
    Hs = collect_hessians(m, None, texts, n_seqs=len(texts), max_length=32)
    with torch.no_grad():
        xs = torch.cat([m.embed_tokens(t.reshape(1, -1)).reshape(-1, D) for t in texts])
    ref = xs.t() @ xs / xs.shape[0]
    assert torch.allclose(Hs["fc1"], ref, atol=1e-5)

def test_collect_respects_n_seqs_and_max_length():
    m = TinyLM().eval()
    texts = _texts(n=6, T=64)
    Hs = collect_hessians(m, None, texts, n_seqs=3, max_length=32)
    with torch.no_grad():
        xs = torch.cat([m.embed_tokens(t[:32].reshape(1, -1)).reshape(-1, D) for t in texts[:3]])
    ref = xs.t() @ xs / xs.shape[0]
    assert torch.allclose(Hs["fc1"], ref, atol=1e-5)

def test_collect_chunks_bit_identical():
    m = TinyLM().eval()
    texts = _texts()
    H1 = collect_hessians(m, None, texts, n_seqs=6, max_length=32, chunks=1)
    H2 = collect_hessians(m, None, texts, n_seqs=6, max_length=32, chunks=2)
    assert set(H1) == set(H2)
    for k in H1:
        assert torch.equal(H1[k], H2[k])

def test_collect_str_path_matches_tensor_path():
    m = TinyLM().eval()
    texts_t = _texts(n=4, T=16)
    texts_s = ["".join(chr(int(i)) for i in t) for t in texts_t]
    Ha = collect_hessians(m, None, texts_t, n_seqs=4, max_length=16)
    Hb = collect_hessians(m, FakeTok(), texts_s, n_seqs=4, max_length=16)
    assert set(Ha) == set(Hb)
    for k in Ha:
        assert torch.equal(Ha[k], Hb[k])

def test_collect_strings_without_tokenizer_raises():
    m = TinyLM().eval()
    with pytest.raises(ValueError):
        collect_hessians(m, None, ["abc"], n_seqs=1)

@pytest.mark.parametrize("K", [2, 3])
def test_quantize_model_data_aware_counts_and_changes(K):
    m = TinyLM().eval()
    Hs = collect_hessians(m, None, _texts(), n_seqs=6, max_length=32)
    mq = copy.deepcopy(m)
    st = quantize_model_data_aware_(mq, K, group=32, hessians=Hs)
    assert st["linear"] == 2 and st["ef"] == 2 and st["datafree"] == 0
    assert st["expert_mats"] == 0
    for leaf in ("fc1", "fc2"):
        w = getattr(mq, leaf).weight.data
        assert torch.isfinite(w).all()
        assert not torch.equal(w, getattr(m, leaf).weight.data)
    
    assert torch.equal(mq.lm_head.weight.data, m.lm_head.weight.data)
    assert torch.equal(mq.small.weight.data, m.small.weight.data)
    assert torch.equal(mq.embed_tokens.weight.data, m.embed_tokens.weight.data)

def test_quantize_fallback_datafree_bit_identical():
    m = TinyLM().eval()
    mq = copy.deepcopy(m)
    st = quantize_model_data_aware_(mq, 2, group=32, hessians={})
    assert st["linear"] == 2 and st["ef"] == 0 and st["datafree"] == 2
    for leaf in ("fc1", "fc2"):
        ref = quantize_matrix_k(getattr(m, leaf).weight.data.float(), 2,
                                group=32).dequantize(torch.float32)
        assert torch.equal(getattr(mq, leaf).weight.data, ref)

def test_quantize_partial_hessians_mixed_counts():
    m = TinyLM().eval()
    Hs = collect_hessians(m, None, _texts(n=4), n_seqs=4, max_length=32)
    mq = copy.deepcopy(m)
    st = quantize_model_data_aware_(mq, 2, group=32, hessians={"fc1": Hs["fc1"]})
    assert st["linear"] == 2 and st["ef"] == 1 and st["datafree"] == 1

@pytest.mark.parametrize("K", [2, 3])
def test_quantize_identity_H_close_to_datafree(K):
    m = TinyLM().eval()
    m_ef, m_df = copy.deepcopy(m), copy.deepcopy(m)
    eye = {"fc1": torch.eye(D), "fc2": torch.eye(2 * D)}
    st = quantize_model_data_aware_(m_ef, K, group=32, hessians=eye)
    assert st["ef"] == 2
    quantize_model_data_aware_(m_df, K, group=32, hessians={})
    for leaf in ("fc1", "fc2"):
        a = getattr(m_ef, leaf).weight.data
        b = getattr(m_df, leaf).weight.data
        match = (a - b).abs().le(1e-5).float().mean().item()
        assert match >= 0.99, f"{leaf}: H=I EF diverged from data-free (match={match:.4f})"
