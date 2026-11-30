from __future__ import annotations

import os
import re
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT + "/src")
from sasori.ggml_types import ALL, BY_NAME, TQ2P, TQ3P  
from sasori.pack import bytes_per_block_k, bytes_per_block_q4k6  

_PATCH_DIR = os.path.join(_ROOT, "llama-cpp")
_LLAMACPP_PATCH = os.path.join(_PATCH_DIR, "tq-llamacpp-b9509.patch")
_FTYPE_PATCH = os.path.join(_PATCH_DIR, "tq-llamacpp-ftype.patch")
_OLLAMA_PATCH = os.path.join(_PATCH_DIR, "tq-ollama-go.patch")

def test_registry_self_consistent():
    ids = [t.ggml_id for t in ALL]
    assert len(ids) == len(set(ids)), "duplicate ggml ids"
    assert ids == list(range(42, 42 + len(ALL))), "sasori ids must be contiguous from 42"
    for t in ALL:                                            
        if t.scale_fmt == "q4k6":
            assert t.block_bytes() == bytes_per_block_q4k6(t.qk, t.K, t.g)
        else:                                                
            assert t.block_bytes() == bytes_per_block_k(t.qk, t.K, t.g, asym=t.asym)
    assert TQ2P.K == 2 and TQ3P.K == 3

@pytest.mark.skipif(not os.path.exists(_LLAMACPP_PATCH), reason="kernel patch not present")
def test_c_enum_matches_registry():
    text = open(_LLAMACPP_PATCH).read()

    found = dict(re.findall(r"GGML_TYPE_(TQ\dPA?(?:_G\d+|_Q4K6)?)\s*=\s*(\d+)", text))
    for t in ALL:
        assert t.name in found, f"{t.name} not found in C enum patch"
        assert int(found[t.name]) == t.ggml_id, (
            f"C enum {t.name}={found[t.name]} != registry {t.ggml_id}"
        )
    
    q4k6 = [t.name for t in ALL if t.scale_fmt == "q4k6"]
    assert q4k6 and all(n in found for n in q4k6), f"q4k6 enum ids missing from patch: {q4k6}"

def test_llama_ftypes_are_registered_without_collisions():
    text = open(_FTYPE_PATCH).read()
    for k, value in ((1, 190), (2, 191), (3, 192), (4, 193)):
        assert f"LLAMA_FTYPE_MOSTLY_TQ{k}P" in text
        assert f"= {value}" in text
        assert f'return "TQ{k}P"' in text

        assert f"case GGML_TYPE_TQ{k}P:" in text
        assert f"ftype = LLAMA_FTYPE_MOSTLY_TQ{k}P" in text

    
    for t in ALL:
        assert f"case GGML_TYPE_{t.name}:" in text
        assert f"ftype = LLAMA_FTYPE_MOSTLY_TQ{t.K}P" in text

@pytest.mark.skipif(not os.path.exists(_OLLAMA_PATCH), reason="ollama-go patch not present")
def test_go_bindings_present():
    text = open(_OLLAMA_PATCH).read()
    for t in ALL:                                   
        assert f"TensorType{t.name}" in text, f"TensorType{t.name} missing from Go patch"
    
    assert "blockSize*3/4 + 6" in text or "blockSize * 3 / 4 + 6" in text
    
    for t in ALL:
        if t.scale_fmt != "q4k6":
            continue
        formula = f"blockSize*{t.K}/4 + blockSize/32*{t.K} + {t.K}*2"
        assert formula in text, f"q4k6 Go TypeSize formula for {t.name} missing: {formula!r}"
