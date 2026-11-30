from __future__ import annotations

import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori import cli  

def _ns(**over) -> argparse.Namespace:
    a = cli.build_parser().parse_args(
        ["quantize", "/does/not/matter", "-o", "/tmp/out.gguf", "--K", "auto", "--llama-cpp", "/x"])
    for k, v in over.items():
        if not hasattr(a, k):
            raise AssertionError(f"override {k!r} nao e uma flag real do `quantize` (typo no teste?)")
        setattr(a, k, v)
    return a

def test_k_auto_passes_suggested_k_to_direct_driver(tmp_path, monkeypatch):
    captured = {}

    def fake_suggest_k(model_dir, task, target, device, n_prompts):
        
        return {"suggested_K": 2, "bpw": 3.170}

    def fake_direct(src, output, llama_cpp, **kw):
        captured["K"] = kw["K"]
        captured["group"] = kw["group"]
        return None

    monkeypatch.setattr("sasori.predict_k.suggest_k", fake_suggest_k)
    monkeypatch.setattr("sasori.convert.hf_to_tqkp_direct", fake_direct)

    hf_dir = tmp_path / "hf_model"        
    hf_dir.mkdir()
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"))

    rc = cli._cmd_quantize(ns)
    assert rc == 0
    assert captured["K"] == 2             
    assert captured["group"] == 256
    assert ns.K == 2                       

def test_k_auto_rejects_gguf_input(tmp_path, monkeypatch):
    called = {"suggest": False}
    monkeypatch.setattr(
        "sasori.predict_k.suggest_k",
        lambda *a, **k: called.__setitem__("suggest", True) or {"suggested_K": 2, "bpw": 3.170},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    ns = _ns(input=str(gguf), output=str(tmp_path / "out.gguf"))
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)
    assert called["suggest"] is False      

def test_k_auto_requires_llama_cpp(tmp_path, monkeypatch):
    called = {"suggest": False}
    monkeypatch.setattr(
        "sasori.predict_k.suggest_k",
        lambda *a, **k: called.__setitem__("suggest", True) or {"suggested_K": 2, "bpw": 3.170},
    )
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"), llama_cpp=None)
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)
    assert called["suggest"] is False

def test_k_arg_type_parses_auto_and_int():
    assert cli._k_arg("auto") == "auto"
    assert cli._k_arg("3") == 3
    with pytest.raises(ValueError):
        cli._k_arg("banana")
