from __future__ import annotations

import argparse
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori import cli  

def _ns(**over) -> argparse.Namespace:
    a = cli.build_parser().parse_args(
        ["quantize", "/does/not/matter", "-o", "/tmp/out.gguf", "--K", "2", "--llama-cpp", "/x"])
    for k, v in over.items():
        if not hasattr(a, k):
            raise AssertionError(f"override {k!r} nao e uma flag real do `quantize` (typo no teste?)")
        setattr(a, k, v)
    return a

def test_moe_routes_to_direct_driver(tmp_path, monkeypatch):
    captured = {}

    def fake_direct(src, output, llama_cpp, **kw):
        captured.update(kw)
        return None

    monkeypatch.setattr("sasori.convert.hf_to_tqkp_direct", fake_direct)
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"), moe=True, moe_seed=7, ef=True, K=2)
    assert cli._cmd_quantize(ns) == 0
    assert captured["moe"] is True
    assert captured["moe_seed"] == 7
    assert captured["ef"] is True             

def test_moe_rejects_rot(tmp_path, monkeypatch):
    called = {"direct": False}
    monkeypatch.setattr("sasori.convert.hf_to_tqkp_direct",
                        lambda *a, **k: called.__setitem__("direct", True))
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"), moe=True, rot=True)
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)
    assert called["direct"] is False

def test_moe_rejects_via_f16(tmp_path, monkeypatch):
    monkeypatch.setattr("sasori.convert.hf_to_tqkp_direct", lambda *a, **k: None)
    monkeypatch.setattr("sasori.convert.hf_to_f16_gguf", lambda *a, **k: None)
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"), moe=True, via_f16=True)
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)

def test_moe_rejects_asym(tmp_path, monkeypatch):
    monkeypatch.setattr("sasori.convert.hf_to_tqkp_direct", lambda *a, **k: None)
    hf_dir = tmp_path / "hf_model"
    hf_dir.mkdir()
    
    ns = _ns(input=str(hf_dir), output=str(tmp_path / "out.gguf"), moe=True, asym=True, K=1)
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)

def test_moe_rejects_gguf_input(tmp_path, monkeypatch):
    called = {"inject": False}
    monkeypatch.setattr("sasori.convert.inject_tqkp",
                        lambda *a, **k: called.__setitem__("inject", True))
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    ns = _ns(input=str(gguf), output=str(tmp_path / "out.gguf"), moe=True)
    with pytest.raises(SystemExit):
        cli._cmd_quantize(ns)
    assert called["inject"] is False

def test_hf_to_tqkp_direct_puts_moe_on_cmdline(tmp_path, monkeypatch):
    from sasori import convert
    seen = {}
    monkeypatch.setattr(convert.subprocess, "run",
                        lambda cmd, check=False, **k: seen.update(cmd=cmd))
    
    driver = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(convert.__file__))),
                          "..", "scripts", "convert_direct.py")
    assert os.path.exists(driver), "convert_direct.py should exist in the tree"
    convert.hf_to_tqkp_direct(str(tmp_path), str(tmp_path / "o.gguf"), "/llama", K=2, group=256,
                              moe=True, moe_seed=3)
    cmd = seen["cmd"]
    assert "--moe" in cmd
    i = cmd.index("--moe-seed")
    assert cmd[i + 1] == "3"

def test_parser_accepts_moe(tmp_path, monkeypatch):
    import sasori.cli as clim
    grabbed = {}
    monkeypatch.setattr(clim, "_cmd_quantize", lambda a: grabbed.__setitem__("ns", a) or 0)
    clim.main(["quantize", str(tmp_path), "-o", "o.gguf", "--moe", "--moe-seed", "5", "--K", "2"])
    assert grabbed["ns"].moe is True and grabbed["ns"].moe_seed == 5
    grabbed.clear()
    clim.main(["quantize", str(tmp_path), "-o", "o.gguf", "--K", "2"])
    assert grabbed["ns"].moe is False and grabbed["ns"].moe_seed == 0

def test_convert_direct_moe_body_present():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src = open(os.path.join(here, "scripts", "convert_direct.py"), encoding="utf-8").read()
    assert "wired but NOT implemented" not in src                 
    assert "def _moe_quantize_experts" in src                     
    assert "sem KPlane pre-quantizado" in src                     
    assert "incompativel com --kmap" in src
