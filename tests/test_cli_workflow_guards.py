from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori import cli  

def test_public_parser_exposes_direct_workflow_flags():
    a = cli.build_parser().parse_args([
        "quantize", "/tmp/model", "-o", "/tmp/out.gguf", "--K", "2",
        "--hprop", "--ef", "--rotb", "--kmap", '{"0": 2}',
        "--quant-vision", "--ef-map-min", "0.95",
    ])
    assert a.hprop and a.ef and a.rotb and a.quant_vision
    assert a.kmap == '{"0": 2}' and a.ef_map_min == 0.95

def test_hprop_without_ef_fails_before_any_conversion():
    a = cli.build_parser().parse_args([
        "quantize", "/tmp/model", "-o", "/tmp/out.gguf", "--hprop",
    ])
    with pytest.raises(SystemExit, match="--hprop requires --ef"):
        cli._cmd_quantize(a)

def test_direct_only_flags_reject_gguf_input(tmp_path):
    source = tmp_path / "source.gguf"
    source.write_bytes(b"GGUF")
    a = cli.build_parser().parse_args([
        "quantize", str(source), "-o", str(tmp_path / "out.gguf"), "--ef", "--hprop",
    ])
    with pytest.raises(SystemExit, match="requires an HF model directory"):
        cli._cmd_quantize(a)
