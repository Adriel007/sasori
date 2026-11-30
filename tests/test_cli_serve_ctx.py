from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src")
from sasori import cli  

def _args(*, serve: bool, ctx: int, rest: list[str]) -> argparse.Namespace:
    return argparse.Namespace(model="/tmp/model.gguf", serve=serve, ctx=ctx, rest=rest,
                              llama_cpp="/tmp", gpu_layers="0", reserve_gb=1.0,
                              free_vram_gb=0.0, threads=0, numa=False, dry_run=True)

def test_run_auto_ctx_scales_with_parallel_slots(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_find_llama_bin", lambda *_: "/bin/true")
    assert cli._cmd_run(_args(serve=False, ctx=0, rest=["-np", "8"])) == 0
    err = capsys.readouterr().err
    assert "[sasori run] auto-ctx: 32768 (-np 8)" in err

def test_serve_auto_ctx_default_and_explicit_ctx(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_find_llama_bin", lambda *_: "/bin/true")
    assert cli._cmd_run(_args(serve=True, ctx=0, rest=[])) == 0
    assert "[sasori serve] auto-ctx: 8192 (-np 1)" in capsys.readouterr().err
    assert cli._cmd_run(_args(serve=True, ctx=16384, rest=["-np", "8"])) == 0
    assert "auto-ctx" not in capsys.readouterr().err

def test_cuda_build_detection_is_conservative(tmp_path: Path):
    build = tmp_path / "build"
    bindir = build / "bin"
    bindir.mkdir(parents=True)
    binary = bindir / "llama-cli"
    binary.write_text("")
    assert cli._llama_has_cuda(str(binary)) is False
    (build / "CMakeCache.txt").write_text("GGML_CUDA:BOOL=ON\n")
    assert cli._llama_has_cuda(str(binary)) is True
