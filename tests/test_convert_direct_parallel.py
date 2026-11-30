from __future__ import annotations

import os
import sys
import time
import json
import types

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

import convert_direct as cd  

def test_ordered_cpu_work_preserves_submission_order():
    work = cd._OrderedCPUWork(2)

    def delayed(value, delay):
        time.sleep(delay)
        return value

    
    work.submit(delayed, "first", 0.08)
    work.submit(delayed, "second", 0.08)
    started = time.monotonic()
    assert list(work.drain()) == ["first", "second"]

    assert time.monotonic() - started < 0.14

def test_ordered_cpu_work_keeps_plain_writer_entries_in_order():
    work = cd._OrderedCPUWork(2)
    work.value(("copy", "before"))
    work.submit(lambda: ("quant", "middle"))
    work.value(("copy", "after"))
    assert list(work.drain()) == [("copy", "before"), ("quant", "middle"), ("copy", "after")]

def test_ordered_cpu_work_can_drain_a_bounded_prefix():
    work = cd._OrderedCPUWork(2)
    work.submit(lambda: "first")
    work.submit(lambda: "second")
    assert len(work) == 2
    assert work.pop_next() == "first"
    assert len(work) == 1
    assert list(work.drain()) == ["second"]

def test_auto_h_uses_gpu_when_the_estimate_fits_within_four_chunks():
    
    assert cd._auto_h_choice(200, True, 100) == ("GPU-chunked", 4)

def test_auto_h_falls_back_to_cpu_when_gpu_would_need_too_many_chunks():
    
    assert cd._auto_h_choice(261, True, 100) == ("CPU-streaming", 1)

def test_auto_h_respects_reproducibility_override():
    assert cd._auto_h_choice(261, True, 100, explicit_chunks=7) == ("GPU-chunked", 7)

def test_auto_h_config_estimate_covers_all_dense_block_linears():
    
    estimate, inn_max = cd._h_estimate_from_config(
        {"hidden_size": 10, "intermediate_size": 20, "num_hidden_layers": 2})
    assert inn_max == 20
    assert estimate == 2 * (6 * 10 * 10 + 20 * 20) * 4

def _dry_run_with_cuda(monkeypatch, tmp_path, capsys, config, free_bytes):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config))
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (free_bytes, free_bytes),
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("RD2_HCHUNKS", raising=False)
    monkeypatch.delenv("RD8_H_CPU", raising=False)
    monkeypatch.delenv("RD_AUTO_H_MAX_CHUNKS", raising=False)
    monkeypatch.setattr(sys, "argv", [
        "convert_direct.py", str(model_dir), "-o", str(tmp_path / "out.gguf"),
        "--llama-cpp", str(tmp_path / "unused"), "--ef", "--dry-run", "--device", "cuda",
    ])
    assert cd.main() == 0
    return capsys.readouterr().out

def test_dry_run_cli_reports_chunked_gpu_from_free_vram(monkeypatch, tmp_path, capsys):
    out = _dry_run_with_cuda(
        monkeypatch, tmp_path, capsys,
        {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 1},
        24 * 2**30,
    )
    assert "auto-H-path: GPU (chunked)" in out
    assert "chunks=1" in out

def test_dry_run_cli_falls_back_to_cpu_after_four_gpu_chunks(monkeypatch, tmp_path, capsys):

    
    out = _dry_run_with_cuda(
        monkeypatch, tmp_path, capsys,
        {"hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40},
        24 * 2**30,
    )
    assert "auto-H-path: CPU (streaming; needs 5 chunks > max 4)" in out
