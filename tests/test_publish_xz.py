from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "scripts" / "publish_xz.sh"

@pytest.fixture
def fake_hf(tmp_path: Path) -> tuple[dict[str, str], Path]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "hf-calls.log"
    hf = bindir / "hf"
    hf.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "if [[ $1 == auth && $2 == whoami ]]; then exit 0; fi\n"
        "if [[ $1 == upload ]]; then printf '%s|%s|%s\\n' \"$2\" \"$3\" \"$4\" >> \"$HF_CALL_LOG\"; exit 0; fi\n"
        "exit 2\n"
    )
    hf.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
    env["HF_CALL_LOG"] = str(log)
    return env, log

@pytest.mark.parametrize("compressor,suffix", [("xz", ".xz"), ("zstd", ".zst")])
def test_publish_roundtrip_uses_documented_repo_first_order(
    tmp_path: Path, fake_hf: tuple[dict[str, str], Path], compressor: str, suffix: str
):
    if shutil.which(compressor) is None:
        pytest.skip(f"{compressor} not installed")
    env, log = fake_hf
    model = tmp_path / "model.gguf"
    model.write_bytes(os.urandom(16 * 1024))
    result = subprocess.run(
        ["bash", str(_SCRIPT), "--compressor", compressor, "org/model", str(model)],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    artifact = model.with_name(model.name + suffix)
    assert artifact.is_file() and artifact.stat().st_size > 0
    assert f"{compressor} round-trip md5=" in result.stdout
    assert log.read_text().strip() == f"org/model|{artifact}|{artifact.name}"

def test_publish_accepts_legacy_model_first_order(tmp_path: Path, fake_hf: tuple[dict[str, str], Path]):
    if shutil.which("xz") is None:
        pytest.skip("xz not installed")
    env, log = fake_hf
    model = tmp_path / "legacy.gguf"
    model.write_bytes(b"SASORI" * 1024)
    subprocess.run(
        ["bash", str(_SCRIPT), str(model), "org/legacy", "artifacts/legacy.xz"],
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    assert log.read_text().strip() == f"org/legacy|{model}.xz|artifacts/legacy.xz"
