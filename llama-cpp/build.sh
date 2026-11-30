#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE="${WORKSPACE:-$HOME/ollama-build}"
DIST="${DIST:-$HOME/ollama-tq2p}"
FORK="$WORKSPACE/llamacpp-b9509"
SRC="$WORKSPACE/src"
BUILD="$SRC/build/llama-server-local"          # the Unix-Makefiles build dir (has `make` targets)

cmd_apply() {
  [ -d "$FORK/.git" ] || { echo "clone llama.cpp@b9509 into $FORK first"; exit 1; }
  [ -d "$SRC/.git" ] || { echo "clone ollama into $SRC first"; exit 1; }
  [ "$(git -C "$FORK" rev-parse --verify HEAD)" = "6f3a9f3dee3c27545371044a3a38005721ac8a8e" ] || {
    echo "need pristine llama.cpp@b9509 (6f3a9f3)"; exit 1; }
  [ "$(git -C "$SRC" rev-parse --short=7 HEAD)" = "f0078ae" ] || {
    echo "need pristine ollama commit f0078ae"; exit 1; }
  git -C "$FORK" diff --quiet || { echo "llama.cpp tree is dirty"; exit 1; }
  git -C "$SRC" diff --quiet || { echo "ollama tree is dirty"; exit 1; }
  git -C "$FORK" apply --check "$HERE/tq-llamacpp-b9509.patch"
  git -C "$FORK" apply --check "$HERE/tq-llamacpp-ftype.patch"
  git -C "$SRC"  apply --check "$HERE/tq-ollama-go.patch"
  git -C "$FORK" apply "$HERE/tq-llamacpp-b9509.patch"
  git -C "$FORK" apply "$HERE/tq-llamacpp-ftype.patch"
  git -C "$SRC"  apply "$HERE/tq-ollama-go.patch"
  echo "patches applied. NOTE: ollama's FetchContent SOURCE_DIR override skips PATCH_COMMAND,"
  echo "so the ollama compat patches must already be in $FORK (they are, via tq-llamacpp-*.patch)."
}

cmd_rebuild() {
  command -v make >/dev/null || { echo "need make"; exit 1; }
  [ -d "$BUILD" ] || { echo "missing configured Ollama build at $BUILD; this experimental route needs its explicit FetchContent/CMake setup"; exit 1; }
  command -v go >/dev/null || { echo "need Go: a stock Ollama binary does not carry the patched GGUF type tables"; exit 1; }
  ( cd "$BUILD" && make -j"$(nproc)" )
  echo "copying rebuilt libs -> dist ($DIST/lib/ollama)"
  mkdir -p "$DIST/lib/ollama" "$DIST/bin"
  cp -f "$BUILD"/bin/libggml-base.so "$DIST/lib/ollama/"
  cp -f "$BUILD"/bin/libggml-cpu-*.so "$DIST/lib/ollama/"
  ( cd "$SRC" && GOFLAGS=-mod=mod go build -o "$DIST/bin/ollama" . )
  echo "rebuilt Go binary -> $DIST/bin/ollama"
  echo "done. restart the ollama service to pick up the new libs."
}

cmd_probe() {
  PYBIN="${PYBIN:-python3}"
  export PYTHONPATH="$(cd "$HERE/../src" && pwd):${PYTHONPATH:-}"
  "$PYBIN" - <<'PY'
import numpy as np, torch
from sasori.kernel_probe import KernelProbe
from sasori.reconstruct import quantize_matrix_k
from sasori.ggml_types import ALL
torch.manual_seed(0); np.random.seed(0)
p = KernelProbe.autoload("haswell")
x = np.random.randn(1024).astype(np.float32)
for t in sorted(ALL, key=lambda t: (t.K, t.g)):
    kp = quantize_matrix_k(torch.randn(8, 1024) * 0.05, t.K, group=t.g, niter=20)
    r = p.check_kplane(kp, x)
    print(f"{t.name} (K={t.K},g={t.g}) bit-exact OK: {r}")
PY
}

case "${1:-}" in
  apply)   cmd_apply ;;
  rebuild) cmd_rebuild ;;
  probe)   cmd_probe ;;
  *) echo "usage: $0 {apply|rebuild|probe}"; exit 2 ;;
esac
