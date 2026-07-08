#!/usr/bin/env bash
set -euo pipefail
SRC="${1:?usage: build_fast.sh <patched-llama.cpp-dir> [targets...]}"; shift || true
TARGETS=("$@"); [ ${#TARGETS[@]} -eq 0 ] && TARGETS=(llama-cli llama-bench llama-server)

GEN=() ; LAUNCH=()
if command -v ninja  >/dev/null 2>&1; then GEN=(-G Ninja); echo "[build_fast] ninja: on"; else echo "[build_fast] ninja: not found (using Make)"; fi
if command -v ccache >/dev/null 2>&1; then LAUNCH=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache); echo "[build_fast] ccache: on"; else echo "[build_fast] ccache: not found"; fi

cd "$SRC"
cmake -B build "${GEN[@]}" "${LAUNCH[@]}" -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
cmake --build build -j"$(nproc)" --target "${TARGETS[@]}"
echo "[build_fast] done -> $SRC/build/bin"
command -v ccache >/dev/null 2>&1 && ccache -s 2>/dev/null | grep -iE "hit rate|cacheable" || true
