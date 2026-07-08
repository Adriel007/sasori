# sasori ⇄ llama.cpp / Ollama — the C/Go kernel source of truth

> **New here? Read [`MANUAL.md`](MANUAL.md)** — the end-to-end user guide (quantize → build → run,
> Linux/macOS/Windows). This README is the kernel/patch *reference*.

This directory is the **versioned source of truth** for sasori's ggml types (TQ2P, TQ3P) and
their CPU kernels. The actual code lives as patches against pinned upstream releases so the
PhD repo stays small — we do **not** vendor the ~184 MB llama.cpp fork or the multi-GB build
workspace (those are regenerable). Before this, the kernel existed only as uncommitted working
changes in a workspace outside PhD — i.e. one `rm -rf` from being lost. Now it is here.

## What the patches add

A new ggml quant type per K-trit-plane decomposition produced by the sasori Python pipeline
(`W ≈ Σ_{k=1..K} diag(αᵏ)·Tᵏ`, strided tq2_0 layout per plane, K f16 scales/block):

| type | ggml id | bpw @ g=256 | planes | kernel |
|------|---------|-------------|--------|--------|
| TQ2P | 42 | 4.125 | 2 | scalar + AVX2 `maddubs×2` |
| TQ3P | 43 | 6.1875 | 3 | scalar + AVX2 `maddubs×3` |

Multiplication-free dot vs a Q8_K activation block (`vec_dot_type = Q8_K`). Quantization is
done in Python (sasori); the C `quantize_*` paths are loud `GGML_ABORT` stubs.

**Portability:** the scalar `*_generic` vec_dot is the floor that runs on *any* CPU; AVX2 covers
the whole x86 range (the build emits x64…haswell-AVX2…skylakex-AVX512 variants with runtime
dispatch). All non-x86 arches fall back to the scalar (`arch-fallback.h`). The patch also fixes
a latent bug where TQ2P failed to link on ARM (missing fallback). NEON/T-MAC are future work
(backlog D6c) — we do not ship SIMD unvalidated on its target hardware.

## Provenance (pinned)

- **llama.cpp**: tag `b9509` (upstream commit `6f3a9f3`). Patch: `tq-llamacpp-b9509.patch` (21 files)
  = `git diff b9509` (the TQ2P/TQ3P types, the validate case, the ollama compat hooks) **+ 3 standalone
  stub files** that make it **self-contained** so a fresh `git checkout b9509 && git apply` *builds on
  its own* (validated from a clean clone, 2026-06-26): `src/llama-ollama-compat.h` and
  `tools/mtmd/llama-ollama-compat.h` (no-op shims of Ollama's GGUF-compat layer — genuine no-ops for a
  standard sasori GGUF) and `src/models/laguna.cpp` (loud `GGML_ABORT` vtable stub for the `laguna`
  arch, an unrelated Ollama-experimental arch that leaked into the diff and is never instantiated by
  sasori models — `src/models/*.cpp` is globbed, so the file is auto-compiled). Without these, the
  standalone link fails on the missing header / undefined `laguna` vtable.
- **Ollama**: base commit `f0078ae` (v0.30.x line; uses FetchContent of llama.cpp `b9509`).
  Patch: `tq-ollama-go.patch` (the `fs/ggml` Go type + block-size bindings).

## Apply

```sh
# llama.cpp side
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout b9509
git apply /path/to/PhD/sasori/llama-cpp/tq-llamacpp-b9509.patch

# ollama side (override its pinned llama.cpp with the patched source — see build note)
git -C <ollama> apply /path/to/PhD/sasori/llama-cpp/tq-ollama-go.patch
```

## Build (Ollama with the TQ3P kernel)

Ollama v0.30.x pins llama.cpp `b9509` via FetchContent; override it with
`-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=<patched-llama.cpp>` (gotcha: the SOURCE_DIR override
**skips PATCH_COMMAND**, so the ollama compat patches must be applied to that tree manually).
The build emits one `libggml-cpu-<variant>.so` per ISA + the Go `ollama` binary; the runtime
loads the best variant for the host CPU from `lib/ollama`.

Incremental rebuild without cmake on PATH: the generated build dir has Unix Makefiles, so
`make -j4 <target>` works directly (e.g. `make ggml-base ggml-cpu-haswell`).

## Validation status (2026-06-24, x86)

- All touched `.c` compile, including the AVX2 branch (`-mavx2`).
- `dequantize_row_tq3p` is **bit-exact** vs the sasori Python dequant (diff 0.0).
- The scalar vec_dot is exact (≈3e-9); the **AVX2 vec_dot is validated over 64 blocks**
  (16×1024 with outliers) vs both the reference dot and the scalar (~6e-6 rel).
- **Harness note:** the CPU backend is a shared *module* with its own f16 table — a standalone
  probe must call `ggml_cpu_init()` before any vec_dot, else `GGML_CPU_FP16_TO_FP32` returns 0
  and the kernel returns 0 (the production TQ2P kernel reproduced this, proving it's a harness
  requirement, not a kernel bug).

Pending: full Ollama dist re-assembly (copy rebuilt variants into `lib/ollama`) + the model run.
