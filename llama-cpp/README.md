# sasori ⇄ llama.cpp — kernel source of truth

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

**CUDA (GPU) path.** The patch also wires every TQ{K}P family (incl. the `_G{32,64,128}` and
`_Q4K6` variants) into `ggml_get_to_fp16_cuda` with a `dequantize_block_tqkp_*` kernel that mirrors
the CPU dequant bit-for-bit, then routes matmul through the stock **dequant → cuBLAS fp16 GEMM** path
(no mmvq/mmq kernel yet). Two dispatch gates force that route and avoid the `mul_mat_vec_q`
`GGML_ABORT`: `ggml_cuda_should_use_mmvq` (main dispatch) **and** `ggml_cuda_should_fuse_mul_mat_vec_q`
(the fused GLU/bias path) both return `false` for these types. On-GPU activations go through fp16, not
Q8_K as on CPU, so tiny numeric drift vs the CPU vec_dot is expected (same caveat class as upstream PR
`ggml-org/llama.cpp#11183`) — but measured equal to print precision: Qwen2.5-1.5B TQ2P_Q4K6 gives
**PPL 2.7883 on `-ngl 99` (GPU) == 2.7883 on `-ngl 0` (CPU)** on the same GGUF (validated 2026-07-16,
A5000 sm86, `GGML_CUDA=ON`). Purpose: run the otherwise-CPU-bound TQ eval on GPU (e.g. MATH-500@14B).

**CUDA fused decode (`mul_mat_vec_tqkp`).** For the single-token DECODE case (`ne11==1`),
`ggml_cuda_mul_mat` routes every fused-supported TQ family — the f16-scale ones (`TQ{K}P` == g256 +
`_G{32,64,128}`) **and `_Q4K6`** (the ship format) — to a *fused* mat-vec kernel that reads the PACKED
weights directly (K·2/8 B/weight — 0.52 at K2-g256) and decodes trits on the fly, instead of
materializing fp16 and calling cuBLAS. Decode is bandwidth-bound, so cutting ~4× the weight traffic
is a real win. The kernel is **coalesced + multi-warp** (warps split the row's super-blocks, 4 warps/
row = `blockDim 128`, warp+block reduce). Measured speedups vs the dequant→cuBLAS path:

| model | GPU | g256 | q4k6 |
|-------|-----|------|------|
| 7B    | RTX 4090 | 2.96× (1-warp) | — |
| 14B   | A100-80  | **3.48×** (tg 56.6 vs 16.2) | **2.11×** (33.7 vs 16.0) |

Output is numerically **identical** to the dequant→cuBLAS reference (same greedy generation). The
1-warp MVP first did NOT win (parallelism-bound); multi-warp (4 warps) was the fix (2.18× over 1-warp
on the A100). Beyond 4 warps doesn't help → the remaining ceiling (56.6 t/s ≈ 26% of A100 bandwidth)
is compute/latency of the scalar fp32 decode; closing it needs the int8/`dp4a` mmvq of PR #11183 (much
more wiring, and only helps if compute-bound). **Fused is DECODE-ONLY (`ne11==1`)**: for batch ≥ 2 a
small-batch fused kernel was tried and did NOT beat cuBLAS (pp8 110 vs 120 t/s) — cuBLAS uses tensor
cores for the batched GEMM, which our scalar kernel can't match; prefill stays on dequant→cuBLAS (pp512
≈ 3767 t/s, already compute-bound/near-optimal). Toggle off with `SASORI_NO_FUSED_MMVEC=1`.

**Portability:** the scalar `*_generic` vec_dot is the floor that runs on *any* CPU; AVX2 covers
the whole x86 range (the build emits x64…haswell-AVX2…skylakex-AVX512 variants with runtime
dispatch). All non-x86 arches fall back to the scalar (`arch-fallback.h`). The patch also fixes
a latent bug where TQ2P failed to link on ARM (missing fallback). NEON/T-MAC are future work
(backlog D6c) — we do not ship SIMD unvalidated on its target hardware.

## Provenance (pinned)

- **llama.cpp**: tag `b9509` (upstream commit `6f3a9f3`). Patch: `tq-llamacpp-b9509.patch` (24 files)
  = `git diff b9509` (the TQ2P/TQ3P types + `_G`/`_Q4K6` variants, the CPU vec_dot, the CUDA
  dequant→cuBLAS path, the validate case, the ollama compat hooks) **+ 3 standalone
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

## Ollama status (unsupported)

The following notes document the unfinished compatibility work only; they are **not** a supported
deployment path.  Stock Ollama cannot load or execute TQ GGUFs.  Ollama v0.30.x pins llama.cpp
`b9509` via FetchContent; override it with
`-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=<patched-llama.cpp>` (gotcha: the SOURCE_DIR override
**skips PATCH_COMMAND**, so the ollama compat patches must be applied to that tree manually).
The build emits one `libggml-cpu-<variant>.so` per ISA + the Go `ollama` binary; the runtime
loads the best variant for the host CPU from `lib/ollama`.

Incremental rebuild without cmake on PATH: the generated build dir has Unix Makefiles, so
`make -j4 <target>` works directly (e.g. `make ggml-base ggml-cpu-haswell`).

## Running: GPU / CPU / hybrid (`sasori run`)

`sasori run <model.gguf>` wraps `llama-cli`/`llama-server` and auto-picks `-ngl` to use the whole
host: full-GPU when the model fits VRAM, **hybrid** partial offload (N layers GPU, rest CPU) when it
doesn't, CPU-only with no GPU. The same TQ GGUF runs on any split — the type is wired into both the
CUDA (dequant→cuBLAS) and CPU (vec_dot) backends; measured **identical PPL across `-ngl 0/20/40`**
on Qwen3-14B TQ2P_Q4K6 (validated 2026-07-16). `--gpu-layers N` overrides; `--numa` wraps `numactl
--interleave=all`. GPU needs a `GGML_CUDA=ON` build.

**Performance notes (measured, Qwen3-14B TQ2P_Q4K6, 10.7 GB, A100-80 + EPYC 7343):**
- **GPU (full offload):** tg ≈ 10.7 t/s, pp ≈ 3000 t/s. The usable path for interactive 14B.
- **Hybrid** (`-ngl 20`): speeds **prefill** massively (pp 625 vs 5 t/s CPU) but **not decode**
  (tg ≈ 1.1 ≤ CPU) — the per-token CPU↔GPU sync dominates latency-bound decode. Hybrid's value is
  *fitting* a model that won't fit VRAM (+ fast prefill), not speeding generation.
- **CPU decode is NUMA-sensitive.** A big *dense* model reads all its weights per token, so on a
  multi-NUMA-node server, spanning nodes with threads causes remote-memory access that **craters**
  decode: measured tg **1.8 t/s @ 8 cores/2 nodes → 0.47 @ 16 cores/4 nodes** (and OS-scheduled
  `-t 32/64` collapses further). **Do not default to all-core `-t`** on such hosts — pin to ~2
  adjacent NUMA nodes or use `--numa`. (This is a deploy-config lever, not a kernel defect; AVX2 is
  confirmed active for every TQ type incl. q4k6.) A MoE model is lighter per token (reads only active
  experts), and small models are cache-resident and NUMA-immune — hence dense-14B is the slow case.
- `g=32`/`q4k6` (fine scales, for K2 quality) costs ~1.8× the per-super-block vec_dot work of
  `g=256`; prefer `g=256` when CPU decode speed matters more than the last points of K2 retention.

## Validation status (2026-06-24, x86)

- All touched `.c` compile, including the AVX2 branch (`-mavx2`).
- `dequantize_row_tq3p` is **bit-exact** vs the sasori Python dequant (diff 0.0).
- The scalar vec_dot is exact (≈3e-9); the **AVX2 vec_dot is validated over 64 blocks**
  (16×1024 with outliers) vs both the reference dot and the scalar (~6e-6 rel).
- **Harness note:** the CPU backend is a shared *module* with its own f16 table — a standalone
  probe must call `ggml_cpu_init()` before any vec_dot, else `GGML_CPU_FP16_TO_FP32` returns 0
  and the kernel returns 0 (the production TQ2P kernel reproduced this, proving it's a harness
  requirement, not a kernel bug).

Pending: backend-kernel integration, full distribution re-assembly (copy rebuilt variants into
`lib/ollama`), and a real `ollama create/run` gate.  Use standalone patched llama.cpp meanwhile.

## MoE ternary GPU-decode fix (2026-07-18)
`fix_mmid_moe.py` — aplicar APÓS `git apply tq-llamacpp-b9509.patch`. O patch cobre o decode ternário
no `mul_mat` denso (`ggml_cuda_should_use_mmvq→false` p/ TQ), mas NÃO o path MoE `mul_mat_id`:
`get_mmvq_mmid_max_batch` retornava `MMVQ_MAX_BATCH_SIZE>0` p/ TQ → `mul_mat_vec_q(TQ)` → `mmvq.cu` `GGML_ABORT`.
O fix força `get_mmvq_mmid_max_batch→0` p/ tipos TQ (`should_use_mmq` já é false p/ TQ) → MoE cai no
`dequant→cuBLAS`. Validado no Qwen3-30B-A3B K3 (server `-ngl 99` sobe sem fatal; MATH-500 GPU N=200 e2e).
