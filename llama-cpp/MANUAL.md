# sasori — Manual: from a model to running ternary inference

This is the end-to-end user guide: **quantize** a model to the sasori ternary format, **build**
a patched llama.cpp that understands it, and **run** it. For the kernel/patch internals see
[`README.md`](README.md); for the quantizer internals see [`../README.md`](../README.md).

The whole thing is **three steps**:

```
  (1) quantize            (2) build                          (3) run
  HF model / F16 GGUF  ->  model.tq3p.gguf  ->  patched llama.cpp  ->  llama-cli / llama-server
       (sasori, Python)        (TQ{K}P)           (the C kernel, this dir)        (CPU inference)
```

Two facts that frame everything:

- **CPU is the portable deployment path.** The weights are `{-1,0,+1}` so the CPU dot product is add/subtract, not
  multiply — a multiplication-free CPU kernel. This is the deployment *characteristic* (GPU-free,
  retrain-free), **not** a decode-speed win over 4-bit: at `g=256` decode is memory-bound, so K
  (bytes read) sets tok/s, and TQ3P (~6 bpw) is heavier than a 4-bit quant (finer `g` adds
  sub-scale compute on top — see Step 1). The patch also has a CUDA backend for compatible builds;
  use `-ngl 0` for portable CPU deployment or a CUDA-enabled build for GPU/hybrid execution. Metal
  is not validated.
- **Stock llama.cpp / Ollama cannot load these models.** The `TQ{K}P` family are custom `ggml` types
  (ids 42–57) added by the patch in this directory. Without the patched build the GGUF is unreadable.

---

## Prerequisites

| Step | Needs |
|------|-------|
| 1 quantize | Python ≥3.10, `torch`; a GPU helps but CPU works for small models. The `sasori` package (`PhD/sasori`). For an HF model (not an F16 GGUF) also a llama.cpp checkout for `convert_hf_to_gguf.py`. |
| 2 build | `git`, `cmake` ≥3.24, a C/C++ toolchain (gcc/clang on Linux·macOS, **MSVC** on Windows). No Ollama route is supported. |
| 3 run | An x86-64 CPU with **AVX2** for the fast path (any CPU runs the scalar fallback). |

---

## Step 1 — Quantize a model (sasori)

One command turns a model into a ternary GGUF:

```sh
cd PhD/sasori
python -m sasori quantize <hf-model-dir | model.f16.gguf>  -o model.tq3p.gguf  --K 3
# large model, smallest reasoning-capable footprint (K=2 + fine scales):
python -m sasori quantize <14B+ model>  -o model.tq2p_g32.gguf  --K 2 --group 32
```

- An **HF directory** also needs `--llama-cpp <path-to-llama.cpp>`. By default it does a **direct
  one-pass convert** (safetensors → TQ{K}P GGUF, **no F16 intermediate**), reusing llama.cpp's
  `conversion` package for arch + tokenizer; `--via-f16` forces the old two-step path (HF → F16 GGUF
  → inject). An **F16/BF16 GGUF** input goes straight to inject. (BF16→F16 is harmless for TQ{K}P —
  measured penalty 0 — so both paths give the same weights; the direct one just skips the F16 copy.)
- `--K <1..4>` picks the number of planes (default 3); `--group <32|64|128|256>` the scale group-size
  (default 256). **K and g are the quality dials — see below.**
- Not sure which `K`? `python -m sasori suggest-k <hf-dir> --task math` prints a calibrated (heuristic)
  `K` suggestion from activation SQNR — a starting point, not a guarantee (details in [`../README.md`](../README.md)).
- Large / MoE models: data-free CPU conversion can use `--workers`; CUDA conversion is intentionally
  serialized because concurrent Torch CUDA allocation is not safe. Use `--niter` to trade time for fit.

The output is an ordinary `.gguf` file whose target tensors are `TQ{K}P`; norms, router,
embeddings and the head stay FP.

### Choosing K and g (quality dials, not one-size-fits-all)

| K | format | bpw@g256 | use it for |
|---|--------|----------|------------|
| 1 | TQ1P | 2.06 | **skip** — one plane is too coarse post-hoc; output degrades badly (deployable, but for experiments only). |
| 2 | TQ2P | 4.125 | **knowledge / chat / commonsense** — retains ~75–95% of FP on those, but **collapses multi-step reasoning** at g=256 (GSM8K ~3–77% of FP by model scale — finer `g` rescues it, see below). Do **not** use K=2 for math/code/agentic on small models. |
| 3 | TQ3P | 6.1875 | **the safe default** — math, code, reasoning, long-context; recovers ≈FP (~83–100% GSM8K, mostly ≥90%) across 0.5–30B, dense and MoE. |
| 4 | TQ4P | 8.25 | **saturating** — diminishing returns over K=3; only the hardest benchmarks (e.g. competition math) still close at K=4. Above ~6.6 bpw prefer an 8-bit int quant or a stronger base model. |

**`g`** (scale group-size, `--group`) is the fine dial: leave `g=256` for `K=3` (already ≈FP), and use
finer `g` (128/64/32) to rescue **`K=2`** on large models, where `K2 + fine g` matches `K=3` at fewer
bits — at the cost of slower decode. Details in [`../README.md`](../README.md).

K and g are the levers for quality vs bytes (fewer planes / coarser g = fewer bytes read; decode is
memory-bound). The `g=256` kernels are at the AVX2 ceiling; the finer-`g` kernels are correct but
slower (per-sub-scale overhead). You tune K and g, not the kernel.

---

## Step 2 — Build a patched llama.cpp

The kernel ships as a **self-contained patch against a pinned upstream**: llama.cpp tag **`b9509`**
(the patch is `git diff b9509` + the few standalone stub files it needs, so it applies cleanly to
that tag and builds with **no missing pieces** — validated from a fresh clone). It is **portable C**,
so the standalone build is the stock llama.cpp build on every OS.

### Route A — standalone llama.cpp (recommended; Linux · macOS · Windows)

This gives you `llama-cli`, `llama-bench`, `llama-server`. Same cmake commands everywhere.

```sh
# 1. pinned upstream
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b9509

# 2. apply the sasori kernel patch
git apply /path/to/PhD/sasori/llama-cpp/tq-llamacpp-b9509.patch
# registers general.file_type 190..193 as TQ1P..TQ4P in loader diagnostics
git apply /path/to/PhD/sasori/llama-cpp/tq-llamacpp-ftype.patch

# 3. portable CPU build (AVX2 baseline; no host-CPU specialization or OpenMP runtime)
/path/to/PhD/sasori/llama-cpp/build_fast.sh /path/to/patched/llama.cpp
```

For GPU or hybrid inference, use a separate CUDA build (the portable helper deliberately
produces a CPU-only artifact):

```sh
cmake -B build-cuda -DGGML_NATIVE=ON -DGGML_CUDA=ON
cmake --build build-cuda -j"$(nproc)" --config Release --target llama-cli llama-server
```

**Build speed.** A full clean build is **~2 min** on a 6-core CPU (measured: `b9509` + this patch,
`-j8`; the cost is the ~130 `src/models/*.cpp` files in `libllama`, inherent to llama.cpp). **Updating
after a kernel tweak is ~3 s** — just **reuse the `build/` dir** (only the changed file recompiles +
relink; measured 2.7 s for an `arch/x86/quants.c` edit). For fresh-clone speed, install **`ninja`** +
**`ccache`**; the portable command above uses **[`build_fast.sh`](build_fast.sh)**. Its equivalent
explicit CMake configuration is:

```sh
cmake -B build -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON \\
  -DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \\
  -DCMAKE_EXE_LINKER_FLAGS="-static-libgcc -static-libstdc++"
cmake --build build -j"$(nproc)" --target llama-cli llama-bench llama-server
```

(Install once: `conda install -c conda-forge ninja ccache`, or `apt install ninja-build ccache`.)
Drop `llama-server`/`llama-bench` from `--target` if you only need `llama-cli`.

- **`GGML_NATIVE=ON`** auto-detects your CPU's AVX2. For a portable/distributable binary instead use
  `-DGGML_NATIVE=OFF -DGGML_AVX2=ON` (targets the AVX2 baseline; the build also emits per-ISA
  `ggml-cpu` variants with runtime dispatch).
- **Windows (MSVC):** run the same commands from a *“x64 Native Tools Command Prompt for VS 2022”*,
  or add `-G "Visual Studio 17 2022" -A x64`. Binaries land in `build\bin\Release\`. (The AVX2
  intrinsics the kernel uses — `_mm256_maddubs_epi16`, `_mm256_madd_epi16`, shifts/ands — are all
  MSVC-supported; there is **no `pdep`/BMI2 on the hot path**, so nothing OS-specific.)
- Binaries: `build/bin/` (Linux·macOS) or `build\bin\Release\` (MSVC).

### Ollama status

Ollama support is **not a supported deployment route yet**. `tq-ollama-go.patch` covers parser/type
metadata, but the backend kernels, clean-build assembly, and a real `ollama create/run` gate have not
been completed. Use the standalone llama.cpp route above.

---

## Step 3 — Run & validate

```sh
# generate on the portable CPU path (`-ngl 0`); a CUDA-enabled patched build may use a positive -ngl
./build/bin/llama-cli   -m model.tq3p.gguf -ngl 0 -t <ncores> -p "Ternary numbers use three values:"

# measure decode/prefill tok/s
./build/bin/llama-bench -m model.tq3p.gguf -ngl 0 -t <ncores> -p 512 -n 64
```

- `-t <ncores>` = **physical** cores (hyperthreading hurts this kernel; e.g. `-t 6` on a 6-core CPU).
- `-ngl 0` is the portable CPU configuration. GPU/hybrid requires a patched build configured with
  `-DGGML_CUDA=ON`; `sasori run --gpu-layers auto` refuses automatic offload without evidence of it.

**Numerical gate (recommended after any build):** `./build.sh probe` checks the loaded kernel's
dequant + AVX2/scalar `vec_dot` against the sasori Python reference in one call. It calls
`ggml_cpu_init()` first — see Troubleshooting.

---

## Troubleshooting

- **“unknown ggml type 42–57” / model won’t load** → you’re running a *stock* llama.cpp/Ollama. Use a
  build from Step 2 (the patch must be applied to that exact binary).
- **Kernel returns all zeros in a custom harness** → the CPU backend has its **own** f16 lookup table;
  call `ggml_cpu_init()` **once** before any `vec_dot`, else `GGML_CPU_FP16_TO_FP32` returns 0 and
  every ternary dot is 0. (This is a harness requirement, not a kernel bug — `build.sh probe` and the
  `KernelProbe` helper do it for you.)
- **Patch won’t apply** → you’re not on tag `b9509`. The patch is `git diff b9509`; check out that
  exact tag (`git checkout b9509`) on a clean tree. Use `git apply --3way` to resolve trivial context.
- **Slow / wrong-feeling speed** → confirm `-ngl 0`, `-t` = physical cores, and that the AVX2 variant
  loaded (not the scalar fallback). The lever for tok/s is **K** (fewer planes = fewer bytes read);
  `g=256` is memory-bound, while finer `g` also pays per-sub-scale compute.
- **Non-x86 CPU (ARM, …)** → it runs, on the scalar `*_generic` fallback (`arch-fallback.h`); a NEON
  path is future work (backlog D6c).

---

## What is tested (honest status)

- **Linux x86-64 (AVX2):** validated end-to-end — patch applies to `b9509`, builds, and **every
  `TQ{K}P` type** (K=1..4 × g=32/64/128/256) is **bit-exact** vs the sasori Python dequant, with the
  AVX2 and scalar `vec_dot` matching the reference to ~1e-5; real models (Qwen3-0.6B/1.7B/30B-A3B)
  generate coherent text on pure CPU.
- **Windows / macOS:** the build follows the **stock llama.cpp cmake path** and the patch is portable
  C that compiles with AVX2; it is **not yet locally CI’d on those OSes**. Expected to work; report
  back if a build flag differs.
- **GPU CUDA:** supported by the patched CUDA backend; build and benchmark it separately from the
  portable CPU artifact. **Metal:** not validated.
