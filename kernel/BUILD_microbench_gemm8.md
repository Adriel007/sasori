# microbench_gemm8 — build & run (pod, x86 AVX2)

Decides whether a **tiled** TQ3P dot (unpack the 3 trit-planes once per row/super-block, reuse
across an **M=8** q8_K column tile) beats the shipped `ggml_vec_dot_tq3p_q8_K` called 8× (today's
`.nrows=1` prefill). **ROUTE A** = the real extern kernel ×8 (ground truth). **ROUTE B** = the
hand-hoisted AVX2 tile. Prints `RATIO A/B` (tiling speedup) + a correctness gate.

Criterion: **≥1.40× = win, <1.15× = falsified** (documented in the `.c` header).

## Prereqs
- A pod with llama.cpp **b9509 + `tq-llamacpp-b9509.patch`** already built at `/workspace/llama.cpp`
  via the MANUAL step-2 recipe (`cmake -B build -DGGML_NATIVE=ON -DGGML_CUDA=OFF` → AVX2 native).
- Copy **both** files next to each other (the `.c` does `#include "tqkp.h"`):
  ```
  scp sasori/kernel/microbench_gemm8.c sasori/kernel/tqkp.h  pod:/workspace/llama.cpp/
  ```

## Build (one command — no ggml headers needed; only 3 extern symbols are linked)
```
gcc -O3 -mavx2 -mfma -fopenmp \
    /workspace/llama.cpp/microbench_gemm8.c \
    -o /workspace/llama.cpp/microbench_gemm8 \
    -L /workspace/llama.cpp/build/bin -Wl,-rpath,/workspace/llama.cpp/build/bin \
    -lggml-cpu -lggml-base -lstdc++ -lm
```
- Links `ggml_vec_dot_tq3p_q8_K` + `ggml_cpu_init` (libggml-cpu) and `quantize_row_q8_K_ref`
  (libggml-base) — exactly the symbols `kernel_probe.py` resolves, so they are exported.
- `-fopenmp` is what makes `nth>1` split rows across threads; without it `nth` is ignored (serial).
- If the libs are elsewhere, find the `-L` dir with:
  `dirname "$(find /workspace/llama.cpp/build -name 'libggml-base.*' | head -1)"`
  and substitute it in both `-L` and `-rpath`. Works for shared (`.so`) or static (`.a`); keep the
  link order `-lggml-cpu -lggml-base` (cpu depends on base).
- Multi-ISA build (if `-DGGML_NATIVE=OFF` was used) has no plain `libggml-cpu.so`; link the AVX2
  variant instead, e.g. `-l:libggml-cpu-haswell.so` (or rebuild step-2 with `-DGGML_NATIVE=ON`).

## Run (sweep the real shapes at nth ∈ {1,8})
argv is `<in> <out> <iters> <nth>` — **`in` must be a multiple of 256**.
```
cd /workspace/llama.cpp
for shape in "2048 6144" "4864 896"; do
  for nth in 1 8; do
    ./microbench_gemm8 $shape 100 $nth
  done
done
```
Add more layer shapes as desired (e.g. `"3584 18944"`, `"2048 2048"`), same `100 <nth>` tail.

## Default shape list used
- `2048 6144` — mid-size proj (in=2048=8·256).
- `4864 896` — Qwen2.5-0.5B **down_proj** (in=4864=19·256, out=896). NOTE: the "896×4864" layer was
  re-oriented so `in` is a multiple of 256; **in=896 is INVALID for TQ3P** (super-block=256) and the
  kernel/microbench reject it. Feed shapes with `in%256==0`.

## Reading the output
Per line: `RATIO A/B` is the headline (tiling speedup). The `GATE` line must say **PASS**
(`rel < 1e-4`); a FAIL means ROUTE B's tiled math diverged from the shipped kernel and the timing
is meaningless. Exit code is 0 only if the gate passes.
