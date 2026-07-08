# sasori

<a href="https://www.pinterest.com/pin/984810643540647238/">
  <img src="https://i.pinimg.com/736x/e5/e3/81/e5e3811faac071519d1f64730b4f7173.jpg" width="100%" alt="Sasori">
</a>

**Turn any full-precision LLM into a multi-plane ternary model that runs GPU-free on a
commodity CPU — no retraining, no calibration data.**

`sasori` post-hoc quantizes the weights of a dense or MoE language model to `K` ternary
trit-planes (`w ∈ {-1,0,+1}`), writes a GGUF, and ships a small `llama.cpp`/Ollama kernel so
the model runs with **additions instead of weight multiplies**. It is a `torch`-only tool; the
whole pipeline runs on CPU, and quantization parallelizes across cheap GPUs.

## What it's actually good at (and what it isn't)

**The point is access, not speed.** `sasori` fills one specific gap: taking an *arbitrary*
open FP checkpoint and making it a *high-quality*, GPU-free, retrain-free ternary model. That is
something native-only tooling (`bitnet.cpp`) and single-plane ternary types (`TQ1_0`/`TQ2_0`, which
collapse quality) **cannot** produce after the fact.

**Being honest about the trade:** at the reasoning-preserving operating point, `sasori` is
**heavier and slower than a 4-bit integer GGUF** (`Q4_K_M` ≈ 4.8 bpw is smaller and faster).
Decode is memory-bound, and `K=3` reads more bytes than 4-bit. The edge is the *characteristic*
— any model, no GPU, no retrain, multiplication-free — **not** a footprint or throughput record.
If a 4-bit integer quant fits your deployment, use it.

## Install

```sh
pip install -e .          # torch-only; extras: .[gguf] for GGUF output, .[test] for tests
```

## Quickstart — quantize

```sh
python -m sasori quantize <hf-model-dir | model.f16.gguf> -o model.tq3p.gguf --K 3
```

An HF directory also needs `--llama-cpp <path>` (reused for the arch + tokenizer conversion).
A `.gguf` input skips conversion and goes straight to quantization.

## `K` is the quality dial

| K | type | bpw | quality |
|---|------|-----|---------|
| 2 | TQ2P | 4.125 | lighter; **reasoning & long-context** are the sensitive axes (scale-dependent) |
| 3 | TQ3P | 6.1875 | **≈ full precision across capabilities** |

Choose `K` by workload — it is not one-size-fits-all (see the capability table below). The free
per-matrix reconstruction-gain signal flags which layers benefit most.

### Use cases — which `K`

- **`K=2` (4.1 bpw) — edge / IoT, simple assistants.** Smallest footprint. Good for knowledge and
  chat where multi-step reasoning and long-context retrieval aren't the job.
- **`K=3` (6.2 bpw) — the default, and the sweet spot.** ≈ full-precision reasoning, code, and
  agentic / tool use at a fraction of the memory — the best compression-vs-capability trade.
- **`K=4` (~8 bpw) — saturation, research only.** If a *specific* model still falls short at `K=3`
  (its `K=3` benchmark < ~90%), extra planes saturate toward FP. But there is **no CPU kernel for
  K≥4 yet** (fake-quant only), and above ~6.6 bpw an 8-bit integer quant is usually the better call
  — so in practice prefer `K=3`, or a stronger base model, over `K=4`.

## Deploy — GPU-free CPU inference

The `TQ{K}P` GGUF uses custom `ggml` type ids, so it needs a kernel-patched `llama.cpp`/Ollama.
The kernel ships as a self-contained patch against pinned `llama.cpp@b9509`; the end-to-end
build+run guide is **[`llama-cpp/MANUAL.md`](llama-cpp/MANUAL.md)**.

```sh
git -C <llama.cpp@b9509> apply <sasori>/llama-cpp/tq-llamacpp-b9509.patch
cmake -B build <llama.cpp> && cmake --build build -j
./build/bin/llama-cli -m model.tq3p.gguf -ngl 0 -p "..."
```

Without the patch the `TQ{K}P` GGUF won't load; you can instead export a standard-type GGUF of the
reconstructed weights (keeps the quality, not the sub-4-bit size).

## Measured results (honest)

- **Qwen3-30B-A3B (MoE) → TQ3P**, 24.4 GB, sha256-verified — runs on a **pure-CPU box at ~14 tok/s,
  no GPU**. HumanEval **0.86 ≈ FP 0.88** at `K=3`, vs **0.46** at `K=2` → `K` is the quality lever.
- **Qwen3-1.7B on CPU**: TQ3P decode **12.6 tok/s vs F16 6.7 (~1.9×)** (fewer bytes than F16), ppl 25.3 vs 20.1.

Numbers are single-run and hardware-dependent; treat them as order-of-magnitude, not benchmarks.

## Capability retention

`K=3` recovers **≈ full precision across the board**; `K=2` trades footprint for **reasoning and
long-context** — knowledge, code and instruction hold up better. Retention = score(`K`) / score(FP),
**averaged over the k-plane study's open checkpoints**:

| capability | `K=2` | `K=3` |
|---|---|---|
| Knowledge (MMLU / ARC) | 51% | 97% |
| Instruction-following (IFEval, "agentic") | largely holds | ≈ FP |
| Code (HumanEval) | partial (~40–95%, model-dep.) | ≈ FP |
| Math (GSM8K) | **11%** — a cliff | 90% |
| Competition math (MATH-500) | ≤ 31% | ≈ FP |
| Long-context retrieval (NIAH @ 32k) | **33%** | 100% |

The `K=2` drops are **dominated by small models** — models ≥14B tolerate `K=2` far better (GSM8K
~95%). `K=3` is the no-caveat operating point. Full per-model, per-scale grid in the
[k-plane paper](https://doi.org/10.5281/zenodo.21246002).

## How it works & paper

Each weight matrix (and MoE expert) is fit independently into a sum of `K` per-group-scaled trit-planes
— layer-local, weight-only, no calibration or forward pass — which is why it streams and parallelizes.
The method, the capability-vs-cost analysis, and the systems details are in:

- **sasori: No-Retrain Multi-Plane Ternarization for GPU-Free LLM Inference** — [10.5281/zenodo.21247534](https://doi.org/10.5281/zenodo.21247534)

Background on the `K` lever and reasoning recovery: [k-planes](https://doi.org/10.5281/zenodo.21246002) ·
[distillation](https://doi.org/10.5281/zenodo.21248308).

## Tests

```sh
python -m pytest tests -q        # CPU, no GPU, free
```

## License

MIT — see [`LICENSE`](LICENSE). The `llama-cpp/` kernel patches derive from llama.cpp (MIT); its
copyright is preserved.
