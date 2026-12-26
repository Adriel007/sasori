# sasori

<a href="https://www.pinterest.com/pin/984810643540647238/">
  <img src="https://i.pinimg.com/736x/e5/e3/81/e5e3811faac071519d1f64730b4f7173.jpg" width="100%" alt="Sasori">
</a>

**2-bit LLMs that run on a plain CPU.** `sasori` compresses open-weight language models to about 2 bits per weight
with **CAN**, an additive code decoded by table lookups, and ships a `llama.cpp` CPU kernel for it. The flagship is
**Qwen3.8-27B in 7.0 GB** (2.05 bits/weight counted over the whole file) keeping **98.6 % of the bf16 GSM8K score**,
decoding at **1.77× the speed of Q4_0** on a 4-vCPU CPU, with no GPU.

> **New (26 Dec 2026): [Sasori v3.0](v3/)**, trellis-coded mixed-precision quantization for fast CPU inference ([paper](https://doi.org/10.5281/zenodo.25668999)). Research release measured on `Qwen2.5-1.5B`; [GGUF weights](https://huggingface.co/FardoX/Qwen2.5-1.5B-Sasori-v3-CPU-GGUF). Fast on AVX-512 only.

> **Status (1 Dec 2026).** CAN is the current format. The ternary `TQ{K}P` format that this repo shipped in July
> (and that the Python package in `src/` still implements) is kept below as the [legacy line](#legacy-line-ternary-tqkp-july-2026).
> Every number here is one run unless stated otherwise. Fact and hypothesis are labelled; negatives are listed next to the claims.

## Download and run

| model | file | size | bits/weight (whole file) | GSM8K (N=1319) | share of bf16 |
|---|---|---|---|---|---|
| [Qwen3.8-27B](https://huggingface.co/FardoX/Qwen3.8-27B-Sasori-2bit-CPU-GGUF) | `Qwen3.8-27B-CAN-kd.gguf` (default) | 7.00 GB | 2.0496 | 0.8764 | 98.55 % |
| [Qwen3.8-27B](https://huggingface.co/FardoX/Qwen3.8-27B-Sasori-2bit-CPU-GGUF) | `Qwen3.8-27B-CAN-A6.gguf` (below 2 bits) | 6.82 GB | **1.9965** | 0.8726 | 98.12 % |
| [Qwen3.8-27B](https://huggingface.co/FardoX/Qwen3.8-27B-Sasori-2bit-CPU-GGUF) | `Qwen3.8-27B-CAN-kd-mtpQ4_K.gguf` (fast: `-kd` with the MTP layer in Q4_K, for speculative decoding) | 7.13 GB | 2.0879 | 167/200 on CPU, same as `-kd` (first 200 items) | |
| [Phi-3-mini-4k](https://huggingface.co/FardoX/Phi-3-mini-4k-instruct-Sasori-2bit-CPU) | `config-B/…-CAN-kd-B.gguf` (whole model in CAN) | 0.97 GB | 2.020 | WikiText-2 PPL 8.63 (FP16 5.83) | |
| [Phi-3-mini-4k](https://huggingface.co/FardoX/Phi-3-mini-4k-instruct-Sasori-2bit-CPU) | `…-CAN128-kd-A.gguf` (embedding and head in bf16) | 1.32 GB | 2.753 (2.031 on block linears) | WikiText-2 PPL 8.10 | |

"Whole file" = file bytes × 8 / number of weights, so it includes the header, tokenizer, codebooks and embedding.

The kernel is a set of patches for `llama.cpp` (CPU only: no CUDA or Metal):

| patch | `llama.cpp` base | CPU | what was checked |
|---|---|---|---|
| `can/can4.patch` (**default**) | `ad9d9e8` | x86 AVX2 | same output as `can3` bit for bit; faster at some thread counts (see Speed) |
| `can/can3.patch` | `ad9d9e8` | x86 AVX2 | previous kernel |
| `can/can3.patch`, then `can/can3_neon.patch` | `ad9d9e8` | ARM (aarch64 NEON) | output identical bit for bit to AVX2 in 64 test cases under `qemu-aarch64` (gcc and clang); **speed on real ARM hardware not measured** |
| `can/can4_master.patch` (**recommended on current llama.cpp**) | `713fee7` (master, 1 Dec 2026) | x86 AVX2 | `can4` kernel on master: output identical bit for bit to `can3_master`; generation 1.04× / 1.09× the `ad9d9e8` `can4` build at 2 / 6 threads on one laptop (no regression); loads Qwen3.8-27B; Phi-3 supported |
| `can/can3_master.patch` | `713fee7` (master, 1 Dec 2026) | x86 AVX2 | kernel output identical bit for bit, and Phi-3 perplexity identical (7.3345), to the `ad9d9e8` build on the same VM; speed not measured; Phi-3 supported |
| `can/can3_phi3.patch` | `ad9d9e8` | x86 AVX2 | Phi-3 files |


```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout ad9d9e8f50e6ff9a6bfbbdd3aef6d74a8428cf4e
git apply <sasori>/can/can4.patch          # Phi-3: can/can3_phi3.patch
cmake -B build -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama-cli llama-server
./build/bin/llama-server -m Qwen3.8-27B-CAN-kd.gguf -c 8192 -ngl 0
# fast variant: -m Qwen3.8-27B-CAN-kd-mtpQ4_K.gguf --spec-type draft-mtp
```

Stock `llama.cpp` cannot load these files. The A6 file needs `can4.patch`, the current `can3.patch` or `can3_master.patch` (types `CAN128D8`/`CAN96D8`);
the July-era patch does not have them.

## How CAN works

- **Additive code.** Each group of 8 weights is the sum of 4 codewords, one from each of 4 learned codebooks of 16 entries
  (int8). That is 4 nibbles per 8 weights: 2 bits per weight for the codes.
- **Rotation and scales.** Weights are rotated by a block Hadamard transform (blocks of 512) on the input side, with one
  fp16 scale per (row, 512 columns): 130 bytes per (row, 512 columns). A6 stores that scale as an 8-bit index into a
  256-entry fp16 palette per tensor.
- **Decoding is table lookups.** The CPU kernel builds small tables from the activations and reads them with `pshufb`
  (AVX2), so a weight is never dequantized to a float in the inner loop.
- **Production.** Hessian-aware vector PTQ (GPTQ-style, 128 C4 blocks + 128 blocks generated by the model), then a short
  knowledge distillation against the bf16 model that trains **only the scales and the norms**. Codes, codebooks and file
  size do not change. The 27B file cost about US$ 7.7 of rented GPU time in total.

CAN is not data-free (it uses calibration text) and not multiplication-free (one multiply per scale).

## Results on Qwen3.8-27B

GSM8K: full test set (N=1319), greedy, thinking off, 768-token cap, fixed item order. MATH-500: same harness.

| file | bits/weight | GSM8K | of bf16 | MATH-500 (4096-token cap) | of bf16 |
|---|---|---|---|---|---|
| bf16 | 16 | 0.8893 | 100 % | 432/500 | 100 % |
| **CAN + KD** (`-kd`) | 2.0496 | **0.8764** | **98.55 %** | 395/500 | 91.44 % |
| **CAN + KD, A6** | **1.9965** | **0.8726** | **98.12 %** | not run | |
| CAN, PTQ only | 2.0496 | 0.8249 | 92.75 % | not run | |

- **The GSM8K scores were measured on an exact FP16 emulation of the CAN weights on a GPU.** To check that the emulation
  stands for the real file, we ran the real GGUFs on the CPU kernel (laptop, Intel i5-1334U) on the first 200 items,
  each under its own pre-registration: `-kd` 167/200 on CPU vs 168/200 emulated (same right/wrong outcome on 98.5 % of
  items, McNemar p = 1.0); A6 170/200 vs 167/200 (97.5 %, p = 0.375). No disagreement was detected. That is not a proof
  of equivalence: with N = 200, differences of 1–2 points cannot be seen.
- **A6 vs `-kd`:** not distinguishable on GSM8K (19 vs 24 discordant items, p = 0.54). A6 reuses the `-kd` distillation;
  it changes only the scale width (8-bit palette), the embedding and the MTP layer (both CAN-96).
- **Both files are detectably below bf16** when compared with a bf16 re-run on the same GPU class (`-kd` 98.38 %, p = 0.020;
  A6 97.96 %, p = 0.0079).
- **MATH-500 holds less than GSM8K.** The gap is not explained by answers cut at the token cap: raising the cap from 1536
  to 4096 left it unchanged (91.64 % → 91.44 %).

### Speed on CPU

Generation (`llama-bench tg128`), ratio taken inside the same VM:

| file | machine | against | ratio |
|---|---|---|---|
| Qwen3.8-27B, PTQ file (same layout as `-kd`) | AMD EPYC 9655, 4 vCPU, AVX2 build, 3 VMs | Q4_0 | **1.77×** (1.63–1.80); 5.75 vs 3.25 tok/s |
| Qwen3.8-27B, A6 | Xeon 2.2 GHz, 2 cores, 1 VM, n = 6 | `-kd` | 0.95× (mean; median 0.98×) |
| Qwen3.8-27B `-kd`, `can4` kernel | laptop Intel i5-1334U (2 P + 8 E cores), n = 6 | `can3` kernel | **1.21×** at 6 threads; 1.02× at 2 threads (tie) |
| Phi-3-mini (A / B) | Xeon 2.2 GHz, 4 vCPU, 1 VM | Q4_0 | 2.2× / 2.3× |
| Phi-3-mini (B), **ARM** (NEON patch) | Neoverse-N2, 4 vCPU (GitHub Actions `ubuntu-24.04-arm`), 1 run, n = 6 | Q4_0 | **1.82×** generation (tg64); prompt 0.62× |
| Llama-2-7B (CAN-B) | Xeon 2.2 GHz, 4 vCPU, 1 VM | IQ2_XXS | 4.66× |
| Llama-2-7B (CAN-B) | Xeon Gold 6342, AVX-512, 7.65 vCPU | IQ2_XXS | 1.87× |

`can4` splits the work between the laptop's fast and slow cores; the best `can4` setting over the best `can3` setting on that
laptop is only 1.05× (ranges overlap), so the gain is mostly at thread counts where `can3` was unbalanced. The `-kd` file was not re-timed against Q4_0; it has the same tensor types, so the same speed is expected (Hypothesis).
Prompt processing is 1.7× Q4_0 on the EPYC VMs; on the AVX-512 host it is slower than IQ2 (our kernel is AVX2 only).

**Speculative decoding with the model's own MTP layer** (llama.cpp `draft-mtp`, one laptop):
with the MTP layer stored in CAN-128 it *loses* (0.91×, acceptance 0.47). Storing only that layer in Q8_0 (+0.10 bits/weight)
raises acceptance to 0.82 and gives **1.30×** [1.26, 1.35] at 12 threads (1.03× at 6). In Q4_K (+0.038 bits/weight, the released
`-mtpQ4_K` file) the speedup stays within 5 % of Q8_0 (ratio 1.002 [0.954, 1.056], 12 threads). With `can4` and the MTP layer
together, generation is **1.37×** [1.33, 1.41] the plain `can3` file at 6 threads (Q8_0 MTP, short GSM8K prompts; 1.28× at 12).
- **Quality of the fast file:** on the first 200 GSM8K items (CPU, `can4`, 6 threads, speculation on) it scored 167/200, the same
  as `-kd` without speculation (1 discordant item each way, McNemar p = 1). With N = 200, a real drop of up to ~3 points could still pass.
- On this CPU path the logits depend on batch size, so the accelerated text is not always identical to the plain one (136 of 200
  answers identical).

## Going below 2 bits

Without distillation, quality falls quickly below 2 bits (same 300 GSM8K items, PTQ only, emulation):

| file | bits/weight | correct of 300 |
|---|---|---|
| bf16 | 16 | 266 |
| CAN-128 + KD | 2.05 | 255 |
| CAN-128 | 2.05 | 243 |
| mixed: 3 codebooks in `ffn_gate`/`ffn_up`, 4 elsewhere | 1.79 | 204 |
| CAN-96 (3 codebooks everywhere) | 1.53 | 100 |

The damage concentrates in `ffn_gate`/`ffn_up` at 3 codebooks. A6 (1.9965) is today the only file here under 2.00 bits/weight
with near-bf16 GSM8K. Whether distillation can rescue the 1.5–1.8 range is open (not run).

## Where CAN does not win

- **Retrained models are ahead on GSM8K per byte.** PrismML's Bonsai-27B (1-bit, Q1_0, 1.128 bits/weight) scores 0.8863 with
  54 % of the bytes of the `-kd` file; Ternary-Bonsai-2-27B (2.140) scores 0.8886. Paired with CAN on the same items, the
  differences are +1.0 to +1.6 points and mostly not significant (p = 0.097 and 0.24 against `-kd`), but every point estimate
  favours Bonsai. CAN's case is post-training (no retraining of the model) and CPU decoding speed.
- **Published perplexity of QuIP#, QTIP, LLVQ and PV-Tuning is better** on Llama-2-7B (the last three with fine-tuning).
  On Phi-3-mini (2.03 bits/weight on the block linears, the count those papers use), CAN+KD reaches WikiText-2 PPL 8.10 against AQLM 8.85 but PV-Tuning 6.88.
- **At ~2.6 bits/weight the Llama-2 advantage over IQ2 disappears** (CAN-A 6.62 vs IQ2_S 6.04 PPL).
- **Small models do not hold:** MiniCPM5-2B with CAN+KD keeps 0.75 GSM8K against 0.92 for the original.
- **Other codes we tried** (complex {±1,±i}, Hurwitz, E8, tensor-train, low-rank + CAN, chained CAN) did not beat CAN at
  equal bits in our triage. A 64-entry codebook with groups of 12 lowers layer output error by about 3.5 % at the same rate
  (6 tensors, Llama-2-7B), not yet tested end to end.
- **Prompt-free n-gram speculation loses** on this hybrid model (0.66–0.90×).

## Limits

- One run per configuration; GSM8K 95 % intervals are about ±1.8 points. GSM8K (short prompts) is the main benchmark;
  MATH-500 only for `-kd`; no long-context, agentic or vision tests on CAN.
- The CAN-96 embedding of A6 was checked only at 512-token context; on another model a CAN-96 embedding collapsed at 4096.
- ARM: kernel output identical bit for bit to x86 on a real Neoverse-N2; speed measured on that one cloud runner only (not on Mac or phones).
- Speeds come from cloud VMs and one laptop; your CPU will differ. On the i5-1334U laptop the 27B decode used about half
  of the measured memory bandwidth, so it is not purely bandwidth-bound there.
- The PTQ/KD production scripts are research code and are not packaged here yet. The Hugging Face repos carry the codes
  (`ptq/`, `kd/delta.npz`) needed to rebuild the `-kd` GGUF, plus logs and pre-registrations.

---

## Legacy line: ternary `TQ{K}P` (July 2026)

Everything below describes the July ternary format. Its numbers are still valid for `TQ{K}P`; it is no longer the product.

**Turn any full-precision LLM into a multi-plane ternary model that runs GPU-free on a
commodity CPU — no retraining, no calibration data.**

`sasori` post-hoc quantizes the weights of a dense or MoE language model to `K` ternary
trit-planes (`w ∈ {-1,0,+1}`), writes a GGUF, and ships a small `llama.cpp` patch so
the model runs with **additions instead of weight multiplies**. It is a `torch`-only tool:
data-free CPU conversion can parallelize independent tensors, while CUDA conversion is deliberately
serialized for correctness. **Stock Ollama is not supported yet**; its parser patch alone does not
provide the required runtime kernels.

### What it's actually good at (and what it isn't)

**The point is access, not speed.** `sasori` fills one specific gap: taking an *arbitrary*
open FP checkpoint and making it a *high-quality*, GPU-free, retrain-free ternary model. That is
something native-only tooling (`bitnet.cpp`) and single-plane ternary types (`TQ1_0`/`TQ2_0`, which
collapse quality) **cannot** produce after the fact.

**Being honest about the trade:** at the reasoning-preserving operating point, `sasori` is
**heavier and slower than a 4-bit integer GGUF** (`Q4_K_M` ≈ 4.8 bpw is smaller and faster).
Decode is memory-bound, and `K=3` reads more bytes than 4-bit. The edge is the *characteristic*
— any model, no GPU, no retrain, multiplication-free — **not** a footprint or throughput record.
If a 4-bit integer quant fits your deployment, use it.

### Install

```sh
pip install -e .          # torch-only; extras: .[gguf] for GGUF output, .[test] for tests
```

### Quickstart — quantize

```sh
python -m sasori quantize <hf-model-dir | model.f16.gguf> -o model.tq3p.gguf --K 3
```

An HF directory also needs `--llama-cpp <path>` (reused for the arch + tokenizer conversion).
A `.gguf` input skips conversion and goes straight to quantization.

### `K` and `g` — the quality dials

**`K`** = number of trit-planes (coarse dial); **`g`** = scale group-size (fine dial — smaller `g`
means more per-group f16 scales, hence more bits and a closer fit). Both run GPU-free:
`--K <1..4> --group <32|64|128|256>` (default `--K 3 --group 256`). The free per-matrix
reconstruction-gain signal flags which layers benefit most.

| K | type | bpw (g=256) | when |
|---|------|-------------|------|
| 1 | TQ1P | 2.06 | **skip it** — one plane is too coarse for post-hoc quant; output degrades badly. Deployable, but for experiments only. |
| 2 | TQ2P | 4.125 | edge / knowledge / chat; **collapses multi-step reasoning at g=256** (GSM8K 3–77% of FP by model scale) — finer `g` rescues it on large models (see below) |
| 3 | TQ3P | 6.1875 | **the default and sweet spot** — ≈ full precision on reasoning, code, agentic use |
| 4 | TQ4P | 8.25 | **saturating** — the extra plane over `K=3` gives diminishing returns (only the hardest benchmarks, e.g. competition math, still close at `K=4`). Above ~6.6 bpw an 8-bit integer quant is usually the better call; prefer `K=3` or a stronger base model. |

#### `g` (group-size) — mostly a `K=2` knob

`K=3` recovers ≈FP at any `g`, so keep `g=256` there — finer `g` just adds bits. `K=2` *is* very
g-sensitive, and finer `g` rescues it, but fully only on **large models**. Measured GSM8K retention
(score / FP; `lm-eval` N=100 fake-quant, which the kernel reproduces **bit-exactly**, so these are the
deployed numbers):

| `K=2` GSM8K retention | g=256 (4.1 bpw) | g=64 (4.5 bpw) | g=32 (5.0 bpw) |
|---|---|---|---|
| Qwen3-1.7B | 3% | 4% | 19% |
| Qwen2.5-7B | 20% | 69% | 84% |
| Qwen3-14B | 29% | 91% | 100% |
| Qwen3-30B-A3B | 77% | 89% | 99% |

At matched bpw (`K2,g32` = 5.0 bpw vs `K3,g256` = 6.19), `K2 + fine g` **wins on ≥14B** (14B 100% vs
83%, 30B 99% vs 94% — with fewer bits) but loses on smaller models (use `K=3` there). Cost: finer `g`
decodes slower (more sub-scales per block). `K=3`/`K=4` stay ≈flat across `g` — the fine dial only
moves `K=2`.

#### Not sure which `K`? `suggest-k`

```sh
python -m sasori suggest-k <hf-model-dir> --task math   # prints a K suggestion; does not quantize
```

Probes late-layer activation SQNR and prints a calibrated `K` guess. It is a **heuristic, not a
guarantee** — SQNR is a proxy for (not a measurement of) downstream accuracy, the calibration is
study-fit, MoE experts aren't probed, and it suggests `K` only (not `g`). Use it as a starting point,
then verify on your task; when in doubt, `K=3`.

### Recipes — one config per deployment target

The default `quantize` above is **data-free** (no calibration, no forward pass) — the retrain-free,
data-free pitch. Two of the recipes below trade that pitch for a **small calibration set** to rescue
`K=2` or tighten `K=3`; they stay opt-in. `sasori.rotate` exposes them (`from sasori.rotate import
RECIPES, quantize_model_with_recipe_`) and the fusion primitive `fuse_rotation_`.

| recipe | K / g | rotation | error-feedback | bpw | quality (retention) | produce cost | when |
|---|---|---|---|---|---|---|---|
| `k3-safe` | 3 / 256 | — | yes (512 seqs) | 6.19 | ≈FP — *prelim* MATH-500 95.8% FP (N=200, one model) | not measured | reasoning / code / agentic — the no-caveat default |
| `k2-deploy` | 2 / 256 | **rotA** (zero cost) | yes (512 seqs) | 4.125 | *prelim* 78.8% FP GSM8K (N=200, 3 seeds, one model) | not measured | edge / knowledge / chat with `K=2` rescued, **no training** |
| `k2-min` | 2 / q4k6 | — | — (data-free) | ~4.44 | *prelim* 73.9% FP MATH-500 — loses ~26% on hard reasoning vs `K=3` | ~free (data-free, streams) | smallest footprint; **avoid for math/agentic** |
| `moe` | 3 / 256 | — | — (data-free) | 6.19 | ≈FP — *pilot* 30B-A3B HumanEval 0.86 ≈ FP 0.88 (single run, N=50) | ~free (data-free) | MoE — **data-free by design** (see below) |

Preliminary numbers are single-model / single-benchmark. The planned multi-seed ship-point run and the
GPU-minutes to produce each EF artifact were not done before this line was frozen.

#### `K=2` rescue: rotation + error-feedback (no training)

`K=2` collapses multi-step reasoning at `g=256`. The rescue that the campaign landed on is **`rotA` +
error-feedback**, both retrain-free:

- **`rotA`** — a QuaRot/SpinQuant-style orthogonal rotation (a dense Haar `Q` fused into the residual
  stream + a per-head Hadamard `R2` on the V→O path) fused entirely into the weights. It is
  **function-preserving in full precision** (max|Δlogit| ~1e-4) and adds **zero inference cost**, but
  makes the weights more incoherent so the ternary fit degrades less. `fuse_rotation_` applies it;
  it asserts loudly on non-Qwen2/Llama layouts (incl. Qwen3 per-head `q_norm`/`k_norm`) rather than
  skipping silently.
- **error-feedback** — GPTQ/OBQ-style code assignment against a small layer Hessian (`sasori.calibrate`).

Measured (Qwen2.5-1.5B, `K2-g256`, GSM8K N=200, 3 seeds): plain EF retains **58.5% FP**;
`rotA`+EF lifts it to **78.8% FP** (+20.3pp) and collapses the seed variance (std 0.059→0.004). This
is a *preliminary* result on one model; no multi-seed `k2-deploy` ship-point was run. Rotations are cited without a novelty claim (QuaRot arXiv:2404.00456, SpinQuant
arXiv:2405.16406, ITQ3_S arXiv:2603.27914).

#### MoE is data-free by design

The `moe` recipe does **not** use error-feedback and does **not** rotate the attention. Error-feedback
reconstructs each matrix better, but on a MoE that better-yet-biased fit **flips the sensitive router**
and collapses the eval (a clean negative: attention-EF drops the 30B to 0.33). The symmetric
data-free fit preserves routing. `K=3` is the validated safe MoE point; a fitting `K=2` MoE recipe is
an open question.

#### Legacy: distillation (`sasori.distill`)

Earlier the `K=2` rescue was pitched around a **LoRA knowledge-distillation** adapter. The campaign
**closed that chapter**: a later run showed a data-free `rotA`+EF base already reaches **90.8% FP with no
training**, and a CE distillation adapter on top **adds nothing** (−1pp). So the shipped `K=2` recipe
is **rotation + error-feedback, not distillation**. `sasori.distill` remains in the tree as a
documented legacy path — it was worth ~+0.32 flex (to ~61% FP) *before* the rotation recipe existed
and over a weaker base — but it is no longer the recommended route. It also costs a training run, one
adapter per model/task, and ~+19% bits.

### Deploy — GPU-free CPU inference

The `TQ{K}P` GGUF uses custom `ggml` type ids, so it needs a kernel-patched `llama.cpp`.
The kernel ships as a self-contained patch against pinned `llama.cpp@b9509`; the end-to-end
build+run guide is **[`llama-cpp/MANUAL.md`](llama-cpp/MANUAL.md)**.

```sh
git -C <llama.cpp@b9509> apply <sasori>/llama-cpp/tq-llamacpp-b9509.patch
git -C <llama.cpp@b9509> apply <sasori>/llama-cpp/tq-llamacpp-ftype.patch
cmake -B build <llama.cpp> && cmake --build build -j
./build/bin/llama-cli -m model.tq3p.gguf -ngl 0 -p "..."
```

Without the patch the `TQ{K}P` GGUF won't load; you can instead export a standard-type GGUF of the
reconstructed weights (keeps the quality, not the sub-4-bit size).

### Measured results (honest)

- **Qwen3-30B-A3B (MoE) → TQ3P**, 24.4 GB, sha256-verified — runs on a **pure-CPU box at ~14 tok/s,
  no GPU**. HumanEval **0.86 ≈ FP 0.88** at `K=3`, vs **0.46** at `K=2` → `K` is the quality lever.
  This 30B line is a single pilot run (HumanEval N=50); its throughput and HumanEval numbers are a
  demonstration, not a committed benchmark — no log is shipped for them.
- **Qwen3-1.7B on CPU**: TQ3P decode **12.6 tok/s vs F16 6.7 (~1.9×)** (fewer bytes than F16), ppl 25.3 vs 20.1.

Numbers are single-run and hardware-dependent; treat them as order-of-magnitude, not benchmarks.

### Capability retention

`K=3` recovers **≈ full precision across the board**; `K=2` trades footprint for **reasoning and
long-context** — knowledge, code and instruction hold up better. Retention = score(`K`) / score(FP),
**averaged over the k-plane study's open checkpoints**:

Retention at `g=256` (the `K=2` column is what finer `g` lifts — see above):

| capability | `K=2` | `K=3` |
|---|---|---|
| Knowledge (MMLU / ARC) | 51% | 97% |
| Instruction-following (IFEval, "agentic") | largely holds | ≈ FP |
| Code (HumanEval) | partial (~40–95%, model-dep.) | ≈ FP |
| Math (GSM8K) | **11%** — a cliff | 90% |
| Competition math (MATH-500) | ≤ 31% | ≈ FP |
| Long-context retrieval (NIAH @ 32k) | **33%** | 100% |

The `K=2` drops are **dominated by small models**; larger models tolerate `K=2` better and finer `g`
closes the gap (GSM8K retention reaches ~100% on 14B/30B at `g=32` — see the K/g section). `K=3` is
the no-caveat operating point at any `g`. Full per-model, per-scale grid in the
[k-plane paper](https://doi.org/10.5281/zenodo.21246002).

### How it works & paper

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

MIT — see [`LICENSE`](LICENSE). The kernel patches in `llama-cpp/` and `can/` derive from llama.cpp (MIT); its copyright is
preserved. Model weights on Hugging Face follow their base model's license.

---

> **Footnote (ternary line).** Tried MoE expert-offload and ternary-draft speculative decoding for low-RAM CPU inference — both negative-to-marginal (native mmap already wins; spec-decode only ~1.1–2.2×, no rescue for big dense models). Picking `K`/`g` to fit RAM is what works.
