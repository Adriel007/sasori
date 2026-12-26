# Sasori v3.0: trellis-coded mixed-precision quantization for CPU inference

Paper: **Sasori: Trellis-Coded Mixed-Precision Quantization for Fast CPU LLM Inference**,
[doi:10.5281/zenodo.25668999](https://doi.org/10.5281/zenodo.25668999).

**Scope: research release, measured on one model (`Qwen2.5-1.5B`) on one 4-vCPU AVX-512 VM.**
For larger models, the current Sasori releases are still the CAN ones described in the top-level README.

## Headline results (from the paper)

At equal or smaller GGUF size, on three unseen corpora (Java code, legal bills, news):

| against | perplexity | prefill | decode |
|---|---|---|---|
| `IQ2_S` | 12.2% to 22.7% lower | 1.43× to 1.44× faster | 1.26× to 1.30× faster |
| `Q2_K` | 10.1% to 17.8% lower | 1.87× to 2.09× faster | 0.99× to 1.03× (parity) |

What it does not win: uniform 2.125-bpw `TCQ64-P` trails the larger `IQ2_XS` on source code
(+11.78% perplexity on unseen Java).

## Build

```sh
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout 8b42ea7
git apply <sasori>/v3/patches/sasori_v3_0.patch
cmake -B build -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build -j --target llama-cli llama-bench llama-perplexity llama-quantize
```

The patch also carries the CAN kernel fixes described in Appendix B of the paper.

**Tests.** `test-sasori-v3` and `test-sasori-v2_4` compare floating-point outputs with tight tolerances
and were developed on AVX-512. On an AVX2-only desktop (i5-10400F) the patch builds, the integer
error is 0, but both tests **fail** on floating-point differences up to about 1e-4.
Speeds in the paper are AVX-512 speeds (`pp512` / `tg128`). **On AVX2 it is slow:** one informal run of
`mix242-compact` on the same desktop (4 threads) generated at about 1.7 tokens/s.

## Contents

| folder | what |
|---|---|
| `patches/` | the `llama.cpp` patch |
| `quantize/`, `fastquant/` | quantizers (Python research pipeline and native C++) |
| `eval/` | corpus fetchers, perplexity, speed and coherence harnesses, figure script |
| `results/` | summary JSON files and perplexity logs behind the tables |

The scripts are published as they ran. They use absolute paths of the original VM; run
`python3 relocate.py /path/to/work` first. They expect model files that are not in this repository.
GGUF weights (mix242 and mix292):
[FardoX/Qwen2.5-1.5B-Sasori-v3-CPU-GGUF](https://huggingface.co/FardoX/Qwen2.5-1.5B-Sasori-v3-CPU-GGUF).

Corpora are not redistributed: `eval/build_blind_splits_v3.py` and `build_blind_splits_v24.py`
fetch them from the Hugging Face datasets server.

AI coding and writing assistants were used, as disclosed in the paper.
