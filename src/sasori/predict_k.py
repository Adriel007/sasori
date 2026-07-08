from __future__ import annotations

import json
import math
import os
from statistics import NormalDist

__all__ = ["suggest_k", "predict_from_sqnr", "probit_retention"]

_NORM = NormalDist()

LOG2_3 = math.log2(3.0)

_CALIB_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "k_predictor_calib.json")

_TARGET_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

_PROMPTS: dict[str, list[str]] = {
    "math": [
        "Question: If a train travels 60 km in 1.5 hours, what is its average speed? Answer:",
        "Compute step by step: 47 * 23 = ",
        "A shop sells apples at $3 each. How much do 7 apples cost? Let's think:",
        "Solve for x: 3x + 5 = 20. x = ",
        "What is 15% of 240? Reasoning:",
        "If 5 workers build a wall in 8 days, how long for 10 workers? Solution:",
        "The sum of three consecutive integers is 72. Find them. Step by step:",
        "A rectangle has length 12 and width 5. Its area is ",
        "Convert 3/4 to a percentage. Answer:",
        "If x = 2 and y = 3, evaluate x^2 + 2xy + y^2. Working:",
        "John has 24 candies and gives away 1/3. How many remain? Compute:",
        "What is the next number in the sequence 2, 6, 12, 20, ...? Reasoning:",
        "A car uses 8 liters per 100 km. How much for 250 km? Solution:",
        "Find the average of 10, 20, 30, and 40. Answer:",
        "Two angles of a triangle are 45 and 65 degrees. The third is ",
        "Simplify the fraction 18/24. Step by step:",
        "If a pizza is cut into 8 slices and 3 are eaten, what fraction is left?",
        "A number doubled and increased by 7 gives 23. The number is ",
        "Calculate the area of a circle with radius 3 (use pi=3.14). Working:",
        "How many minutes are there in 2.5 hours? Answer:",
        "The price rises from $80 to $100. What is the percent increase? Reasoning:",
        "Factor the expression x^2 - 9. Answer:",
        "A bag has 4 red and 6 blue balls. Probability of red? Solution:",
        "If 12 is 40% of a number, the number is ",
    ],
    "knowledge": [
        "The capital of France is",
        "Water is composed of hydrogen and",
        "The author of Romeo and Juliet is",
        "The largest planet in our solar system is",
        "Photosynthesis occurs primarily in the",
        "The chemical symbol for gold is",
        "The first president of the United States was",
        "The speed of light in vacuum is approximately",
        "The Great Wall is located in the country of",
        "DNA stands for",
        "The currency used in Japan is the",
        "The human heart has this many chambers:",
        "Mount Everest is the tallest mountain on",
        "The painter of the Mona Lisa was",
        "The powerhouse of the cell is the",
        "World War II ended in the year",
        "The freezing point of water in Celsius is",
        "The continent with the most countries is",
        "The element with atomic number 1 is",
        "The longest river in the world is the",
        "The theory of relativity was developed by",
        "The official language of Brazil is",
        "Penicillin was discovered by",
        "The smallest prime number is",
    ],
    "code": [
        "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n    return",
        "# Python function to check if a number is prime\ndef is_prime(n):\n",
        "def reverse_string(s):\n    \"\"\"Return s reversed.\"\"\"\n    return",
        "# Compute factorial recursively\ndef factorial(n):\n",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
        "// JavaScript: sum an array of numbers\nfunction sum(arr) {\n",
        "def max_of_list(nums):\n    \"\"\"Return the maximum element.\"\"\"\n",
        "# Read a file and count its lines in Python\nwith open('f.txt') as f:\n",
        "class Stack:\n    def __init__(self):\n        self.items = []\n    def push(self, x):\n",
        "def is_palindrome(s):\n    \"\"\"Return True if s is a palindrome.\"\"\"\n",
        "# Sort a list of integers ascending\ndef sort_list(xs):\n",
        "def count_vowels(s):\n    \"\"\"Count vowels in s.\"\"\"\n",
        "# SQL: select all users older than 30\nSELECT * FROM users WHERE",
        "def gcd(a, b):\n    \"\"\"Greatest common divisor (Euclid).\"\"\"\n",
        "import json\n# Parse a JSON string into a dict\ndata =",
        "def flatten(nested):\n    \"\"\"Flatten a list of lists.\"\"\"\n",
        "# Binary search in a sorted list\ndef bsearch(arr, target):\n",
        "def merge_dicts(a, b):\n    \"\"\"Merge two dicts.\"\"\"\n    return",
        "for i in range(10):\n    if i % 2 == 0:\n        print(",
        "def to_upper(words):\n    \"\"\"Uppercase each word.\"\"\"\n    return [",
        "# Raise a ValueError if x is negative\ndef check(x):\n",
        "def dot(u, v):\n    \"\"\"Dot product of two vectors.\"\"\"\n",
        "# Remove duplicates from a list, preserving order\ndef dedupe(xs):\n",
        "def word_count(text):\n    \"\"\"Return a dict of word -> count.\"\"\"\n",
    ],
}

def probit_retention(a: float, gamma: float, K: float, theta: float, sigma: float,
                     r_inf: float = 1.0) -> float:
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    return r_inf * _NORM.cdf((a + gamma * K - theta) / sigma)

def predict_from_sqnr(sqnr2: float, sqnr3: float, theta: float, sigma: float,
                      target: float = 0.95, r_inf: float = 1.0,
                      k_min: int = 2, k_max: int = 5) -> dict:
    if sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")
    if not 0.0 < target < 1.0:
        raise ValueError(f"target must be in (0,1), got {target}")
    if not 0.0 < r_inf <= 1.0:
        raise ValueError(f"r_inf must be in (0,1], got {r_inf}")

    gamma = sqnr3 - sqnr2
    a = sqnr2 - 2.0 * gamma                                   
    predicted_R = {K: probit_retention(a, gamma, K, theta, sigma, r_inf)
                   for K in range(k_min, k_max + 1)}

    warnings: list[str] = []
    eff = target / r_inf                                      
    k_min_real: float | None = None

    if gamma <= 1e-9:
        warnings.append(
            "gamma_hat <= 0: SQNR did not increase from K=2 to K=3; the linear-in-K "
            "extrapolation is invalid (noisy or saturated measurement) — treat K with suspicion.")

    if eff >= 1.0:
        
        warnings.append(
            f"retention ceiling r_inf={r_inf:.3f} < target={target:.3f}: no K reaches the "
            "target (architecture ceiling).")

    if gamma > 1e-9 and eff < 1.0:
        z = _NORM.inv_cdf(eff)
        k_min_real = (theta + sigma * z - a) / gamma
        suggested_K = int(math.ceil(k_min_real - 1e-9))
        suggested_K = max(k_min, min(k_max, suggested_K))
    else:
        
        reached = [K for K in range(k_min, k_max + 1) if predicted_R[K] >= target]
        suggested_K = reached[0] if reached else k_max

    if predicted_R[k_max] < target and eff < 1.0 and gamma > 1e-9:
        warnings.append(
            f"even K={k_max} predicts R={predicted_R[k_max]:.3f} < target {target:.3f} "
            "(possible architecture ceiling within the usable K range).")

    return {
        "gamma": gamma,
        "offset_a": a,
        "k_min_real": k_min_real,
        "suggested_K": suggested_K,
        "predicted_R": predicted_R,
        "warning": " ".join(warnings) if warnings else None,
    }

def _load_calib(calib_path: str | None) -> dict:
    path = calib_path or _CALIB_DEFAULT
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"calibration table not found at {path!r}. Ship `k_predictor_calib.json` next to "
            "predict_k.py or pass --calib / calib_path.")
    with open(path) as f:
        calib = json.load(f)
    if "tasks" not in calib:
        raise ValueError(f"calibration file {path!r} has no 'tasks' table")
    return calib

def _find_decoder_layers(model):
    getters = [
        lambda m: m.model.layers,
        lambda m: m.model.decoder.layers,
        lambda m: m.transformer.h,
        lambda m: m.gpt_neox.layers,
        lambda m: m.transformer.blocks,
    ]
    for g in getters:
        try:
            layers = g(model)
        except AttributeError:
            continue
        if layers is not None and len(layers) > 0:
            return layers
    raise RuntimeError(
        "could not locate the decoder-layer list on this model "
        f"({type(model).__name__}); tried model.model.layers, model.model.decoder.layers, "
        "model.transformer.h, model.gpt_neox.layers, model.transformer.blocks. "
        "Add the correct attribute path to _find_decoder_layers.")

def _target_linears(model):
    import torch.nn as nn
    out = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            if leaf in _TARGET_LEAVES and min(mod.weight.shape) >= 64:
                out.append((name, mod))
    return out

def _measure_sqnr(model, device, prompt_ids: list, Ks=(2, 3), group: int = 256, late_frac: float = 0.25):
    import torch
    from .reconstruct import quantize_matrix_k

    layers = _find_decoder_layers(model)
    n = len(layers)
    late = [i for i in range(n) if i >= (1.0 - late_frac) * n] or [n - 1]
    captured: dict[int, "torch.Tensor"] = {}
    handles = []

    def _mk_hook(i):
        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            captured[i] = h.detach().float()
        return hook

    for i in late:
        handles.append(layers[i].register_forward_hook(_mk_hook(i)))

    targets = _target_linears(model)
    if not targets:
        for h in handles:
            h.remove()
        raise RuntimeError(
            "no target projection Linears found (expected q/k/v/o/gate/up/down_proj); "
            "cannot measure SQNR — the model may use an unsupported module naming.")

    try:
        with torch.no_grad():
            
            fp_acts: list[dict[int, "torch.Tensor"]] = []
            sig_sq = {i: 0.0 for i in late}
            for ids in prompt_ids:
                captured.clear()
                model(ids)
                snap = {}
                for i in late:
                    h = captured[i]
                    snap[i] = h.to("cpu")
                    sig_sq[i] += float(h.pow(2).sum().item())
                fp_acts.append(snap)

            sqnr_db: dict[int, float] = {}
            for K in Ks:
                saved = []
                for _name, mod in targets:
                    orig = mod.weight.data
                    saved.append((mod, orig))
                    kp = quantize_matrix_k(orig.detach().float(), K, group=group)
                    mod.weight.data = kp.dequantize(orig.dtype)
                try:
                    err_sq = {i: 0.0 for i in late}
                    for p_idx, ids in enumerate(prompt_ids):
                        captured.clear()
                        model(ids)
                        for i in late:
                            hk = captured[i].to("cpu")
                            hf = fp_acts[p_idx][i]
                            err_sq[i] += float((hf - hk).pow(2).sum().item())
                finally:
                    for mod, orig in saved:
                        mod.weight.data = orig

                tot_sig = sum(sig_sq.values())
                tot_err = sum(err_sq.values())
                if tot_err <= 0.0:
                    raise RuntimeError(
                        f"zero quantization error at K={K} — the model output did not change, "
                        "so SQNR is undefined (targets not actually quantized?).")
                sqnr_db[K] = 10.0 * math.log10(tot_sig / tot_err)
    finally:
        for h in handles:
            h.remove()

    return sqnr_db, {"n_layers": n, "late_layers": late, "n_targets": len(targets)}

def suggest_k(model_dir: str, task: str = "math", target: float = 0.95,
              device: str | None = None, n_prompts: int = 24,
              calib_path: str | None = None) -> dict:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as e:  
        raise ImportError(
            "suggest_k needs `transformers` (and torch): pip install transformers") from e

    calib = _load_calib(calib_path)
    if task not in calib["tasks"]:
        raise ValueError(f"unknown task {task!r}; calibration has {sorted(calib['tasks'])}")
    tcal = calib["tasks"][task]
    theta = float(tcal["theta_db"])
    sigma = float(tcal["sigma_db"])
    r_inf = float(tcal.get("r_inf", 1.0))

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    try:  
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, trust_remote_code=True)
    except TypeError:  
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.to(dev).eval()

    if task not in _PROMPTS:
        raise ValueError(f"no prompt bank for task {task!r}; have {sorted(_PROMPTS)}")
    bank = _PROMPTS[task]
    if n_prompts < 1:
        raise ValueError(f"n_prompts must be >= 1, got {n_prompts}")
    sel = [bank[i % len(bank)] for i in range(n_prompts)]
    prompt_ids = [
        tok(p, return_tensors="pt", truncation=True, max_length=64).input_ids.to(dev)
        for p in sel
    ]

    sqnr_db, meta = _measure_sqnr(model, dev, prompt_ids, Ks=(2, 3))
    pred = predict_from_sqnr(sqnr_db[2], sqnr_db[3], theta, sigma, target=target, r_inf=r_inf)

    return {
        "suggested_K": pred["suggested_K"],
        "sqnr_k2": sqnr_db[2],
        "sqnr_k3": sqnr_db[3],
        "gamma": pred["gamma"],
        "offset_a": pred["offset_a"],
        "k_min_real": pred["k_min_real"],
        "predicted_R": pred["predicted_R"],
        "task": task,
        "target": target,
        "warning": pred["warning"],
        "bpw": round(pred["suggested_K"] * LOG2_3, 3),
        "theta_db": theta,
        "sigma_db": sigma,
        "r_inf": r_inf,
        "calib_status": calib.get("_status", ""),
        "n_layers": meta["n_layers"],
        "late_layers": meta["late_layers"],
        "n_targets": meta["n_targets"],
        "n_prompts": n_prompts,
        "n_unique_prompts": min(n_prompts, len(bank)),
        "device": dev,
    }
