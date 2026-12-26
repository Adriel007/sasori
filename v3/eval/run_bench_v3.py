#!/usr/bin/env python3
"""
Sasori v3.0 (Phase 16) Stage 16-2A — Uninterrupted Quiescent 5-Round Interleaved llama-bench.

Compares 13 models on BIN_V3 in one uninterrupted alternating FWD/REV 5-round run (65 runs):
  1.  v3_TCQ64-f16    (sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-f16emb.gguf)
  2.  v3_TCQ64-cmp    (sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-compact.gguf)
  3.  v3_TCQ64_3S-f16 (sasori_v3_0_15b/qwen2.5-1.5b-TCQ64_3S-v3-f16emb.gguf)
  4.  v3_mix242-f16   (results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf)
  5.  v3_mix242-cmp   (results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf)
  6.  v3_mix292-f16   (results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf)
  7.  v3_mix292-cmp   (results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf)
  8.  v3_IQ2_XXS-f16  (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_XXS-imat32c-f16emb.gguf)
  9.  v3_IQ2_XS-f16   (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_XS-imat32c-f16emb.gguf)
  10. v3_IQ2_S-f16    (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-f16emb.gguf)
  11. v3_IQ2_S-def    (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-default.gguf)
  12. v3_Q2_K-f16     (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-f16emb.gguf)
  13. v3_Q2_K-def     (results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-default.gguf)

Computes exact Student's t (df=4, t_{0.975,4}=2.7764451051977987) log-ratio 95% CIs and
two-sided p_logratio_two_sided (closed-form CDF for df=4).
Saves raw .json/.err in raw_bench/ and summary in bench_v3_summary.json.
"""

import json
import math
import os
import subprocess
import time
from datetime import datetime, timezone

ROOT = "/home/antigravity/sasori_research"
OUT_DIR = os.path.join(ROOT, "results/v3_0_final/bench_v3")
RAW_DIR = os.path.join(OUT_DIR, "raw_bench")
os.makedirs(RAW_DIR, exist_ok=True)

BIN_V3 = os.path.join(ROOT, "llama_sasori_v3/build/bin/llama-bench")

V3_DIR = os.path.join(ROOT, "sasori_v3_0_15b")
MIX3_DIR = os.path.join(ROOT, "results/v3_0_final/ggufs")
IMAT_DIR = os.path.join(ROOT, "results/imatrix_15b_review/ggufs")

MODELS = [
    ("v3_TCQ64-f16",    BIN_V3, os.path.join(V3_DIR,   "qwen2.5-1.5b-TCQ64-v3-f16emb.gguf")),
    ("v3_TCQ64-cmp",    BIN_V3, os.path.join(V3_DIR,   "qwen2.5-1.5b-TCQ64-v3-compact.gguf")),
    ("v3_TCQ64_3S-f16", BIN_V3, os.path.join(V3_DIR,   "qwen2.5-1.5b-TCQ64_3S-v3-f16emb.gguf")),
    ("v3_mix242-f16",   BIN_V3, os.path.join(MIX3_DIR, "qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf")),
    ("v3_mix242-cmp",   BIN_V3, os.path.join(MIX3_DIR, "qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf")),
    ("v3_mix292-f16",   BIN_V3, os.path.join(MIX3_DIR, "qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf")),
    ("v3_mix292-cmp",   BIN_V3, os.path.join(MIX3_DIR, "qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf")),
    ("v3_IQ2_XXS-f16",  BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-IQ2_XXS-imat32c-f16emb.gguf")),
    ("v3_IQ2_XS-f16",   BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-IQ2_XS-imat32c-f16emb.gguf")),
    ("v3_IQ2_S-f16",    BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-IQ2_S-imat32c-f16emb.gguf")),
    ("v3_IQ2_S-def",    BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-IQ2_S-imat32c-default.gguf")),
    ("v3_Q2_K-f16",     BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-Q2_K-imat32c-f16emb.gguf")),
    ("v3_Q2_K-def",     BIN_V3, os.path.join(IMAT_DIR, "qwen2.5-1.5b-Q2_K-imat32c-default.gguf")),
]

N_ROUNDS = 5
T_CRIT_4 = 2.7764451051977987  # exact t_{0.975, df=4}
METRICS = [
    ("pp64",   64,   0),
    ("pp128",  128,  0),
    ("pp512",  512,  0),
    ("pp1024", 1024, 0),
    ("tg128",  0,    128),
]


def two_sided_p_t4(t_val: float) -> float:
    """Exact closed-form two-sided Student's t p-value for df = 4."""
    t = abs(t_val)
    # CDF(t) for df=4: 0.5 + (t / (2*sqrt(t^2+4))) * (1 + 2/(t^2+4))
    u = t * t + 4.0
    s = math.sqrt(u)
    cdf = 0.5 + (t / (2.0 * s)) * (1.0 + 2.0 / u)
    p = 2.0 * max(0.0, 1.0 - cdf)
    return min(1.0, p)


def mean_sd_ci(vals):
    n = len(vals)
    m = sum(vals) / n
    v = sum((x - m) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(v)
    se = sd / math.sqrt(n)
    return {
        "values": vals,
        "mean": m,
        "sd": sd,
        "se": se,
        "ci95_low": m - T_CRIT_4 * se,
        "ci95_high": m + T_CRIT_4 * se,
    }


def paired_stats(a, b):
    n = len(a)
    assert n == len(b) == N_ROUNDS
    diffs = [x - y for x, y in zip(a, b)]
    md = sum(diffs) / n
    vd = sum((d - md) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(vd)
    se = sd / math.sqrt(n)
    t_diff = (md / se) if se > 0 else (math.copysign(1e9, md) if md != 0 else 0.0)
    p_diff = two_sided_p_t4(t_diff) if se > 0 else (0.0 if md != 0 else 1.0)

    lrs = [math.log(x / y) for x, y in zip(a, b)]
    mlr = sum(lrs) / n
    vlr = sum((l - mlr) ** 2 for l in lrs) / (n - 1)
    selr = math.sqrt(vlr / n)
    t_lr = (mlr / selr) if selr > 0 else (math.copysign(1e9, mlr) if mlr != 0 else 0.0)
    p_lr = two_sided_p_t4(t_lr) if selr > 0 else (0.0 if mlr != 0 else 1.0)

    ma = sum(a) / n
    mb = sum(b) / n
    return {
        "mean_a": ma,
        "mean_b": mb,
        "geo_ratio": math.exp(mlr),
        "mean_ratio": ma / mb,
        "ratio_ci95_low": math.exp(mlr - T_CRIT_4 * selr),
        "ratio_ci95_high": math.exp(mlr + T_CRIT_4 * selr),
        "logratio_mean": mlr,
        "logratio_se": selr,
        "t_logratio": t_lr,
        "p_logratio_two_sided": p_lr,
        "diff_mean": md,
        "diff_sd": sd,
        "p_diff_two_sided": p_diff,
        "df": n - 1,
    }


def load_metrics(path):
    with open(path) as f:
        rows = json.load(f)
    found = {}
    for row in rows:
        for mname, np_val, ng_val in METRICS:
            if row.get("n_prompt") == np_val and row.get("n_gen") == ng_val:
                found[mname] = float(row["avg_ts"])
    if len(found) != len(METRICS):
        raise ValueError(f"Incomplete metrics in {path}: {found}")
    return found


def main():
    for label, bin_p, mod_p in MODELS:
        assert os.path.isfile(bin_p), f"Missing binary: {bin_p}"
        assert os.path.isfile(mod_p), f"Missing model: {mod_p}"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["OMP_WAIT_POLICY"] = "PASSIVE"

    t_start_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_all0 = time.time()
    print(f"=== Sasori v3.0 Uninterrupted 5-Round Interleaved llama-bench ({len(MODELS)} models, {len(MODELS)*N_ROUNDS} runs) ===", flush=True)
    print(f"  started_utc={t_start_utc} OMP_NUM_THREADS={env['OMP_NUM_THREADS']} OMP_WAIT_POLICY={env['OMP_WAIT_POLICY']}", flush=True)

    results = {label: {m[0]: [] for m in METRICS} for label, _, _ in MODELS}
    json_paths = []
    err_paths = []
    for r in range(N_ROUNDS):
        order = MODELS if (r % 2 == 0) else list(reversed(MODELS))
        print(f"\n--- Round {r}/{N_ROUNDS-1} ({'FWD' if r % 2 == 0 else 'REV'}) ---", flush=True)
        for label, bin_p, mod_p in order:
            out_json = os.path.join(RAW_DIR, f"r{r}_{label}.json")
            out_err = os.path.join(RAW_DIR, f"r{r}_{label}.err")
            cmd = [
                bin_p,
                "-m", mod_p,
                "-t", "4",
                "-r", "1",
                "-p", "64,128,512,1024",
                "-n", "128",
                "-o", "json",
            ]
            t0 = time.time()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            dt = time.time() - t0
            with open(out_json, "w") as f:
                f.write(proc.stdout)
            with open(out_err, "w") as f:
                f.write(proc.stderr)
            json_paths.append(out_json)
            err_paths.append(out_err)
            if proc.returncode != 0:
                raise RuntimeError(f"llama-bench failed for {label} r{r}: rc={proc.returncode}\n{proc.stderr[-500:]}")
            found = load_metrics(out_json)
            for mname, _, _ in METRICS:
                results[label][mname].append(found[mname])
            print(
                f"  [r{r}] {label:16s} "
                f"pp64={found['pp64']:6.2f} pp128={found['pp128']:6.2f} "
                f"pp512={found['pp512']:6.2f} pp1024={found['pp1024']:6.2f} "
                f"tg128={found['tg128']:5.2f} ({dt:.1f}s)",
                flush=True,
            )

    t_end_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    elapsed_s = time.time() - t_all0

    mtimes = sorted(os.path.getmtime(p) for p in json_paths)
    mtime_gaps = [mtimes[i + 1] - mtimes[i] for i in range(len(mtimes) - 1)]
    max_mtime_gap_s = max(mtime_gaps) if mtime_gaps else 0.0
    non_empty_errs = [os.path.basename(p) for p in err_paths if os.path.getsize(p) > 0]
    uninterrupted = (len(json_paths) == len(MODELS) * N_ROUNDS) and (max_mtime_gap_s < 120.0) and (len(non_empty_errs) == 0)

    round_drift_r5_vs_r1 = {}
    round_drift_r34_vs_r01 = {}
    for mname, _, _ in METRICS:
        ratios_51 = []
        ratios_3401 = []
        for label, _, _ in MODELS:
            vals = results[label][mname]
            ratios_51.append(vals[4] / vals[0])
            early = 0.5 * (vals[0] + vals[1])
            late = 0.5 * (vals[3] + vals[4])
            ratios_3401.append(late / early)
        round_drift_r5_vs_r1[mname] = {
            "mean_pct_r5_vs_r1": (sum(ratios_51) / len(ratios_51) - 1.0) * 100.0,
            "min_pct": (min(ratios_51) - 1.0) * 100.0,
            "max_pct": (max(ratios_51) - 1.0) * 100.0,
        }
        round_drift_r34_vs_r01[mname] = {
            "mean_pct_r34_vs_r01": (sum(ratios_3401) / len(ratios_3401) - 1.0) * 100.0,
            "min_pct": (min(ratios_3401) - 1.0) * 100.0,
            "max_pct": (max(ratios_3401) - 1.0) * 100.0,
        }

    pairs = [
        # Gate 1
        ("v3_TCQ64-f16",    "v3_IQ2_XXS-f16"),
        ("v3_TCQ64-f16",    "v3_IQ2_XS-f16"),
        # Gate 2
        ("v3_mix242-f16",   "v3_IQ2_S-f16"),
        ("v3_mix242-cmp",   "v3_IQ2_S-def"),
        # Gate 3
        ("v3_mix292-f16",   "v3_Q2_K-f16"),
        ("v3_mix292-cmp",   "v3_Q2_K-def"),
        # Insight
        ("v3_TCQ64_3S-f16", "v3_Q2_K-f16"),
        ("v3_TCQ64-cmp",    "v3_IQ2_S-def"),
    ]

    summary = {
        "started_utc": t_start_utc,
        "finished_utc": t_end_utc,
        "elapsed_s": elapsed_s,
        "uninterrupted": uninterrupted,
        "omp_env": {
            "OMP_NUM_THREADS": env["OMP_NUM_THREADS"],
            "OMP_WAIT_POLICY": env["OMP_WAIT_POLICY"],
        },
        "raw_json_count": len(json_paths),
        "raw_err_count": len(err_paths),
        "non_empty_err_count": len(non_empty_errs),
        "non_empty_errs": non_empty_errs,
        "max_mtime_gap_s": max_mtime_gap_s,
        "round_drift_r5_vs_r1": round_drift_r5_vs_r1,
        "round_drift_r34_vs_r01": round_drift_r34_vs_r01,
        "n_models": len(MODELS),
        "n_rounds": N_ROUNDS,
        "df": N_ROUNDS - 1,
        "t_crit_95": T_CRIT_4,
        "command_template": "<bin> -m <model> -t 4 -r 1 -p 64,128,512,1024 -n 128 -o json",
        "models": {},
        "comparisons": {},
    }
    for label, bin_p, mod_p in MODELS:
        summary["models"][label] = {
            "bin": bin_p,
            "model": mod_p,
            "size_bytes": os.path.getsize(mod_p),
            "metrics": {m[0]: mean_sd_ci(results[label][m[0]]) for m in METRICS},
        }
    for a, b in pairs:
        summary["comparisons"][f"{a}__vs__{b}"] = {
            m[0]: paired_stats(results[a][m[0]], results[b][m[0]]) for m in METRICS
        }

    def gt_p05(d, m, thresh=1.0):
        return bool(d[m]["geo_ratio"] > thresh and d[m]["p_logratio_two_sided"] < 0.05)

    def ge_p05(d, m, thresh=1.0):
        return bool(d[m]["geo_ratio"] >= thresh and d[m]["p_logratio_two_sided"] < 0.05)

    c_g1_xxs = summary["comparisons"]["v3_TCQ64-f16__vs__v3_IQ2_XXS-f16"]
    c_g1_xs  = summary["comparisons"]["v3_TCQ64-f16__vs__v3_IQ2_XS-f16"]
    c_g2_f16 = summary["comparisons"]["v3_mix242-f16__vs__v3_IQ2_S-f16"]
    c_g2_cmp = summary["comparisons"]["v3_mix242-cmp__vs__v3_IQ2_S-def"]
    c_g3_f16 = summary["comparisons"]["v3_mix292-f16__vs__v3_Q2_K-f16"]
    c_g3_cmp = summary["comparisons"]["v3_mix292-cmp__vs__v3_Q2_K-def"]

    summary["speed_gates"] = {
        "gate1_TCQ64_vs_IQ2_XXS": {m: gt_p05(c_g1_xxs, m) for m in ("pp512", "pp1024", "tg128")},
        "gate1_TCQ64_vs_IQ2_XS":  {m: gt_p05(c_g1_xs,  m) for m in ("pp512", "pp1024", "tg128")},
        "gate2_mix242_f16_vs_IQ2_S_f16": {m: gt_p05(c_g2_f16, m) for m in ("pp512", "pp1024", "tg128")},
        "gate2_mix242_cmp_vs_IQ2_S_def": {m: gt_p05(c_g2_cmp, m) for m in ("pp512", "pp1024", "tg128")},
        "gate3_mix292_f16_vs_Q2_K_f16": {
            "pp512_gt_1_p05": gt_p05(c_g3_f16, "pp512"),
            "pp1024_gt_1_p05": gt_p05(c_g3_f16, "pp1024"),
            "tg128_ge_095": bool(c_g3_f16["tg128"]["geo_ratio"] >= 0.95),
            "tg128_ge_100_p05_stretch": ge_p05(c_g3_f16, "tg128", 1.00),
        },
        "gate3_mix292_cmp_vs_Q2_K_def": {
            "pp512_gt_1_p05": gt_p05(c_g3_cmp, "pp512"),
            "pp1024_gt_1_p05": gt_p05(c_g3_cmp, "pp1024"),
            "tg128_ge_095": bool(c_g3_cmp["tg128"]["geo_ratio"] >= 0.95),
            "tg128_ge_100_p05_stretch": ge_p05(c_g3_cmp, "tg128", 1.00),
        },
    }

    out_path = os.path.join(OUT_DIR, "bench_v3_summary.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path} in {elapsed_s:.1f}s ({elapsed_s/60:.2f} min)", flush=True)
    print(f"uninterrupted={uninterrupted} max_mtime_gap_s={max_mtime_gap_s:.2f} non_empty_errs={len(non_empty_errs)}", flush=True)
    print(f"Round drift (r5 vs r1): {json.dumps(round_drift_r5_vs_r1, indent=2)}", flush=True)
    print(f"Round drift (r3-r4 vs r0-r1): {json.dumps(round_drift_r34_vs_r01, indent=2)}", flush=True)
    print(f"Speed Gates: {json.dumps(summary['speed_gates'], indent=2)}", flush=True)


if __name__ == "__main__":
    main()
