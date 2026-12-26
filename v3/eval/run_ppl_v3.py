#!/usr/bin/env python3
"""
Sasori v3.0 (Phase 16) Stage 16-2B — Blind PPL Evaluation (54 new runs).

STRICT BLINDNESS:
  NEVER opens, reads, prints, or inspects any blind/historical corpus text file.
  Corpus paths are passed ONLY as `-f <path>` arguments to `llama-perplexity`.

Runs:
  - 3 NEW unseen blind corpora (code_java_32c, billsum_legal_32c, cnn_dm_news_32c)
    x 13 models = 39 runs
  - 3 Phase 14 continuity corpora (arxiv_stem_32c, code_clean_32c, cc_news_32c)
    x 5 v3 models = 15 runs (baselines cross-referenced read-only from ppl_v24_summary.json)
Total = 54 runs.
"""

import datetime
import json
import os
import re
import subprocess
import time

ROOT = "/home/antigravity/sasori_research"
V3_OUT = os.path.join(ROOT, "results/v3_0_final")
PPL_BIN = os.path.join(ROOT, "llama_sasori_v3/build/bin/llama-perplexity")
PPL_DIR = os.path.join(V3_OUT, "logs_ppl")
PPL_SUMMARY_JSON = os.path.join(V3_OUT, "ppl_v3_summary.json")
V24_SUMMARY_JSON = os.path.join(ROOT, "results/v2_4_final/ppl_v24_summary.json")

# 13 models (label, relative path under ROOT, is_v3_core5, is_v3, v24_ref_key)
MODELS = [
    ("F16",               "sasori_v2_1_15b/qwen2.5-1.5b-f16.gguf",                                       False, False, "f16"),
    ("IQ2_XXS-f16",       "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_XXS-imat32c-f16emb.gguf",   False, False, "IQ2_XXS-imat-f16emb"),
    ("IQ2_XS-f16",        "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_XS-imat32c-f16emb.gguf",    False, False, "IQ2_XS-imat-f16emb"),
    ("IQ2_S-f16",         "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-f16emb.gguf",     False, False, "IQ2_S-imat-f16emb"),
    ("IQ2_S-def",         "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-default.gguf",    False, False, "IQ2_S-imat-default"),
    ("Q2_K-f16",          "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-f16emb.gguf",      False, False, "Q2_K-imat-f16emb"),
    ("Q2_K-def",          "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-default.gguf",     False, False, "Q2_K-imat-default"),
    ("TCQ64-v3-f16",      "sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-f16emb.gguf",                           True,  True,  None),
    ("TCQ64-v3-cold-f16", "sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-cold-f16emb.gguf",                      False, True,  None),
    ("mix242-v3-f16",     "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf",           True,  True,  None),
    ("mix242-v3-cmp",     "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf",          True,  True,  None),
    ("mix292-v3-f16",     "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf",           True,  True,  None),
    ("mix292-v3-cmp",     "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf",          True,  True,  None),
]

PRIMARY_CORPORA = [
    ("code_java_32c",     os.path.join(ROOT, "results/v3_0_final/code_java_blind.txt"),     32, "blind_primary"),
    ("billsum_legal_32c", os.path.join(ROOT, "results/v3_0_final/billsum_legal_blind.txt"), 32, "blind_primary"),
    ("cnn_dm_news_32c",   os.path.join(ROOT, "results/v3_0_final/cnn_dm_news_blind.txt"),   32, "blind_primary"),
]

CONTINUITY_CORPORA = [
    ("arxiv_stem_32c", os.path.join(ROOT, "results/v2_4_final/arxiv_stem_blind.txt"), 32, "continuity_phase14_non_unseen"),
    ("code_clean_32c", os.path.join(ROOT, "results/v2_4_final/code_clean_blind.txt"), 32, "continuity_phase14_non_unseen"),
    ("cc_news_32c",    os.path.join(ROOT, "results/v2_4_final/cc_news_blind.txt"),    32, "continuity_phase14_non_unseen"),
]

V24_REF_MODELS = [
    "TCQ64-v24-f16emb",
    "TCQ64-v24-cold-f16emb",
    "TCQ64-v24-mix242-f16emb",
    "TCQ64-v24-mix242-compact",
    "TCQ64-v24-mix292-f16emb",
    "TCQ64-v24-mix292-compact",
]

RE_PPL = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9.]+)\s*\+/-\s*([0-9.]+)")
RE_C1 = re.compile(r"\[1\]\s*([0-9.]+)")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ppl_log_name(label: str, corpus_key: str) -> str:
    return f"ppl_{label}_{corpus_key}.log"


def parse_ppl_log(path: str):
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = RE_PPL.search(text)
    if not m:
        return None
    mc1 = RE_C1.search(text)
    return {
        "ppl": float(m.group(1)),
        "se": float(m.group(2)),
        "chunk1_ppl": float(mc1.group(1)) if mc1 else None,
    }


def run_ppl_one(label: str, mpath: str, corpus_key: str, cpath: str, chunks: int, status: str, env: dict):
    log_path = os.path.join(PPL_DIR, ppl_log_name(label, corpus_key))
    cached = parse_ppl_log(log_path)
    if cached is not None:
        print(f"  [CACHE] {label:18s} | {corpus_key:17s} | PPL={cached['ppl']:.4f} +/- {cached['se']:.5f}", flush=True)
        return {
            **cached,
            "chunks": chunks,
            "status": status,
            "log": log_path,
            "cached": True,
        }

    cmd = [
        PPL_BIN,
        "-m", mpath,
        "-f", cpath,
        "-c", "512",
        "--chunks", str(chunks),
        "-t", "4",
    ]
    print(f"  [RUN  ] {label:18s} | {corpus_key:17s} | chunks={chunks} ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    dt = time.perf_counter() - t0
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-perplexity failed rc={proc.returncode} for {label} on {corpus_key}; see {log_path}")
    parsed = parse_ppl_log(log_path)
    if parsed is None:
        raise RuntimeError(f"Could not parse final PPL from {log_path}")
    print(
        f"  [DONE ] {label:18s} | {corpus_key:17s} | PPL={parsed['ppl']:.4f} +/- {parsed['se']:.5f} | {dt:.1f}s",
        flush=True,
    )
    return {
        **parsed,
        "chunks": chunks,
        "status": status,
        "log": log_path,
        "elapsed_s": round(dt, 2),
        "cached": False,
    }


def main():
    os.makedirs(PPL_DIR, exist_ok=True)
    assert os.path.isfile(PPL_BIN) and os.access(PPL_BIN, os.X_OK), f"Missing binary: {PPL_BIN}"
    for lbl, rel, _, _, _ in MODELS:
        p = os.path.join(ROOT, rel)
        assert os.path.isfile(p), f"Missing model {lbl}: {p}"
    for _, cpath, _, _ in PRIMARY_CORPORA + CONTINUITY_CORPORA:
        assert os.path.isfile(cpath), f"Missing corpus: {cpath}"

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["OMP_WAIT_POLICY"] = "PASSIVE"

    with open(V24_SUMMARY_JSON, "r", encoding="utf-8") as f:
        v24_sum = json.load(f)

    started_utc = utc_now()
    t0 = time.perf_counter()
    print(f"=== Sasori v3.0 Blind PPL Evaluation (39 primary + 15 continuity = 54 runs) ===", flush=True)
    print(f"  started_utc={started_utc} OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE", flush=True)
    print(f"  ppl_bin={PPL_BIN}", flush=True)

    models_data = {}

    print("\n=== PHASE 1: Primary 3 NEW Unseen Blind Corpora (13 x 3 = 39 runs) ===", flush=True)
    for lbl, rel, is_v3_core5, is_v3, v24_ref_key in MODELS:
        mpath = os.path.join(ROOT, rel)
        models_data[lbl] = {
            "path": mpath,
            "file_bytes": os.path.getsize(mpath),
            "is_v3": is_v3,
            "is_v3_core5": is_v3_core5,
        }
        for ck, cpath, chunks, status in PRIMARY_CORPORA:
            models_data[lbl][ck] = run_ppl_one(lbl, mpath, ck, cpath, chunks, status, env)

    print("\n=== PHASE 2: Phase 14 Continuity Corpora (5 v3 x 3 = 15 runs + baselines merged read-only) ===", flush=True)
    for lbl, rel, is_v3_core5, is_v3, v24_ref_key in MODELS:
        mpath = os.path.join(ROOT, rel)
        if is_v3_core5:
            for ck, cpath, chunks, status in CONTINUITY_CORPORA:
                models_data[lbl][ck] = run_ppl_one(lbl, mpath, ck, cpath, chunks, status, env)
        elif v24_ref_key is not None:
            v24_entry = v24_sum["models"][v24_ref_key]
            for ck, _, chunks, status in CONTINUITY_CORPORA:
                src = v24_entry[ck]
                models_data[lbl][ck] = {
                    "ppl": src["ppl"],
                    "se": src["se"],
                    "chunk1_ppl": src.get("chunk1_ppl"),
                    "chunks": src.get("chunks", chunks),
                    "status": status,
                    "provenance": src.get("log") or V24_SUMMARY_JSON,
                    "merged_from": f"{V24_SUMMARY_JSON}#models.{v24_ref_key}.{ck}",
                }
            print(f"  [MERGE] {lbl:18s} | cross-referenced 3 Phase 14 continuity corpora from ppl_v24_summary.json", flush=True)

    # Also attach read-only v2.4 Phase 14 continuity references for side-by-side insight
    v24_continuity_ref = {}
    for rk in V24_REF_MODELS:
        if rk in v24_sum["models"]:
            v24_continuity_ref[rk] = {
                "file_bytes": v24_sum["models"][rk]["file_bytes"],
                **{
                    ck: {
                        "ppl": v24_sum["models"][rk][ck]["ppl"],
                        "se": v24_sum["models"][rk][ck]["se"],
                        "merged_from": f"{V24_SUMMARY_JSON}#models.{rk}.{ck}",
                    }
                    for ck, _, _, _ in CONTINUITY_CORPORA
                },
            }

    # Programmatic PPL comparisons for Gate 1, 2, 3 (primary blind 3 corpora)
    blind_keys = [c[0] for c in PRIMARY_CORPORA]
    cont_keys = [c[0] for c in CONTINUITY_CORPORA]

    def ppl_cmp(cand: str, ref: str, keys=blind_keys):
        per_c = {}
        for ck in keys:
            pc = models_data[cand][ck]["ppl"]
            pr = models_data[ref][ck]["ppl"]
            per_c[ck] = {
                "cand": pc,
                "ref": pr,
                "delta": round(pc - pr, 6),
                "pct": round(100.0 * (pc - pr) / pr, 4),
                "cand_beats_ref": (pc < pr),
            }
        return {
            "cand": cand,
            "ref": ref,
            "cand_bytes": models_data[cand]["file_bytes"],
            "ref_bytes": models_data[ref]["file_bytes"],
            "bytes_le_ref": (models_data[cand]["file_bytes"] <= models_data[ref]["file_bytes"]),
            "all_better": all(v["cand_beats_ref"] for v in per_c.values()),
            "per_corpus": per_c,
        }

    comparisons = {
        "gate1_TCQ64-v3-f16_vs_IQ2_XXS-f16": ppl_cmp("TCQ64-v3-f16", "IQ2_XXS-f16"),
        "gate1_TCQ64-v3-f16_vs_IQ2_XS-f16":  ppl_cmp("TCQ64-v3-f16", "IQ2_XS-f16"),
        "supp_TCQ64-v3-cold-f16_vs_IQ2_XXS-f16": ppl_cmp("TCQ64-v3-cold-f16", "IQ2_XXS-f16"),
        "supp_TCQ64-v3-cold-f16_vs_IQ2_XS-f16":  ppl_cmp("TCQ64-v3-cold-f16", "IQ2_XS-f16"),
        "supp_TCQ64-v3-cold-f16_vs_TCQ64-v3-f16": ppl_cmp("TCQ64-v3-cold-f16", "TCQ64-v3-f16"),
        "gate2_mix242-v3-f16_vs_IQ2_S-f16":  ppl_cmp("mix242-v3-f16", "IQ2_S-f16"),
        "gate2_mix242-v3-cmp_vs_IQ2_S-def":  ppl_cmp("mix242-v3-cmp", "IQ2_S-def"),
        "gate3_mix292-v3-f16_vs_Q2_K-f16":   ppl_cmp("mix292-v3-f16", "Q2_K-f16"),
        "gate3_mix292-v3-cmp_vs_Q2_K-def":   ppl_cmp("mix292-v3-cmp", "Q2_K-def"),
    }

    # Continuity deltas (v3 vs baseline on Phase 14 corpora)
    continuity_vs_baselines = {
        "TCQ64-v3-f16_vs_IQ2_XXS-f16": ppl_cmp("TCQ64-v3-f16", "IQ2_XXS-f16", cont_keys),
        "TCQ64-v3-f16_vs_IQ2_XS-f16":  ppl_cmp("TCQ64-v3-f16", "IQ2_XS-f16",  cont_keys),
        "mix242-v3-f16_vs_IQ2_S-f16":  ppl_cmp("mix242-v3-f16", "IQ2_S-f16",  cont_keys),
        "mix242-v3-cmp_vs_IQ2_S-def":  ppl_cmp("mix242-v3-cmp", "IQ2_S-def",  cont_keys),
        "mix292-v3-f16_vs_Q2_K-f16":   ppl_cmp("mix292-v3-f16", "Q2_K-f16",   cont_keys),
        "mix292-v3-cmp_vs_Q2_K-def":   ppl_cmp("mix292-v3-cmp", "Q2_K-def",   cont_keys),
    }

    summary = {
        "started_utc": started_utc,
        "finished_utc": utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "omp_env": {"OMP_NUM_THREADS": "4", "OMP_WAIT_POLICY": "PASSIVE"},
        "ppl_bin": PPL_BIN,
        "command_template": f"{PPL_BIN} -m <model> -f <corpus> -c 512 --chunks 32 -t 4",
        "n_new_evals_expected": 54,
        "model_order": [m[0] for m in MODELS],
        "primary_corpora": {ck: {"path": cp, "chunks": ch, "status": st} for ck, cp, ch, st in PRIMARY_CORPORA},
        "continuity_corpora": {ck: {"path": cp, "chunks": ch, "status": st} for ck, cp, ch, st in CONTINUITY_CORPORA},
        "models": models_data,
        "v24_continuity_ref": v24_continuity_ref,
        "comparisons_primary_blind": comparisons,
        "comparisons_continuity_phase14": continuity_vs_baselines,
    }

    with open(PPL_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved {PPL_SUMMARY_JSON} in {summary['elapsed_s']:.1f}s ({summary['elapsed_s']/60:.2f} min)", flush=True)
    for k, v in comparisons.items():
        s = ", ".join(f"{ck}={dv['cand']:.4f} vs {dv['ref']:.4f} ({dv['delta']:+.4f})" for ck, dv in v["per_corpus"].items())
        print(f"  {k}: bytes_le={v['bytes_le_ref']} all_better={v['all_better']} | {s}", flush=True)


if __name__ == "__main__":
    main()
