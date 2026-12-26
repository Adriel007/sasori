#!/usr/bin/env python3
"""
Sasori v3.0 (Phase 16) Gate 6 Addendum — 30 Brand-New Unseen Prompts (-n 128).

Mirrors results/v3_0_final/run_coherence_v3.py exactly (same CLI flags, same
parse_cli_output, score_output, ngram_rep_rate, summarize_model_rp), changing
ONLY -n 32 -> -n 128, using locked coherence_prompts_30_v2.json, and running
all 10 models (5 baselines + 5 Sasori v3.0) x 30 prompts x 2 rp = 600 runs.
"""

import datetime
import json
import os
import re
import subprocess
import time

ROOT = "/home/antigravity/sasori_research"
ADD_OUT = os.path.join(ROOT, "results/v3_0_gate6_addendum")
CLI_BIN = os.path.join(ROOT, "llama_sasori_v3/build/bin/llama-cli")
COH_DIR = os.path.join(ADD_OUT, "logs_coherence_v2")

PROMPTS_JSON = os.path.join(ADD_OUT, "coherence_prompts_30_v2.json")
COH_SUMMARY_JSON = os.path.join(ADD_OUT, "coherence_v3_addendum_summary.json")

MODELS = [
    # Baselines (5)
    ("F16",           os.path.join(ROOT, "sasori_v2_1_15b/qwen2.5-1.5b-f16.gguf")),
    ("IQ2_S-f16",     os.path.join(ROOT, "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-f16emb.gguf")),
    ("IQ2_S-def",     os.path.join(ROOT, "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-IQ2_S-imat32c-default.gguf")),
    ("Q2_K-f16",      os.path.join(ROOT, "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-f16emb.gguf")),
    ("Q2_K-def",      os.path.join(ROOT, "results/imatrix_15b_review/ggufs/qwen2.5-1.5b-Q2_K-imat32c-default.gguf")),
    # Sasori v3.0 (5)
    ("TCQ64-v3-f16",  os.path.join(ROOT, "sasori_v3_0_15b/qwen2.5-1.5b-TCQ64-v3-f16emb.gguf")),
    ("mix242-v3-f16", os.path.join(ROOT, "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-f16emb.gguf")),
    ("mix242-v3-cmp", os.path.join(ROOT, "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix242-compact.gguf")),
    ("mix292-v3-f16", os.path.join(ROOT, "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-f16emb.gguf")),
    ("mix292-v3-cmp", os.path.join(ROOT, "results/v3_0_final/ggufs/qwen2.5-1.5b-TCQ64-v3-mix292-compact.gguf")),
]

RPS = [1.0, 1.1]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SPEED_RE = re.compile(r"\[\s*Prompt:\s*([0-9.]+)\s*t/s\s*\|\s*Generation:\s*([0-9.]+)\s*t/s\s*\]")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_cli_output(stdout_text: str, prompt_text: str):
    text = ANSI_RE.sub("", stdout_text).replace("\r\n", "\n").replace("\r", "\n")
    marker = f"> {prompt_text}"
    idx = text.find(marker)
    if idx != -1:
        after = text[idx + len(marker):]
        if after.startswith("\n"):
            after = after[1:]
    else:
        m_last = text.rfind(prompt_text.splitlines()[-1])
        if m_last != -1:
            after = text[m_last + len(prompt_text.splitlines()[-1]):]
            if after.startswith("\n"):
                after = after[1:]
        else:
            after = text

    sm = SPEED_RE.search(after)
    prompt_ts = float(sm.group(1)) if sm else None
    gen_ts = float(sm.group(2)) if sm else None
    if sm:
        after = after[:sm.start()]
    elif "\nExiting..." in after:
        after = after[:after.find("\nExiting...")]
    return after.rstrip("\n"), prompt_ts, gen_ts


def ngram_rep_rate(text: str, n: int = 4, word_only: bool = False) -> float:
    toks = re.findall(r"\w+", text.lower()) if word_only else text.lower().split()
    if len(toks) < n:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - (len(set(grams)) / len(grams))


def score_output(output: str, item: dict):
    exp_re = item["expected_regex"]
    forb_re = item.get("forbidden_regex")
    exp_ok = re.search(exp_re, output, re.IGNORECASE) is not None
    forb_hit = (re.search(forb_re, output, re.IGNORECASE) is not None) if forb_re else False
    passed = exp_ok and (not forb_hit)
    return {
        "passed": passed,
        "expected_matched": exp_ok,
        "forbidden_hit": forb_hit,
        "rep4_word": ngram_rep_rate(output, n=4, word_only=True),
        "rep4_ws": ngram_rep_rate(output, n=4, word_only=False),
    }


def summarize_model_rp(items_res: list):
    total = len(items_res)
    n_pass = sum(1 for x in items_res if x["passed"])
    cats = {}
    for cat in ("factual", "arithmetic", "code"):
        sub = [x for x in items_res if x["category"] == cat]
        cats[cat] = {
            "passed": sum(1 for x in sub if x["passed"]),
            "total": len(sub),
            "mean_rep4_word": sum(x["rep4_word"] for x in sub) / max(len(sub), 1),
            "mean_rep4_ws": sum(x["rep4_ws"] for x in sub) / max(len(sub), 1),
        }
    f11 = next((x for x in items_res if x["id"] == "F11"), None)
    a11 = next((x for x in items_res if x["id"] == "A11"), None)
    return {
        "passed": n_pass,
        "total": total,
        "accuracy": n_pass / max(total, 1),
        "mean_rep4_word": sum(x["rep4_word"] for x in items_res) / max(total, 1),
        "mean_rep4_ws": sum(x["rep4_ws"] for x in items_res) / max(total, 1),
        "categories": cats,
        "F11": {
            "passed": f11["passed"],
            "rep4_word": f11["rep4_word"],
            "rep4_ws": f11["rep4_ws"],
            "output": f11["output"],
        } if f11 else None,
        "A11": {
            "passed": a11["passed"],
            "expected_matched": a11["expected_matched"],
            "forbidden_hit": a11["forbidden_hit"],
            "output": a11["output"],
        } if a11 else None,
    }


def main():
    assert os.path.isfile(CLI_BIN) and os.access(CLI_BIN, os.X_OK), f"Missing binary: {CLI_BIN}"
    for lbl, mpath in MODELS:
        assert os.path.isfile(mpath), f"Missing model {lbl}: {mpath}"
    os.makedirs(COH_DIR, exist_ok=True)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "4"
    env["OMP_WAIT_POLICY"] = "PASSIVE"

    with open(PROMPTS_JSON, "r", encoding="utf-8") as f:
        pdata = json.load(f)
    prompts = pdata["prompts"]
    assert len(prompts) == 30

    data = {
        "started_utc": utc_now(),
        "cli_bin": CLI_BIN,
        "prompts_file": PROMPTS_JSON,
        "schema_version": pdata["schema_version"],
        "n_predict": 128,
        "omp_env": {"OMP_NUM_THREADS": "4", "OMP_WAIT_POLICY": "PASSIVE"},
        "command_template": (
            f"{CLI_BIN} -m <model> --jinja --chat-template \"{{{{ messages[0]['content'] }}}}\" "
            "--single-turn --temp 0 --repeat-penalty <rp> -n 128 -t 4 --no-display-prompt -p <prompt>"
        ),
        "repeat_penalties": RPS,
        "models": {},
    }

    # Resume cache
    if os.path.isfile(COH_SUMMARY_JSON):
        try:
            with open(COH_SUMMARY_JSON, "r", encoding="utf-8") as f:
                old = json.load(f)
            if isinstance(old.get("models"), dict):
                data["models"] = old["models"]
                print(f"[COH-V2] Resuming from {COH_SUMMARY_JSON}", flush=True)
        except Exception:
            pass

    t0 = time.perf_counter()
    print("=== Sasori v3.0 Gate 6 Addendum 30-Prompt Coherence (10 models x 2 rp = 20 batches, 600 prompts, -n 128) ===", flush=True)
    for lbl, mpath in MODELS:
        data["models"].setdefault(lbl, {
            "path": mpath,
            "file_bytes": os.path.getsize(mpath),
            "source": CLI_BIN,
            "runs": {},
        })
        data["models"][lbl]["path"] = mpath
        data["models"][lbl]["file_bytes"] = os.path.getsize(mpath)
        data["models"][lbl]["source"] = CLI_BIN

        for rp in RPS:
            rp_key = f"rp_{rp:.1f}"
            raw_log_path = os.path.join(COH_DIR, f"coh_v2_{lbl}_rp{rp:.1f}.log")
            existing = data["models"][lbl]["runs"].get(rp_key, {})
            existing_by_id = {x["id"]: x for x in existing.get("prompts", [])} if isinstance(existing, dict) else {}

            all_cached = (
                len(existing_by_id) == 30
                and all(existing_by_id.get(it["id"], {}).get("rc") == 0 for it in prompts)
                and os.path.isfile(raw_log_path)
            )
            if all_cached:
                summ = existing["summary"]
                print(
                    f"  [COH-V2 CACHE] {lbl:14s} {rp_key} "
                    f"acc={summ['passed']:2d}/30 "
                    f"(F={summ['categories']['factual']['passed']:2d}/10, "
                    f"A={summ['categories']['arithmetic']['passed']:2d}/10, "
                    f"C={summ['categories']['code']['passed']:2d}/10) "
                    f"rep4w={summ['mean_rep4_word']:.4f} rep4s={summ['mean_rep4_ws']:.4f} "
                    f"F11={summ['F11']['passed']} A11={summ['A11']['passed']}",
                    flush=True,
                )
                continue

            items_out = []
            raw_chunks = []
            t_mr0 = time.perf_counter()
            for item in prompts:
                pid = item["id"]
                if pid in existing_by_id and existing_by_id[pid].get("rc") == 0 and os.path.isfile(raw_log_path):
                    items_out.append(existing_by_id[pid])
                    continue
                cmd = [
                    CLI_BIN,
                    "-m", mpath,
                    "--jinja",
                    "--chat-template", "{{ messages[0]['content'] }}",
                    "--single-turn",
                    "--temp", "0",
                    "--repeat-penalty", f"{rp:.1f}",
                    "-n", "128",
                    "-t", "4",
                    "--no-display-prompt",
                    "-p", item["prompt"],
                ]
                tp0 = time.perf_counter()
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=300)
                dt = time.perf_counter() - tp0
                gen, pts, gts = parse_cli_output(proc.stdout, item["prompt"])
                sc = score_output(gen, item)
                rec = {
                    "id": pid,
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "rc": proc.returncode,
                    "output": gen,
                    "prompt_ts": pts,
                    "gen_ts": gts,
                    "elapsed_s": round(dt, 3),
                    **sc,
                }
                items_out.append(rec)
                raw_chunks.append(
                    f"=== {pid} ({item['category']}) rc={proc.returncode} elapsed={dt:.3f}s "
                    f"passed={sc['passed']} exp={sc['expected_matched']} forb={sc['forbidden_hit']} "
                    f"rep4w={sc['rep4_word']:.4f} rep4s={sc['rep4_ws']:.4f} ===\n"
                    f"PROMPT: {item['prompt']}\n"
                    f"--- PARSED OUTPUT ---\n{gen}\n"
                    f"--- RAW STDOUT ---\n{ANSI_RE.sub('', proc.stdout)}\n"
                )
                if proc.stderr.strip():
                    raw_chunks[-1] += f"--- RAW STDERR ---\n{ANSI_RE.sub('', proc.stderr)}\n"
                if proc.returncode != 0:
                    print(f"  [COH-V2 WARN ] rc={proc.returncode} {lbl} {rp_key} {pid}", flush=True)

            if raw_chunks:
                mode = "w" if len(raw_chunks) == 30 or not os.path.isfile(raw_log_path) else "a"
                with open(raw_log_path, mode, encoding="utf-8") as lf:
                    lf.write("\n".join(raw_chunks))

            summ = summarize_model_rp(items_out)
            data["models"][lbl]["runs"][rp_key] = {
                "summary": summ,
                "raw_log": raw_log_path,
                "prompts": items_out,
                "elapsed_s": round(time.perf_counter() - t_mr0, 2),
            }
            with open(COH_SUMMARY_JSON, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            print(
                f"  [COH-V2 DONE ] {lbl:14s} {rp_key} "
                f"acc={summ['passed']:2d}/30 "
                f"(F={summ['categories']['factual']['passed']:2d}/10, "
                f"A={summ['categories']['arithmetic']['passed']:2d}/10, "
                f"C={summ['categories']['code']['passed']:2d}/10) "
                f"rep4w={summ['mean_rep4_word']:.4f} rep4s={summ['mean_rep4_ws']:.4f} "
                f"F11={summ['F11']['passed']} A11={summ['A11']['passed']} "
                f"({time.perf_counter()-t_mr0:.1f}s)",
                flush=True,
            )

    # Gate 6-v2 evaluation per PREREGISTRATION_V3_0_GATE6_ADDENDUM.md
    # mix242-v3-cmp passes A11 under both rp=1.0 & rp=1.1 AND all 4 v3 mixes match or beat byte-matched baseline accuracy (8/8 pairs)
    g6_pairs = [
        ("mix242-v3-f16", "IQ2_S-f16"),
        ("mix242-v3-cmp", "IQ2_S-def"),
        ("mix292-v3-f16", "Q2_K-f16"),
        ("mix292-v3-cmp", "Q2_K-def"),
    ]
    g6_by_rp = {}
    for rp in RPS:
        rk = f"rp_{rp:.1f}"
        f16_s = data["models"]["F16"]["runs"][rk]["summary"]
        m242c_s = data["models"]["mix242-v3-cmp"]["runs"][rk]["summary"]
        a11_ok = bool(m242c_s["A11"]["passed"])
        pair_checks = {}
        for cand, ref in g6_pairs:
            cs = data["models"][cand]["runs"][rk]["summary"]
            rs = data["models"][ref]["runs"][rk]["summary"]
            acc_ok = cs["passed"] >= rs["passed"]
            pair_checks[f"{cand}__vs__{ref}"] = {
                "cand_passed": cs["passed"],
                "ref_passed": rs["passed"],
                "f16_passed": f16_s["passed"],
                "acc_ge_ref": acc_ok,
                "cand_rep4_word": cs["mean_rep4_word"],
                "ref_rep4_word": rs["mean_rep4_word"],
                "f16_rep4_word": f16_s["mean_rep4_word"],
                "cand_rep4_ws": cs["mean_rep4_ws"],
                "ref_rep4_ws": rs["mean_rep4_ws"],
                "f16_rep4_ws": f16_s["mean_rep4_ws"],
                "cand_A11_passed": bool(cs["A11"]["passed"]),
                "ref_A11_passed": bool(rs["A11"]["passed"]),
            }
        g6_by_rp[rk] = {
            "mix242_cmp_A11_passed": a11_ok,
            "mix242_cmp_A11": m242c_s["A11"],
            "pair_checks": pair_checks,
            "pass_gate6_v2": a11_ok and all(v["acc_ge_ref"] for v in pair_checks.values()),
        }

    gate6_v2_pass = all(v["pass_gate6_v2"] for v in g6_by_rp.values())
    data["gate6_v2"] = {
        "pass": gate6_v2_pass,
        "verdict": "PASS" if gate6_v2_pass else "FAIL",
        "by_rp": g6_by_rp,
    }
    data["finished_utc"] = utc_now()
    data["new_runs_elapsed_s"] = round(time.perf_counter() - t0, 2)
    with open(COH_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved {COH_SUMMARY_JSON} in {data['new_runs_elapsed_s']:.1f}s", flush=True)
    print(f"Gate 6-v2 VERDICT={data['gate6_v2']['verdict']} (PASS={data['gate6_v2']['pass']})", flush=True)


if __name__ == "__main__":
    main()
