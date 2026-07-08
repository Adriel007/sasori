
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from math import erf, sqrt

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

_TASK_FIELDS = {
    "math": ("sqnr_math",),
    "knowledge": ("sqnr_know", "sqnr_knowledge"),
    "code": ("sqnr_code",),
}

_erf_vec = np.vectorize(erf)

def _Phi(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1.0 + _erf_vec(np.asarray(x, dtype=float) / sqrt(2.0)))

def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: invalid JSON ({e})") from e
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows

def _late_scalar(val, late_frac: float) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    arr = list(val)
    if not arr:
        raise ValueError("empty SQNR layer array")
    start = int((1.0 - late_frac) * len(arr))
    late = arr[start:] or arr[-1:]
    return float(sum(late) / len(late))

def _sqnr_field(rec: dict, task: str):
    for name in _TASK_FIELDS[task]:
        if name in rec:
            return rec[name]
    return None

def _retention_value(rec: dict, metric: str | None) -> float:
    if "value" in rec:
        return float(rec["value"])
    if "metrics" in rec:
        m = rec["metrics"]
        if isinstance(m, (int, float)):
            return float(m)
        if isinstance(m, dict):
            if metric and metric in m:
                return float(m[metric])
            return float(sum(m.values()) / len(m))
    raise ValueError(f"retention record lacks 'value'/'metrics': {rec}")

def _collect(sqnr_rows, ret_rows, task: str, late_frac: float, metric: str | None):
    
    by_model: dict[str, dict[int, float]] = {}
    for rec in sqnr_rows:
        field = _sqnr_field(rec, task)
        if field is None:
            continue
        model = str(rec["model"])
        K = int(rec["K"])
        by_model.setdefault(model, {})[K] = _late_scalar(field, late_frac)

    lines: dict[str, tuple[float, float]] = {}  
    for model, ks in by_model.items():
        if 2 in ks and 3 in ks:
            gamma = ks[3] - ks[2]
            a = ks[2] - 2.0 * gamma
            lines[model] = (a, gamma)

    points = []
    skipped = 0
    for rec in ret_rows:
        if str(rec.get("task")) != task:
            continue
        model = str(rec["model"])
        if model not in lines:
            skipped += 1
            continue
        a, gamma = lines[model]
        K = int(rec["K"])
        R = _retention_value(rec, metric)
        points.append((a, gamma, float(K), R))
    return points, lines, skipped

def _fit(points, theta_grid, sigma_grid, rinf_grid):
    a = np.array([p[0] for p in points], dtype=float)
    g = np.array([p[1] for p in points], dtype=float)
    K = np.array([p[2] for p in points], dtype=float)
    R = np.array([p[3] for p in points], dtype=float)
    best = None
    for r_inf in rinf_grid:
        for theta in theta_grid:
            for sigma in sigma_grid:
                pred = r_inf * _Phi((a + g * K - theta) / sigma)
                sse = float(np.sum((pred - R) ** 2))
                if best is None or sse < best["sse"]:
                    best = {"sse": sse, "theta_db": float(theta),
                            "sigma_db": float(sigma), "r_inf": float(r_inf)}
    best["rmse"] = math.sqrt(best["sse"] / max(len(points), 1))
    return best

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sqnr", required=True, help="JSONL: model,K,sqnr_<task>:[per-layer]|scalar")
    ap.add_argument("--retention", required=True, help="JSONL: model,task,K,value|metrics")
    ap.add_argument("-o", "--out", default=None,
                    help="output calibration JSON (default: src/sasori/k_predictor_calib.json)")
    ap.add_argument("--tasks", default="math,knowledge,code", help="comma-separated tasks to fit")
    ap.add_argument("--late-frac", type=float, default=0.25,
                    help="fraction of last layers averaged for the late SQNR scalar (default 0.25)")
    ap.add_argument("--metric", default=None, help="if retention uses a 'metrics' dict, which key")
    ap.add_argument("--theta-range", default="-10,30,0.5", help="min,max,step for theta_db grid")
    ap.add_argument("--sigma-range", default="0.5,15,0.5", help="min,max,step for sigma_db grid")
    ap.add_argument("--rinf-grid", default="1.0,0.98,0.96,0.94,0.92,0.90",
                    help="comma-separated r_inf candidates")
    a = ap.parse_args(argv)

    out = a.out or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "sasori", "k_predictor_calib.json")
    sqnr_rows = _read_jsonl(a.sqnr)
    ret_rows = _read_jsonl(a.retention)

    def _lin(spec):
        lo, hi, step = (float(x) for x in spec.split(","))
        n = int(round((hi - lo) / step)) + 1
        return [lo + i * step for i in range(n)]

    theta_grid = _lin(a.theta_range)
    sigma_grid = [s for s in _lin(a.sigma_range) if s > 0]
    rinf_grid = [float(x) for x in a.rinf_grid.split(",")]

    tasks = [t.strip() for t in a.tasks.split(",") if t.strip()]
    calib = {
        "_status": (f"Calibrated by scripts/calibrate_k_predictor.py from sqnr={os.path.basename(a.sqnr)} "
                    f"retention={os.path.basename(a.retention)}. Late SQNR scalar = mean of last "
                    f"{a.late_frac:.2f} of layers (dB) — see script caveat about aggregation vs the tool."),
        "_units": "theta_db/sigma_db/gamma_db_per_plane in dB of late activation SQNR; r_inf unitless in (0,1].",
        "gamma_universal_db_per_plane": None,
        "tasks": {},
    }

    all_gammas: list[float] = []
    for task in tasks:
        if task not in _TASK_FIELDS:
            print(f"[skip] unknown task {task!r}", file=sys.stderr)
            continue
        points, lines, skipped = _collect(sqnr_rows, ret_rows, task, a.late_frac, a.metric)
        gammas = [g for (_a, g) in lines.values()]
        all_gammas += gammas
        if len(points) < 3:
            print(f"[{task}] only {len(points)} fit points (need >=3 model×K with K=2&3 SQNR + "
                  f"retention); SKIPPING — not fabricating a fit.", file=sys.stderr)
            continue
        best = _fit(points, theta_grid, sigma_grid, rinf_grid)
        gamma_task = float(np.mean(gammas)) if gammas else None
        calib["tasks"][task] = {
            "theta_db": round(best["theta_db"], 4),
            "sigma_db": round(best["sigma_db"], 4),
            "gamma_db_per_plane": round(gamma_task, 4) if gamma_task is not None else None,
            "r_inf": round(best["r_inf"], 4),
            "_fit": {"n_points": len(points), "n_models": len(lines),
                     "rmse_retention": round(best["rmse"], 4), "skipped_no_sqnr": skipped},
        }
        print(f"[{task}] fit on {len(points)} points / {len(lines)} models: "
              f"theta={best['theta_db']:.3f} sigma={best['sigma_db']:.3f} r_inf={best['r_inf']:.3f} "
              f"(retention RMSE={best['rmse']:.4f}, gamma_mean={gamma_task})")

    if all_gammas:
        calib["gamma_universal_db_per_plane"] = round(float(np.mean(all_gammas)), 4)
    if not calib["tasks"]:
        print("no task could be calibrated (insufficient data); nothing written.", file=sys.stderr)
        return 1

    with open(out, "w") as f:
        json.dump(calib, f, indent=2)
        f.write("\n")
    print(f"wrote {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
