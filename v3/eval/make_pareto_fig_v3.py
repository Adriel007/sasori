#!/usr/bin/env python3
"""Generate publication-grade 1x3 Bytes-vs-Perplexity Pareto figure for Sasori v3.0.

Reads strictly from results/v3_0_final/ppl_v3_summary.json (falling back to os.stat
on the referenced GGUF path only if file_bytes were absent). Zero hardcoded PPL or
byte values.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path("/home/antigravity/sasori_research")
SUMMARY_JSON = REPO_ROOT / "results" / "v3_0_final" / "ppl_v3_summary.json"
OUT_PNG = REPO_ROOT / "preprint" / "fig_bytes_vs_ppl_v3.png"
OUT_SVG = REPO_ROOT / "preprint" / "fig_bytes_vs_ppl_v3.svg"


def get_bytes(entry: dict) -> int:
    if "file_bytes" in entry and entry["file_bytes"] is not None:
        return int(entry["file_bytes"])
    return int(os.stat(entry["path"]).st_size)


def mb(n_bytes: int) -> float:
    return n_bytes / 1_000_000.0


def main() -> None:
    with SUMMARY_JSON.open("r", encoding="utf-8") as f:
        data = json.load(f)

    models = data["models"]

    # Check which optional models exist (never plot anything absent from JSON).
    def pts(keys: list[str], corpus: str) -> tuple[list[float], list[float], list[float], list[str]]:
        xs, ys, ses, present = [], [], [], []
        for k in keys:
            if k in models and corpus in models[k]:
                xs.append(mb(get_bytes(models[k])))
                ys.append(float(models[k][corpus]["ppl"]))
                ses.append(float(models[k][corpus].get("se", 0.0)))
                present.append(k)
        # Sort by size (MB) so lines connect monotonically.
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        return (
            [xs[i] for i in order],
            [ys[i] for i in order],
            [ses[i] for i in order],
            [present[i] for i in order],
        )

    corpora = [
        ("code_java_32c", "Java Code (code_x_glue)"),
        ("billsum_legal_32c", "BillSum Legal"),
        ("cnn_dm_news_32c", "CNN/DailyMail News"),
    ]

    # Colorblind-safe academic palette (Okabe-Ito inspired)
    c_sasori_f16 = "#005A9C"    # deep blue
    c_base_f16 = "#C0392B"      # muted crimson
    c_sasori_cmp = "#008B8B"    # dark teal
    c_base_cmp = "#D97706"      # amber-orange
    c_cold = "#005A9C"          # open marker matching TCQ64-P
    c_f16_ref = "#4B5563"       # slate gray

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.8,
        "xtick.color": "#1F2937",
        "ytick.color": "#1F2937",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "svg.fonttype": "none",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.9), constrained_layout=False)

    # Custom per-panel label offsets (dx, dy, ha, va) in display points to prevent any overlap.
    short_labels = {
        "IQ2_S-def": "IQ2_S",
        "Q2_K-def": "Q2_K",
        "mix242-v3-cmp": "mix242",
        "mix292-v3-cmp": "mix292",
        "IQ2_XXS-f16": "IQ2_XXS",
        "IQ2_XS-f16": "IQ2_XS",
        "IQ2_S-f16": "IQ2_S",
        "Q2_K-f16": "Q2_K",
        "TCQ64-v3-f16": "TCQ64-P",
        "TCQ64-v3-cold-f16": "cold",
        "mix242-v3-f16": "mix242",
        "mix292-v3-f16": "mix292",
    }

    offsets = {
        "code_java_32c": {
            "IQ2_S-def": (-2, 8, "center", "bottom"),
            "Q2_K-def": (0, 8, "center", "bottom"),
            "mix242-v3-cmp": (0, -10, "center", "top"),
            "mix292-v3-cmp": (8, 1, "left", "center"),
            "IQ2_XXS-f16": (-4, 8, "center", "bottom"),
            "IQ2_XS-f16": (8, 3, "left", "bottom"),
            "IQ2_S-f16": (9, 4, "left", "bottom"),
            "Q2_K-f16": (0, 8, "center", "bottom"),
            "TCQ64-v3-f16": (-10, 6, "right", "bottom"),
            "TCQ64-v3-cold-f16": (-10, -4, "right", "top"),
            "mix242-v3-f16": (-6, -10, "right", "top"),
            "mix292-v3-f16": (-8, -9, "center", "top"),
        },
        "billsum_legal_32c": {
            "IQ2_S-def": (-2, 8, "center", "bottom"),
            "Q2_K-def": (0, 8, "center", "bottom"),
            "mix242-v3-cmp": (0, -10, "center", "top"),
            "mix292-v3-cmp": (8, 2, "left", "center"),
            "IQ2_XXS-f16": (-2, 8, "center", "bottom"),
            "IQ2_XS-f16": (8, 3, "left", "bottom"),
            "IQ2_S-f16": (9, 4, "left", "bottom"),
            "Q2_K-f16": (0, 8, "center", "bottom"),
            "TCQ64-v3-f16": (-10, -2, "right", "top"),
            "TCQ64-v3-cold-f16": (-10, 2, "right", "center"),
            "mix242-v3-f16": (-4, -10, "center", "top"),
            "mix292-v3-f16": (-10, -2, "right", "center"),
        },
        "cnn_dm_news_32c": {
            "IQ2_S-def": (-2, 8, "center", "bottom"),
            "Q2_K-def": (0, 8, "center", "bottom"),
            "mix242-v3-cmp": (0, -10, "center", "top"),
            "mix292-v3-cmp": (8, 2, "left", "center"),
            "IQ2_XXS-f16": (-2, 8, "center", "bottom"),
            "IQ2_XS-f16": (8, 4, "left", "bottom"),
            "IQ2_S-f16": (9, 4, "left", "bottom"),
            "Q2_K-f16": (0, 8, "center", "bottom"),
            "TCQ64-v3-f16": (-10, -4, "right", "top"),
            "TCQ64-v3-cold-f16": (-10, 3, "right", "center"),
            "mix242-v3-f16": (-8, -8, "right", "top"),
            "mix292-v3-f16": (-10, 1, "right", "center"),
        },
    }

    # Y-axis limits computed dynamically with comfortable padding from JSON data.
    for idx, (ax, (corpus_key, title)) in enumerate(zip(axes, corpora)):
        # Subtle background regime shading
        ax.axvspan(530, 710, color="#F0FDFA", alpha=0.65, zorder=0)
        ax.axvspan(785, 985, color="#EFF6FF", alpha=0.65, zorder=0)

        ax.grid(True, linestyle=":", linewidth=0.65, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Horizontal F16 reference line
        f16_ppl = float(models["F16"][corpus_key]["ppl"])
        f16_mb = mb(get_bytes(models["F16"]))
        ax.axhline(f16_ppl, color=c_f16_ref, linestyle="--", linewidth=1.1, zorder=2)

        # Curves
        base_cmp_x, base_cmp_y, _, base_cmp_k = pts(["IQ2_S-def", "Q2_K-def"], corpus_key)
        sas_cmp_keys = [k for k in ["TCQ64-v3-cmp", "mix242-v3-cmp", "mix292-v3-cmp"] if k in models and corpus_key in models[k]]
        sas_cmp_x, sas_cmp_y, _, sas_cmp_k = pts(sas_cmp_keys, corpus_key)

        base_f16_x, base_f16_y, _, base_f16_k = pts(["IQ2_XXS-f16", "IQ2_XS-f16", "IQ2_S-f16", "Q2_K-f16"], corpus_key)
        sas_f16_keys = [k for k in ["TCQ64-v3-f16", "mix242-v3-f16", "mix292-v3-f16", "TCQ64_3S-v3-f16"] if k in models and corpus_key in models[k]]
        sas_f16_x, sas_f16_y, _, sas_f16_k = pts(sas_f16_keys, corpus_key)

        # Plot lines & markers
        ax.plot(base_cmp_x, base_cmp_y, color=c_base_cmp, linestyle="--", linewidth=1.6,
                marker="s", markersize=5.8, markerfacecolor="#FFFFFF", markeredgewidth=1.5,
                zorder=4, label="Baseline (compact emb.)")
        ax.plot(sas_cmp_x, sas_cmp_y, color=c_sasori_cmp, linestyle="-", linewidth=2.0,
                marker="o", markersize=6.2, markerfacecolor=c_sasori_cmp, markeredgecolor="#FFFFFF",
                markeredgewidth=0.6, zorder=5, label="Sasori v3.0 (compact emb.)")

        ax.plot(base_f16_x, base_f16_y, color=c_base_f16, linestyle="--", linewidth=1.6,
                marker="D", markersize=5.4, markerfacecolor="#FFFFFF", markeredgewidth=1.5,
                zorder=4, label="Baseline (F16 emb.)")
        ax.plot(sas_f16_x, sas_f16_y, color=c_sasori_f16, linestyle="-", linewidth=2.0,
                marker="o", markersize=6.2, markerfacecolor=c_sasori_f16, markeredgecolor="#FFFFFF",
                markeredgewidth=0.6, zorder=5, label="Sasori v3.0 (F16 emb.)")

        # Cold TCQ64-P marker if present
        cold_key = "TCQ64-v3-cold-f16"
        all_y = list(base_cmp_y) + list(sas_cmp_y) + list(base_f16_y) + list(sas_f16_y) + [f16_ppl]
        if cold_key in models and corpus_key in models[cold_key]:
            cx = mb(get_bytes(models[cold_key]))
            cy = float(models[cold_key][corpus_key]["ppl"])
            all_y.append(cy)
            ax.plot([cx], [cy], linestyle="none", marker="^", markersize=6.0,
                    markerfacecolor="#FFFFFF", markeredgecolor=c_cold, markeredgewidth=1.3,
                    alpha=0.85, zorder=6)
            dx, dy, ha, va = offsets[corpus_key][cold_key]
            ax.annotate(short_labels[cold_key], (cx, cy), xytext=(dx, dy),
                        textcoords="offset points", fontsize=6.8, color=c_cold,
                        alpha=0.88, ha=ha, va=va, style="italic")

        # Set dynamic y limits with generous top/bottom margin for labels
        ymin, ymax = min(all_y), max(all_y)
        yrange = ymax - ymin
        ax.set_ylim(ymin - 0.14 * yrange, ymax + 0.17 * yrange)
        ax.set_xlim(525, 990)
        ax.set_xticks([550, 600, 650, 700, 800, 850, 900, 950])

        # Annotate F16 line cleanly below the left edge
        ax.text(535, f16_ppl - 0.032 * yrange,
                f"F16 ({f16_mb:,.1f} MB): {f16_ppl:.2f}",
                fontsize=7.3, color=c_f16_ref, va="top", ha="left", fontweight="normal")

        # Subtle regime header tags at top of each shaded band
        y_top = ymax + 0.14 * yrange
        ax.text(620, y_top, "Compact emb.", fontsize=7.6, color="#0F766E",
                ha="center", va="top", fontweight="bold", alpha=0.85)
        ax.text(885, y_top, "F16 emb.", fontsize=7.6, color="#1E40AF",
                ha="center", va="top", fontweight="bold", alpha=0.85)

        # Point labels
        label_groups = [
            (base_cmp_x, base_cmp_y, base_cmp_k, c_base_cmp),
            (sas_cmp_x, sas_cmp_y, sas_cmp_k, c_sasori_cmp),
            (base_f16_x, base_f16_y, base_f16_k, c_base_f16),
            (sas_f16_x, sas_f16_y, sas_f16_k, c_sasori_f16),
        ]
        for xs, ys, ks, color in label_groups:
            for x, y, k in zip(xs, ys, ks):
                dx, dy, ha, va = offsets[corpus_key][k]
                lbl = short_labels[k]
                ax.annotate(
                    lbl, (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.1, color=color, ha=ha, va=va,
                    fontweight="bold" if k.startswith(("TCQ", "mix")) else "normal",
                )

        # On Java Code, annotate the exact pure-2-bit vs IQ2_XS gap computed from JSON
        if corpus_key == "code_java_32c":
            tx = mb(get_bytes(models["TCQ64-v3-f16"]))
            ty = float(models["TCQ64-v3-f16"][corpus_key]["ppl"])
            ix = mb(get_bytes(models["IQ2_XS-f16"]))
            iy = float(models["IQ2_XS-f16"][corpus_key]["ppl"])
            pct = (ty - iy) / iy * 100.0
            dmb = ix - tx
            # Subtle dashed vertical bracket linking IQ2_XS height to TCQ64-P
            ax.plot([tx, ix], [iy, iy], color="#9CA3AF", lw=0.75, ls=":", zorder=2)
            ax.annotate(
                f"vs IQ2_XS:\n{pct:+.2f}% (−{dmb:.1f} MB)",
                xy=(tx, ty), xytext=(tx + 96, ty + 0.72),
                fontsize=6.7, color="#1F2937", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFBEB", edgecolor="#9CA3AF", lw=0.65),
                arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.85,
                                connectionstyle="arc3,rad=-0.12", shrinkA=2, shrinkB=5),
                zorder=7,
            )

        ax.set_title(title, pad=8)
        ax.set_xlabel("GGUF Model Size (MB, decimal $10^6$ B)")
        if idx == 0:
            ax.set_ylabel("Blind Perplexity (32 × 512, ↓ lower is better)")

    f16_mb_legend = mb(get_bytes(models["F16"]))
    # Shared legend cleanly below all three panels
    legend_handles = [
        Line2D([0], [0], color=c_sasori_cmp, lw=2.0, marker="o", ms=6.2,
               mfc=c_sasori_cmp, mec="#FFFFFF", mew=0.6, label="Sasori v3.0 — compact emb. (mix242, mix292)"),
        Line2D([0], [0], color=c_base_cmp, lw=1.6, ls="--", marker="s", ms=5.8,
               mfc="#FFFFFF", mew=1.5, label="llama.cpp baseline — compact emb. (IQ2_S, Q2_K)"),
        Line2D([0], [0], color=c_sasori_f16, lw=2.0, marker="o", ms=6.2,
               mfc=c_sasori_f16, mec="#FFFFFF", mew=0.6, label="Sasori v3.0 — F16 emb. (TCQ64-P, mix242, mix292)"),
        Line2D([0], [0], color=c_base_f16, lw=1.6, ls="--", marker="D", ms=5.4,
               mfc="#FFFFFF", mew=1.5, label="llama.cpp baseline — F16 emb. (IQ2_XXS, IQ2_XS, IQ2_S, Q2_K)"),
        Line2D([0], [0], color=c_cold, lw=0, marker="^", ms=6.0,
               mfc="#FFFFFF", mew=1.3, alpha=0.85, label="TCQ64-P native C++ cold (F16 emb.)"),
        Line2D([0], [0], color=c_f16_ref, lw=1.1, ls="--", label=f"F16 unquantized reference ({f16_mb_legend:,.1f} MB)"),
    ]

    fig.suptitle(
        "Qwen2.5-1.5B Bytes vs. Blind Perplexity Pareto Frontier (Sasori v3.0 vs. imatrix llama.cpp)",
        fontsize=11.6, fontweight="bold", y=0.985, color="#111827",
    )
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=3,
        frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB",
        fontsize=8.0, columnspacing=1.5, handlelength=2.4,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.subplots_adjust(left=0.055, right=0.988, top=0.875, bottom=0.225, wspace=0.20)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_SVG)
    plt.close(fig)
    print(f"Wrote {OUT_PNG} ({OUT_PNG.stat().st_size} B)")
    print(f"Wrote {OUT_SVG} ({OUT_SVG.stat().st_size} B)")


if __name__ == "__main__":
    main()
