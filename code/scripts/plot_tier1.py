#!/usr/bin/env python3
"""Generate summary figures from train_tier1.py JSON experiment logs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PALETTE = {
    "fixed": "#475569",
    "pondernet": "#6366f1",
    "residual_only": "#d97706",
    "random_probe": "#94a3b8",
    "jgar_dir": "#0f766e",
    "jgar_hutch": "#0284c7",
    "jgar_full": "#1e3a8a",
    "jgar_fd": "#059669",
}


def plot_results(json_path: Path, out_path: Path, title_prefix: str = "") -> None:
    rows: List[Dict] = json.loads(json_path.read_text())
    grouped: Dict[str, List[Dict]] = {}
    for r in rows:
        grouped.setdefault(r["mode"], []).append(r)

    modes = list(grouped.keys())
    task_name = title_prefix or rows[0].get("task", "tier1")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: ID vs OOD Accuracy (mean ± std across seeds)
    ax = axes[0]
    x = list(range(len(modes)))
    width = 0.36
    id_means, id_stds, ood_means, ood_stds = [], [], [], []
    for m in modes:
        id_vals = [r["id"]["accuracy"] * 100.0 for r in grouped[m]]
        ood_vals = [r["ood"]["accuracy"] * 100.0 for r in grouped[m]]
        id_means.append(statistics.mean(id_vals))
        ood_means.append(statistics.mean(ood_vals))
        id_stds.append(statistics.stdev(id_vals) if len(id_vals) > 1 else 0.0)
        ood_stds.append(statistics.stdev(ood_vals) if len(ood_vals) > 1 else 0.0)

    ax.bar([i - width / 2 for i in x], id_means, width, yerr=id_stds, capsize=3, label="In-Distribution", color="#1e3a8a", alpha=0.9)
    ax.bar([i + width / 2 for i in x], ood_means, width, yerr=ood_stds, capsize=3, label="OOD Deeper Depth", color="#0f766e", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(modes, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"{task_name}: ID vs. OOD Accuracy", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Accuracy vs Mean Steps (Compute-Accuracy Frontier)
    ax = axes[1]
    for m in modes:
        st_vals = [r["id"]["mean_steps"] for r in grouped[m]]
        acc_vals = [r["id"]["accuracy"] * 100.0 for r in grouped[m]]
        st_m = statistics.mean(st_vals)
        acc_m = statistics.mean(acc_vals)
        st_s = statistics.stdev(st_vals) if len(st_vals) > 1 else 0.0
        acc_s = statistics.stdev(acc_vals) if len(acc_vals) > 1 else 0.0
        color = PALETTE.get(m, "#334155")
        ax.errorbar(st_m, acc_m, xerr=st_s, yerr=acc_s, fmt="o", markersize=7, capsize=3, color=color, label=m)
    ax.set_xlabel("Expected Halting Steps E[T] (ID)")
    ax.set_ylabel("ID Accuracy (%)")
    ax.set_title("Accuracy vs. Expected Depth", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    ax.grid(alpha=0.25)

    # Panel 3: Internal Trajectory (delta and kappa across steps for JGAR modes)
    ax = axes[2]
    plotted_any = False
    for m in modes:
        if m not in ("jgar_dir", "jgar_fd", "jgar_full", "residual_only"):
            continue
        kappas = [r["id"]["trajectory_kappa"] for r in grouped[m]]
        deltas = [r["id"]["trajectory_delta"] for r in grouped[m]]
        mean_delta = [statistics.mean(col) for col in zip(*deltas)]
        steps = list(range(1, len(mean_delta) + 1))
        color = PALETTE.get(m, "#334155")
        if m in ("jgar_dir", "jgar_fd", "jgar_full"):
            mean_kappa = [statistics.mean(col) for col in zip(*kappas)]
            ax.plot(steps, mean_kappa, marker="s", markersize=4.5, linewidth=1.8, color=color, label=f"{m} κ(t)")
            plotted_any = True
        ax.plot(steps, mean_delta, marker="o", markersize=3.5, linestyle="--", alpha=0.65, color=color, label=f"{m} δ(t)")
    if plotted_any:
        ax.axhline(1.0, color="#991b1b", linestyle=":", linewidth=1.2, label="κ = 1 boundary")
    ax.set_xlabel("Recurrent Step t")
    ax.set_ylabel("Diagnostic Magnitude")
    ax.set_title("Mean Internal Diagnostics Across Steps", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.2, frameon=False, ncol=1)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(description="Plot Tier 1 JSON results.")
    p.add_argument("json_path", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="")
    args = p.parse_args()
    plot_results(args.json_path, args.out, args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
