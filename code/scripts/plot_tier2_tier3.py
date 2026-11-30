#!/usr/bin/env python3
"""Generate publication-grade summary figures for Tier 2 (Grid Maze) & Tier 3 (Causal LM)."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "fixed": "#475569",
    "pondernet": "#6366f1",
    "residual_only": "#d97706",
    "random_probe": "#94a3b8",
    "jgar_dir": "#0f766e",
    "jgar_fd": "#059669",
    "jgar_hutch": "#0284c7",
    "jgar_full": "#1e3a8a",
}


def plot_tier2_maze(json_path: Path, out_summary: Path, out_wavefront: Path) -> None:
    rows: List[Dict] = json.loads(json_path.read_text())
    grouped: Dict[str, List[Dict]] = {}
    for r in rows:
        grouped.setdefault(r["mode"], []).append(r)
    modes = list(grouped.keys())

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    x = np.arange(len(modes))
    w = 0.36

    id_m = [statistics.mean(r["id"]["exact_match"] * 100.0 for r in grouped[m]) for m in modes]
    ood_m = [statistics.mean(r["ood"]["exact_match"] * 100.0 for r in grouped[m]) for m in modes]
    id_s = [statistics.stdev([r["id"]["exact_match"] * 100.0 for r in grouped[m]]) if len(grouped[m]) > 1 else 0.0 for m in modes]
    ood_s = [statistics.stdev([r["ood"]["exact_match"] * 100.0 for r in grouped[m]]) if len(grouped[m]) > 1 else 0.0 for m in modes]

    g_size = rows[0].get("config", {}).get("grid_size", 7)
    id_label = "ID Exact (2–8)" if g_size == 7 else "ID Exact"
    ood_label = "OOD Exact (9–14)" if g_size == 7 else "OOD Exact"
    axes[0].bar(x - w / 2, id_m, w, yerr=id_s, capsize=3, label=id_label, color="#1e3a8a", alpha=0.92)
    axes[0].bar(x + w / 2, ood_m, w, yerr=ood_s, capsize=3, label=ood_label, color="#0f766e", alpha=0.88)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(modes, rotation=26, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Exact-Match Maze Solve (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_title(f"Tier 2 Maze ({g_size}×{g_size}, KL Warmup): ID vs. OOD", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    for m in modes:
        st_vals = [r["id"]["mean_steps"] for r in grouped[m]]
        ac_vals = [r["id"]["exact_match"] * 100.0 for r in grouped[m]]
        rho_m = statistics.mean(r["id"]["depth_spearman"] for r in grouped[m])
        axes[1].errorbar(
            statistics.mean(st_vals),
            statistics.mean(ac_vals),
            xerr=statistics.stdev(st_vals) if len(st_vals) > 1 else 0.0,
            yerr=statistics.stdev(ac_vals) if len(ac_vals) > 1 else 0.0,
            fmt="o",
            markersize=7.5,
            capsize=3,
            color=PALETTE.get(m, "#334155"),
            label=f"{m} (ρ={rho_m:+.2f})",
        )
    axes[1].set_xlabel("Expected Halting Steps E[T] (ID)")
    axes[1].set_ylabel("ID Exact-Match Solve (%)")
    axes[1].set_title("Compute–Accuracy & Difficulty Alignment", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=7.6, frameon=False, loc="best")
    axes[1].grid(alpha=0.25)

    for m in ("jgar_dir", "jgar_fd", "residual_only"):
        if m not in grouped:
            continue
        color = PALETTE.get(m, "#334155")
        md = [statistics.mean(col) for col in zip(*(r["id"]["trajectory_delta"] for r in grouped[m]))]
        steps = list(range(1, len(md) + 1))
        axes[2].plot(steps, md, "--o", markersize=3.5, alpha=0.65, color=color, label=f"{m} δ(t)")
        if m != "residual_only":
            mk = [statistics.mean(col) for col in zip(*(r["id"]["trajectory_kappa"] for r in grouped[m]))]
            axes[2].plot(steps, mk, "-s", markersize=4.5, linewidth=2.0, color=color, label=f"{m} κ(t)")
    axes[2].axhline(1.0, color="#991b1b", linestyle=":", linewidth=1.3, label="κ = 1 boundary")
    axes[2].set_xlabel("Recurrent Step t")
    axes[2].set_ylabel("Diagnostic Magnitude")
    axes[2].set_title("Maze Internal Progress δ(t) & Contraction κ(t)", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7.5, frameon=False)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_summary, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_summary}")

    # Wavefront plot
    wf_row = next((r for r in rows if r.get("sample_wavefront") and r["mode"] == "jgar_dir"), None)
    if wf_row is None:
        wf_row = next((r for r in rows if r.get("sample_wavefront")), None)
    if wf_row is None:
        return

    wf = wf_row["sample_wavefront"]
    g = wf["grid_size"]
    grid = np.array(wf["grid"]).reshape(g, g)
    true_m = np.array(wf["true_mask"]).reshape(g, g)
    pred_m = np.array(wf["pred_mask"]).reshape(g, g)
    kmaps = [np.array(km).reshape(g, g) for km in wf["per_step_cell_kappa"]]
    snap_idx = sorted({0, min(2, len(kmaps) - 1), min(5, len(kmaps) - 1), min(9, len(kmaps) - 1), len(kmaps) - 1})

    fig, axs = plt.subplots(1, 2 + len(snap_idx), figsize=(2.9 * (2 + len(snap_idx)), 3.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    def render_maze_rgb(mask_arr: np.ndarray, path_rgb: List[float]) -> np.ndarray:
        rgb = np.ones((g, g, 3))
        rgb[grid == 0] = [0.12, 0.16, 0.23]
        rgb[mask_arr == 1] = path_rgb
        rgb[grid == 2] = [0.12, 0.23, 0.54]
        rgb[grid == 3] = [0.71, 0.33, 0.04]
        return rgb

    axs[0].imshow(render_maze_rgb(true_m, [0.06, 0.46, 0.43]))
    axs[0].set_title(f"True Path (d*={wf['true_depth']})", fontsize=9.5, fontweight="bold")
    axs[0].axis("off")

    axs[1].imshow(render_maze_rgb(pred_m, [0.12, 0.50, 0.72]))
    axs[1].set_title(f"Pred (E[T]={wf['expected_steps']:.1f})", fontsize=9.5, fontweight="bold")
    axs[1].axis("off")

    vmax = max(km.max() for km in kmaps) + 1e-6
    for ax, idx in zip(axs[2:], snap_idx):
        ax.imshow(kmaps[idx], cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(f"κ_i at step t={idx + 1}", fontsize=9.5, fontweight="bold")
        ax.axis("off")

    plt.suptitle(
        f"Per-Cell Jacobian Sensitivity Wavefront on OOD Maze ({wf_row['mode']})",
        fontsize=11,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_wavefront, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_wavefront}")


def plot_tier3_lm(json_path: Path, out_summary: Path) -> None:
    rows: List[Dict] = json.loads(json_path.read_text())
    grouped: Dict[str, List[Dict]] = {}
    for r in rows:
        grouped.setdefault(r["mode"], []).append(r)
    modes = list(grouped.keys())
    ds_name = rows[0].get("dataset", "lm")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Val PPL vs Mean Steps
    for m in modes:
        st = statistics.mean(r["val"]["mean_steps"] for r in grouped[m])
        ppl = statistics.mean(r["val"]["perplexity"] for r in grouped[m])
        tps = statistics.mean(r["eval_tok_per_sec"] for r in grouped[m])
        axes[0].scatter(st, ppl, s=95, color=PALETTE.get(m, "#334155"), label=f"{m} ({tps:.0f} tok/s)")
    axes[0].set_xlabel("Mean Per-Token Depth E[T_i]")
    axes[0].set_ylabel("Validation Perplexity ↓")
    axes[0].set_title(f"Tier 3 LM ({ds_name}): Perplexity vs. Depth", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=7.6, frameon=False)
    axes[0].grid(alpha=0.25)

    # Panel 2: Surprisal Correlations (Depth vs Surprisal & Sensitivity vs Surprisal)
    x = np.arange(len(modes))
    w = 0.36
    r_steps = [statistics.mean(r["val"]["steps_surprisal_spearman"] for r in grouped[m]) for m in modes]
    r_kappa = [statistics.mean(r["val"]["kappa_surprisal_spearman"] for r in grouped[m]) for m in modes]
    axes[1].bar(x - w / 2, r_steps, w, label="ρ(E[T_i], surprisal)", color="#1e3a8a")
    axes[1].bar(x + w / 2, r_kappa, w, label="ρ(κ_i, surprisal)", color="#0f766e")
    axes[1].axhline(0.0, color="#334155", linewidth=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(modes, rotation=26, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Spearman Correlation ρ")
    axes[1].set_title("Per-Token Alignment With Surprisal", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Per-token diagnostics across depth
    for m in ("jgar_dir", "jgar_fd", "residual_only"):
        if m not in grouped:
            continue
        color = PALETTE.get(m, "#334155")
        md = [statistics.mean(col) for col in zip(*(r["val"]["trajectory_delta"] for r in grouped[m]))]
        steps = list(range(1, len(md) + 1))
        axes[2].plot(steps, md, "--o", markersize=3.5, alpha=0.65, color=color, label=f"{m} δ(t)")
        if m != "residual_only":
            mk = [statistics.mean(col) for col in zip(*(r["val"]["trajectory_kappa"] for r in grouped[m]))]
            axes[2].plot(steps, mk, "-s", markersize=4.5, linewidth=2.0, color=color, label=f"{m} κ(t)")
    axes[2].axhline(1.0, color="#991b1b", linestyle=":", linewidth=1.3, label="κ = 1 boundary")
    axes[2].set_xlabel("Recurrent Step t")
    axes[2].set_ylabel("Mean Token Diagnostic")
    axes[2].set_title("Causal LM Internal Progress & Sensitivity", fontsize=10.5, fontweight="bold")
    axes[2].legend(fontsize=7.5, frameon=False)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_summary, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_summary}")


def main() -> int:
    p = argparse.ArgumentParser(description="Plot Tier 2 Maze & Tier 3 LM JSON results.")
    p.add_argument("--maze-json", type=Path, default=None)
    p.add_argument("--maze-out", type=Path, default=Path("experiments/tier2_maze_summary.png"))
    p.add_argument("--wavefront-out", type=Path, default=Path("experiments/tier2_maze_wavefront.png"))
    p.add_argument("--lm-json", type=Path, default=None)
    p.add_argument("--lm-out", type=Path, default=Path("experiments/tier3_lm_summary.png"))
    args = p.parse_args()

    if args.maze_json:
        plot_tier2_maze(args.maze_json, args.maze_out, args.wavefront_out)
    if args.lm_json:
        plot_tier3_lm(args.lm_json, args.lm_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
