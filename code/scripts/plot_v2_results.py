#!/usr/bin/env python3
"""Generate publication-grade v0.2 Residual-Operator Jacobian (J_G) comparison plots."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _group(path: Path) -> Dict[str, List[Dict]]:
    rows = json.loads(path.read_text())
    out: Dict[str, List[Dict]] = {}
    for r in rows:
        out.setdefault(r["mode"], []).append(r)
    return out


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def _traj_mean(rows: List[Dict], split: str, key: str) -> List[float]:
    seqs = [r[split][key] for r in rows if r[split].get(key)]
    if not seqs:
        return []
    return [statistics.mean(col) for col in zip(*seqs)]


def main() -> None:
    exp = Path("experiments")
    t2_v1 = _group(exp / "tier2_maze7x7_3seed.json")
    t2_diag = _group(exp / "tier2_maze_v2_diag_only.json")
    t2_gated = _group(exp / "tier2_maze_v2_gated.json")

    t3_v1 = _group(exp / "tier3_wikitext2_byte_3seed.json")
    t3_diag = _group(exp / "tier3_lm_v2_diag_only.json")
    t3_gated = _group(exp / "tier3_lm_v2_gated.json")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # Panel A: Tier 2 Maze — v0.1 κ_F saturation vs v0.2 κ_G and signed ρ_G
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    k_v1 = _traj_mean(t2_v1["jgar_dir"], "id", "trajectory_kappa")
    k_v2_dir = _traj_mean(t2_diag["jgar_v2_dir"], "id", "trajectory_kappa")
    k_v2_fd = _traj_mean(t2_diag["jgar_v2_fd"], "id", "trajectory_kappa")
    r_v2_dir = _traj_mean(t2_diag["jgar_v2_dir"], "id", "trajectory_rayleigh")
    r_v2_fd = _traj_mean(t2_diag["jgar_v2_fd"], "id", "trajectory_rayleigh")
    steps = list(range(1, len(k_v1) + 1))

    ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2, label="Skip-identity floor (1.0)")
    ax.axhline(0.0, color="#475569", linestyle="-", linewidth=0.9, alpha=0.55)
    ax.plot(steps, k_v1, "--o", color="#94a3b8", linewidth=2.0, markersize=4.5, label=r"v0.1 $\kappa_F = \|(I+J_G)\hat{u}\|_2$ (saturated)")
    ax.plot(steps, k_v2_dir, "-s", color="#0f766e", linewidth=2.2, markersize=5.0, label=r"v0.2 $\kappa_G = \|J_G\hat{u}\|_2$ (exact JVP)")
    ax.plot(steps, k_v2_fd, ":^", color="#059669", linewidth=1.8, markersize=4.5, alpha=0.85, label=r"v0.2 $\kappa_G$ (FD proxy)")
    ax.plot(steps, r_v2_dir, "-d", color="#1e3a8a", linewidth=2.2, markersize=5.0, label=r"v0.2 signed $\rho_G = \hat{u}^\top J_G \hat{u}$ (JVP)")
    ax.plot(steps, r_v2_fd, ":v", color="#3b82f6", linewidth=1.6, markersize=4.0, alpha=0.85, label=r"v0.2 signed $\rho_G$ (FD proxy)")
    ax.set_xlabel("Recurrent Step $t$", fontsize=9.5)
    ax.set_ylabel("Probe Value", fontsize=9.5)
    ax.set_title("A. Tier 2 Maze (7×7): Eliminating the $I$-Floor ($J_G = J_F - I$)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="best")
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Tier 3 WikiText-2 — v0.1 κ_F saturation vs v0.2 κ_G and signed ρ_G
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    k3_v1 = _traj_mean(t3_v1["jgar_dir"], "val", "trajectory_kappa")
    k3_v2_dir = _traj_mean(t3_diag["jgar_v2_dir"], "val", "trajectory_kappa")
    k3_v2_fd = _traj_mean(t3_diag["jgar_v2_fd"], "val", "trajectory_kappa")
    r3_v2_dir = _traj_mean(t3_diag["jgar_v2_dir"], "val", "trajectory_rayleigh")
    r3_v2_fd = _traj_mean(t3_diag["jgar_v2_fd"], "val", "trajectory_rayleigh")
    steps3 = list(range(1, len(k3_v1) + 1))

    ax.axhline(1.0, color="#94a3b8", linestyle=":", linewidth=1.2, label="Skip-identity floor (1.0)")
    ax.axhline(0.0, color="#475569", linestyle="-", linewidth=0.9, alpha=0.55)
    ax.plot(steps3, k3_v1, "--o", color="#94a3b8", linewidth=2.0, markersize=4.5, label=r"v0.1 $\kappa_F = \|(I+J_G)\hat{u}\|_2$")
    ax.plot(steps3, k3_v2_dir, "-s", color="#0f766e", linewidth=2.2, markersize=5.0, label=r"v0.2 $\kappa_G$ (exact JVP)")
    ax.plot(steps3, k3_v2_fd, ":^", color="#059669", linewidth=1.8, markersize=4.5, alpha=0.85, label=r"v0.2 $\kappa_G$ (FD proxy)")
    ax.plot(steps3, r3_v2_dir, "-d", color="#1e3a8a", linewidth=2.2, markersize=5.0, label=r"v0.2 signed $\rho_G$ (JVP)")
    ax.plot(steps3, r3_v2_fd, ":v", color="#3b82f6", linewidth=1.6, markersize=4.0, alpha=0.85, label=r"v0.2 signed $\rho_G$ (FD proxy)")
    ax.set_xlabel("Recurrent Step $t$", fontsize=9.5)
    ax.set_ylabel("Probe Value", fontsize=9.5)
    ax.set_title("B. Tier 3 WikiText-2 (Byte LM): Per-Token $\\kappa_G$ & Signed $\\rho_G$", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.6, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="best")
    ax.grid(alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Tier 2 Maze — Controller Comparison (diag_only & gated)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    t2_bars = [
        ("diag: residual", t2_diag["residual_only"], "#d97706"),
        ("diag: random", t2_diag["random_probe"], "#94a3b8"),
        ("diag: v0.1 J_F", t2_diag["jgar_fd"], "#64748b"),
        ("diag: v0.2 FD", t2_diag["jgar_v2_fd"], "#059669"),
        ("diag: v0.2 JVP", t2_diag["jgar_v2_dir"], "#0f766e"),
        ("gated: residual", t2_gated["residual_only"], "#f59e0b"),
        ("gated: random", t2_gated["random_probe"], "#cbd5e1"),
        ("gated: v0.2 FD", t2_gated["jgar_v2_fd"], "#1e3a8a"),
    ]
    labels = [b[0] for b in t2_bars]
    means, stds, rhos, colors = [], [], [], []
    for _, rows, c in t2_bars:
        m, s = _mean_std([r["id"]["exact_match"] * 100.0 for r in rows])
        rho_m = statistics.mean(r["id"]["depth_spearman"] for r in rows)
        means.append(m)
        stds.append(s)
        rhos.append(rho_m)
        colors.append(c)

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.92, edgecolor="#1e293b", linewidth=0.5)
    for bar, m, s, rho in zip(bars, means, stds, rhos):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + 1.2,
            f"{m:.1f}%\nρ={rho:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#0f172a",
        )
    ax.axvline(4.5, color="#475569", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.2)
    ax.set_ylabel("ID Exact-Match Solve (%)", fontsize=9.5)
    ax.set_ylim(max(0, min(means) - 12), min(109, max(means) + 14))
    ax.set_title("C. Tier 2 Maze (3 Seeds): Diagnostic-Only vs. Gated Fusion", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel D: Tier 3 WikiText-2 — Controller Comparison (diag_only & gated)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    t3_bars = [
        ("diag: residual", t3_diag["residual_only"], "#d97706"),
        ("diag: random", t3_diag["random_probe"], "#94a3b8"),
        ("diag: v0.1 J_F", t3_diag["jgar_fd"], "#64748b"),
        ("diag: v0.2 FD", t3_diag["jgar_v2_fd"], "#059669"),
        ("diag: v0.2 JVP", t3_diag["jgar_v2_dir"], "#0f766e"),
        ("gated: residual", t3_gated["residual_only"], "#f59e0b"),
        ("gated: random", t3_gated["random_probe"], "#cbd5e1"),
        ("gated: v0.2 FD", t3_gated["jgar_v2_fd"], "#1e3a8a"),
    ]
    labels3 = [b[0] for b in t3_bars]
    ppls, ppl_stds, surp_rhos, colors3 = [], [], [], []
    for _, rows, c in t3_bars:
        m, s = _mean_std([r["val"]["perplexity"] for r in rows])
        sr = statistics.mean(r["val"]["steps_surprisal_spearman"] for r in rows)
        ppls.append(m)
        ppl_stds.append(s)
        surp_rhos.append(sr)
        colors3.append(c)

    x3 = np.arange(len(labels3))
    bars3 = ax.bar(x3, ppls, yerr=ppl_stds, capsize=3, color=colors3, alpha=0.92, edgecolor="#1e293b", linewidth=0.5)
    y_lo = max(0.0, min(ppls) - max(1.2, max(ppl_stds) * 2.5))
    y_hi = max(ppls) + max(1.5, max(ppl_stds) * 3.0)
    for bar, m, s, sr in zip(bars3, ppls, ppl_stds, surp_rhos):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            m + s + (y_hi - y_lo) * 0.03,
            f"{m:.2f}\nρ={sr:+.2f}",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#0f172a",
        )
    ax.axvline(4.5, color="#475569", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.set_xticks(x3)
    ax.set_xticklabels(labels3, rotation=24, ha="right", fontsize=8.2)
    ax.set_ylabel("Validation Perplexity ↓", fontsize=9.5)
    ax.set_ylim(y_lo, y_hi)
    ax.set_title("D. Tier 3 WikiText-2 (3 Seeds): Diagnostic-Only vs. Gated Fusion", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.6)
    out_path = exp / "v2_residual_jacobian_comparison.png"
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
