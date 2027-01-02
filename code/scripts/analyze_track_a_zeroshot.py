#!/usr/bin/env python3
"""Pre-registered paired Student-t analysis and 6-panel Pareto figure generator for Track A."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
_CODE_DIR = _SCRIPTS_DIR.parent
for p in (str(_SCRIPTS_DIR), str(_CODE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from analyze_tier2_maze_round2 import _fmt_ci, holm_bonferroni, paired_test  # noqa: E402
from compare_tier1_arms import t_critical  # noqa: E402
from jgar.zeroshot import (  # noqa: E402
    SPARSE_CADENCE_CURVE_KEY,
    interpolate_frontier,
    require_sparse_cadence_curves,
)


def _mean_ci(vals: Sequence[float]) -> Tuple[float, float, float]:
    """Return (mean, sd, 95% Student-t half-width)."""
    n = len(vals)
    m = statistics.mean(vals)
    if n < 2:
        return m, 0.0, 0.0
    sd = statistics.stdev(vals)
    hw = t_critical(n - 1) * sd / math.sqrt(n)
    return m, sd, hw


def _fmt_mean_sd(vals: Sequence[float], dec: int = 2, scale: float = 1.0, total_n: Optional[int] = None) -> str:
    if not vals:
        return "n/a"
    s = [v * scale for v in vals]
    m, sd, hw = _mean_ci(s)
    suffix = f" [n={len(vals)}/{total_n}]" if (total_n is not None and len(vals) < total_n) else ""
    return f"{m:.{dec}f} ± {sd:.{dec}f} (95% ±{hw:.{dec}f}){suffix}"


def _fmt_p(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.4f}"


def compute_track_a_tests(
    maze_rows: List[Dict[str, object]],
    lm_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    """Compute all pre-registered Family 1 (Maze) & Family 2 (LM) paired tests + secondary audits."""
    maze_by_seed = {int(r["seed"]): r for r in maze_rows}
    lm_by_seed = {int(r["seed"]): r for r in lm_rows}
    maze_seeds = sorted(maze_by_seed)
    lm_seeds = sorted(lm_by_seed)

    def m_val(rule: str, budget: Optional[str], field: str, scale: float = 1.0, split: str = "id_rules") -> List[float]:
        out: List[float] = []
        for s in maze_seeds:
            info = maze_by_seed[s][split][rule]  # type: ignore[index]
            v = info[field] if budget is None else info["at_budget"][budget][field]
            out.append(float(v) * scale)
        return out

    def l_val(rule: str, budget: Optional[str], field: str, scale: float = 1.0) -> List[float]:
        out: List[float] = []
        for s in lm_seeds:
            info = lm_by_seed[s]["rules"][rule]  # type: ignore[index]
            v = info[field] if budget is None else info["at_budget"][budget][field]
            out.append(float(v) * scale)
        return out

    # Family 1: Tier 2 Maze (4 pre-registered primary hypotheses, Holm-Bonferroni alpha=0.05)
    maze_primary: Dict[str, Dict[str, object]] = {
        "M1_kappa_vs_delta_T3": paired_test(
            m_val("kappa_g", "3.0", "metric_at_steps", 100.0),
            m_val("delta", "3.0", "metric_at_steps", 100.0),
            maze_seeds,
            direction="+",
            target_delta=1.0,
        ),
        "M2_kappa_vs_delta_auc": paired_test(
            m_val("kappa_g", None, "auc_steps", 100.0),
            m_val("delta", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
            target_delta=0.5,
        ),
        "M3_kappa_vs_fixed_auc": paired_test(
            m_val("kappa_g", None, "auc_steps", 100.0),
            m_val("fixed_step", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
            target_delta=0.5,
        ),
        "M4_kappa_vs_delta_rho3": paired_test(
            m_val("kappa_g", "3.0", "difficulty_spearman", 1.0),
            m_val("delta", "3.0", "difficulty_spearman", 1.0),
            maze_seeds,
            direction="+",
            target_delta=0.15,
        ),
    }
    maze_holm = holm_bonferroni({k: float(v["p_two_sided"]) for k, v in maze_primary.items()})

    # Maze secondary comparisons (readout baselines, frontier-max, FLOP-adjusted)
    maze_secondary: Dict[str, Dict[str, object]] = {
        "sec_max_ent_vs_fixed_T3": paired_test(
            m_val("max_cell_entropy", "3.0", "metric_at_steps", 100.0),
            m_val("fixed_step", "3.0", "metric_at_steps", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_ent_vs_fixed_auc": paired_test(
            m_val("entropy", None, "auc_steps", 100.0),
            m_val("fixed_step", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_logit_kl_vs_fixed_auc": paired_test(
            m_val("logit_kl", None, "auc_steps", 100.0),
            m_val("fixed_step", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_max_kg_vs_delta_auc": paired_test(
            m_val("max_cell_kappa_g", None, "auc_steps", 100.0),
            m_val("delta", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_smooth_rho_vs_kg_auc": paired_test(
            m_val("kappa_g_smooth_rho", None, "auc_steps", 100.0),
            m_val("kappa_g", None, "auc_steps", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_kg_vs_fixed_flops_m1_auc": paired_test(
            m_val("kappa_g", None, "auc_core_passes", 100.0),
            m_val("fixed_step", None, "auc_core_passes", 100.0),
            maze_seeds,
            direction="+",
        ),
        "sec_kg_vs_fixed_flops_m2_auc": paired_test(
            m_val("kappa_g", None, "auc_core_passes_m2", 100.0),
            m_val("fixed_step", None, "auc_core_passes_m2", 100.0),
            maze_seeds,
            direction="+",
        ),
    }

    # Family 2: Tier 3 WikiText-2 LM (4 pre-registered primary hypotheses, Holm-Bonferroni alpha=0.05)
    lm_primary: Dict[str, Dict[str, object]] = {
        "L1_kappa_vs_delta_nll_auc": paired_test(
            l_val("kappa_g", None, "auc_steps", 1.0),
            l_val("delta", None, "auc_steps", 1.0),
            lm_seeds,
            direction="-",
            target_delta=0.0005,
        ),
        "L2_kappa_vs_fixed_nll_auc": paired_test(
            l_val("kappa_g", None, "auc_steps", 1.0),
            l_val("fixed_step", None, "auc_steps", 1.0),
            lm_seeds,
            direction="-",
            target_delta=0.0005,
        ),
        "L3_kappa_vs_entropy_nll_auc": paired_test(
            l_val("kappa_g", None, "auc_steps", 1.0),
            l_val("entropy", None, "auc_steps", 1.0),
            lm_seeds,
            direction="-",
            target_delta=0.0100,
        ),
        "L4_kappa_vs_delta_nll_T3": paired_test(
            l_val("kappa_g", "3.0", "metric_at_steps", 1.0),
            l_val("delta", "3.0", "metric_at_steps", 1.0),
            lm_seeds,
            direction="-",
            target_delta=0.0005,
        ),
    }
    lm_holm = holm_bonferroni({k: float(v["p_two_sided"]) for k, v in lm_primary.items()})

    # LM secondary comparisons (PPL units, logit_kl, FLOP-adjusted, causal state-freeze)
    lm_secondary: Dict[str, Dict[str, object]] = {
        "sec_kappa_vs_delta_ppl_auc": paired_test(
            [math.exp(v) for v in l_val("kappa_g", None, "auc_steps", 1.0)],
            [math.exp(v) for v in l_val("delta", None, "auc_steps", 1.0)],
            lm_seeds,
            direction="-",
        ),
        "sec_kappa_vs_fixed_ppl_auc": paired_test(
            [math.exp(v) for v in l_val("kappa_g", None, "auc_steps", 1.0)],
            [math.exp(v) for v in l_val("fixed_step", None, "auc_steps", 1.0)],
            lm_seeds,
            direction="-",
        ),
        "sec_kappa_vs_entropy_ppl_auc": paired_test(
            [math.exp(v) for v in l_val("kappa_g", None, "auc_steps", 1.0)],
            [math.exp(v) for v in l_val("entropy", None, "auc_steps", 1.0)],
            lm_seeds,
            direction="-",
        ),
        "sec_logit_kl_vs_fixed_nll_auc": paired_test(
            l_val("logit_kl", None, "auc_steps", 1.0),
            l_val("fixed_step", None, "auc_steps", 1.0),
            lm_seeds,
            direction="-",
        ),
        "sec_logit_kl_vs_kappa_nll_auc": paired_test(
            l_val("logit_kl", None, "auc_steps", 1.0),
            l_val("kappa_g", None, "auc_steps", 1.0),
            lm_seeds,
            direction="-",
        ),
        "sec_kappa_vs_fixed_flops_m1_nll_auc": paired_test(
            l_val("kappa_g", None, "auc_core_passes", 1.0),
            l_val("fixed_step", None, "auc_core_passes", 1.0),
            lm_seeds,
            direction="-",
        ),
        "sec_kappa_vs_fixed_flops_m2_nll_auc": paired_test(
            l_val("kappa_g", None, "auc_core_passes_m2", 1.0),
            l_val("fixed_step", None, "auc_core_passes_m2", 1.0),
            lm_seeds,
            direction="-",
        ),
    }

    # Causal state-freeze audit on LM (paired freeze NLL - independent NLL at the exact freeze step budget)
    state_freeze_audit: Dict[str, Dict[str, object]] = {}
    for rn in ("delta", "entropy", "kappa_g", "kappa_g_rel", "abs_rayleigh_g"):
        sf_nll, ind_nll, sf_ppl, ind_ppl, sf_steps = [], [], [], [], []
        valid_seeds = []
        for s in lm_seeds:
            sf_map = lm_by_seed[s].get("causal_state_freeze_at_3", {})
            if rn not in sf_map:  # type: ignore[operator]
                continue
            sf = sf_map[rn]  # type: ignore[index]
            t_sf = float(sf["mean_steps"])
            nll_ind = interpolate_frontier(
                lm_by_seed[s]["rules"][rn]["curve"],  # type: ignore[index]
                t_sf,
                x_key="mean_steps",
                y_key="metric",
            )
            if nll_ind is None:
                continue
            valid_seeds.append(s)
            sf_nll.append(float(sf["nll"]))
            ind_nll.append(float(nll_ind))
            sf_ppl.append(float(sf["perplexity"]))
            ind_ppl.append(math.exp(float(nll_ind)))
            sf_steps.append(t_sf)
        if valid_seeds:
            state_freeze_audit[rn] = {
                "n": len(valid_seeds),
                "mean_freeze_steps": round(statistics.mean(sf_steps), 4),
                "mean_freeze_ppl": round(statistics.mean(sf_ppl), 4),
                "mean_indep_ppl": round(statistics.mean(ind_ppl), 4),
                "delta_ppl": paired_test(sf_ppl, ind_ppl, valid_seeds, direction="-"),
                "delta_nll": paired_test(sf_nll, ind_nll, valid_seeds, direction="-"),
            }

    return {
        "maze_seeds": maze_seeds,
        "lm_seeds": lm_seeds,
        "maze_primary": maze_primary,
        "maze_holm_0.05": maze_holm,
        "maze_secondary": maze_secondary,
        "lm_primary": lm_primary,
        "lm_holm_0.05": lm_holm,
        "lm_secondary": lm_secondary,
        "lm_state_freeze_audit": state_freeze_audit,
    }


def _select_frontier_curve(
    entry: Dict[str, object],
    x_key: str,
) -> Tuple[Sequence[Dict[str, float]], str]:
    """Return `(curve, effective_x_key)`, requiring the true cadence-2 `curve_m2` where it applies.

    A probing rule recorded before the sparse-cadence fix only has the dense-sweep
    `mean_core_passes_m2` column, which halts on unprobed steps: flag it instead of plotting it as
    the cadence-2 frontier. Probe-free rules (`fixed_step`) execute no probe passes, so their m=1
    and m=2 accounting coincide and the dense curve is already correct.
    """
    if x_key != "mean_core_passes_m2":
        return entry["curve"], x_key  # type: ignore[return-value]
    if SPARSE_CADENCE_CURVE_KEY in entry:
        return entry[SPARSE_CADENCE_CURVE_KEY], "mean_core_passes"  # type: ignore[return-value]
    if (entry.get("probe_cadence") or 0) >= 1:
        raise ValueError(
            f"Rule with probe_cadence={entry.get('probe_cadence')} carries no "
            f"'{SPARSE_CADENCE_CURVE_KEY}': its dense-sweep 'mean_core_passes_m2' predates the "
            "sparse-cadence stopping fix and must not stand in for the corrected curve"
        )
    return entry["curve"], x_key  # type: ignore[return-value]


def render_figure(
    maze_rows: List[Dict[str, object]],
    lm_rows: List[Dict[str, object]],
    summary: Dict[str, object],
    out_fig: Path,
) -> None:
    """Render 6-panel (2x3) publication-quality Pareto & paired-verdict figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=175)
    fig.patch.set_facecolor("#ffffff")

    def _agg_curve(
        rows: List[Dict[str, object]],
        split_key: str,
        rule: str,
        grid_x: List[float],
        x_key: str,
        transform=lambda v: v,
    ) -> Tuple[List[float], List[float], List[float]]:
        xs, ys, hws = [], [], []
        for gx in grid_x:
            vals = []
            for r in rows:
                curve, eff_x_key = _select_frontier_curve(r[split_key][rule], x_key)  # type: ignore[index]
                v = interpolate_frontier(curve, gx, x_key=eff_x_key, y_key="metric")
                if v is not None:
                    vals.append(transform(v))
            if len(vals) >= max(2, int(0.8 * len(rows))):
                m, _, hw = _mean_ci(vals)
                xs.append(gx)
                ys.append(m)
                hws.append(hw)
        return xs, ys, hws

    # --- Panel A: Tier 2 Maze Step-Matched Pareto Frontier ---
    ax = axes[0, 0]
    maze_grid = [round(1.5 + 0.25 * i, 2) for i in range(27)]  # 1.5 .. 8.0
    maze_styles = [
        ("oracle", "Oracle Ceiling (non-causal)", "#64748b", ":", 1.8),
        ("max_cell_entropy", "max_cell_entropy (readout)", "#059669", "-", 2.4),
        ("logit_kl", "logit_kl (readout)", "#7c3aed", "-", 2.0),
        ("fixed_step", "fixed_step (static depth)", "#0f172a", "--", 2.0),
        ("kappa_g", "kappa_g (Prop. 2 hidden)", "#0284c7", "-", 2.4),
        ("delta", "delta (residual hidden)", "#dc2626", "-", 2.1),
        ("random_exit", "random_exit (control)", "#94a3b8", "-.", 1.5),
    ]
    for rn, lbl, col, ls, lw in maze_styles:
        xs, ys, hws = _agg_curve(maze_rows, "id_rules", rn, maze_grid, "mean_steps", lambda v: v * 100.0)
        if not xs:
            continue
        ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)
        if rn in ("max_cell_entropy", "kappa_g", "delta", "fixed_step"):
            ax.fill_between(xs, [y - h for y, h in zip(ys, hws)], [y + h for y, h in zip(ys, hws)], color=col, alpha=0.11)
    ax.axvline(3.0, color="#475569", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Mean Executed Recurrent Steps $\\bar{T}$", fontsize=9.5)
    ax.set_ylabel("ID Exact Match (%) ↑", fontsize=9.5)
    ax.set_title(f"A. Tier 2 Maze (7×7): Step-Matched Pareto (n={len(maze_rows)})", fontsize=10.5, fontweight="bold")
    ax.set_xlim(1.5, 7.2)
    ax.set_ylim(58, 98.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # --- Panel B: Tier 2 Maze FLOP-Adjusted Frontier (Effective Core Passes) ---
    ax = axes[0, 1]
    flop_grid = [round(2.0 + 0.25 * i, 2) for i in range(25)]  # 2.0 .. 8.0 passes
    for rn, xk, lbl, col, ls, lw in [
        ("max_cell_entropy", "mean_core_passes", "max_cell_entropy (1×/step)", "#059669", "-", 2.3),
        ("fixed_step", "mean_core_passes", "fixed_step (1×/step)", "#0f172a", "--", 2.0),
        ("delta", "mean_core_passes", "delta (1×/step)", "#dc2626", "-", 2.0),
        ("kappa_g", "mean_core_passes_m2", "kappa_g cadence m=2 (1.5×)", "#0284c7", "--", 2.1),
        ("kappa_g", "mean_core_passes", "kappa_g cadence m=1 (2×)", "#0284c7", "-", 2.3),
    ]:
        xs, ys, hws = _agg_curve(maze_rows, "id_rules", rn, flop_grid, xk, lambda v: v * 100.0)
        if xs:
            ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)
            if rn in ("kappa_g", "fixed_step"):
                ax.fill_between(xs, [y - h for y, h in zip(ys, hws)], [y + h for y, h in zip(ys, hws)], color=col, alpha=0.10)
    ax.set_xlabel("Effective Recurrent Core Passes (incl. FD probes)", fontsize=9.5)
    ax.set_ylabel("ID Exact Match (%) ↑", fontsize=9.5)
    ax.set_title("B. Tier 2 Maze: FLOP-Adjusted Systems Frontier", fontsize=10.5, fontweight="bold")
    ax.set_xlim(2.0, 8.0)
    ax.set_ylim(45, 98.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # --- Panel C: Tier 2 Maze Pre-Registered Paired Differences (M1-M3 + M4 callout) ---
    ax = axes[0, 2]
    mp = summary["maze_primary"]
    m_holm = summary["maze_holm_0.05"]
    m_seeds = summary["maze_seeds"]
    m_items = [
        ("M1_kappa_vs_delta_T3", "M1: κ_G − δ\n@ T=3.0", "#0284c7"),
        ("M2_kappa_vs_delta_auc", "M2: κ_G − δ\nAUC [2,7]", "#0f766e"),
        ("M3_kappa_vs_fixed_auc", "M3: κ_G − fixed\nAUC [2,7]", "#d97706"),
    ]
    ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.7)
    for idx, (k, lbl, col) in enumerate(m_items):
        t = mp[k]
        diffs = [t["per_seed_delta"][str(s)] for s in m_seeds]
        jit = np.linspace(-0.16, 0.16, len(diffs))
        ax.scatter(idx + jit, diffs, color=col, alpha=0.6, s=26, zorder=3, edgecolors="#ffffff", linewidth=0.4)
        ax.errorbar(idx, t["mean_delta"], yerr=t["half_width_95"], fmt="D", color=col, markersize=7, capsize=5, elinewidth=2.1, zorder=4)
        verdict = str(t["verdict"])
        if m_holm[k] and verdict == "supported":
            tag = "Holm ✓"
        elif verdict == "contradicted":
            tag = "contrad."
        else:
            tag = "null"
        y_top = max(max(diffs), float(t["ci_high"]), 0.05)
        ax.text(
            idx,
            y_top + 0.24,
            f"{t['mean_delta']:+.2f}±{t['half_width_95']:.2f} pp\np={_fmt_p(float(t['p_two_sided']))} ({tag})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="#0f172a",
        )
    m4 = mp["M4_kappa_vs_delta_rho3"]
    ax.text(
        0.03,
        0.04,
        f"M4 Δρ(T, d*) @ T=3: {m4['mean_delta']:+.3f} ± {m4['half_width_95']:.3f} (p={_fmt_p(float(m4['p_two_sided']))}, {'Holm ✓' if m_holm['M4_kappa_vs_delta_rho3'] else 'fail'})",
        transform=ax.transAxes,
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(range(len(m_items)))
    ax.set_xticklabels([x[1] for x in m_items], fontsize=8.4)
    ax.set_xlim(-0.52, len(m_items) - 0.42)
    ax.set_ylabel("Paired Δ ID Exact Match (pp, ↑ better)", fontsize=9.5)
    ax.set_title("C. Family 1 (Maze): Paired 95% Student-t CIs", fontsize=10.5, fontweight="bold")
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y - 0.20 * (hi_y - lo_y), hi_y + 0.24 * (hi_y - lo_y))
    ax.grid(axis="y", alpha=0.25)

    # --- Panel D: Tier 3 LM Step-Matched Pareto Frontier ---
    ax = axes[1, 0]
    lm_grid = [round(1.5 + 0.15 * i, 2) for i in range(31)]  # 1.5 .. 6.0
    lm_styles = [
        ("oracle", "Oracle Floor (non-causal)", "#64748b", ":", 1.8),
        ("logit_kl", "logit_kl (readout)", "#7c3aed", "-", 2.1),
        ("kappa_g", "kappa_g (Prop. 2 hidden)", "#0284c7", "-", 2.5),
        ("fixed_step", "fixed_step (static depth)", "#0f172a", "--", 2.0),
        ("delta", "delta (residual hidden)", "#dc2626", "-", 2.1),
        ("random_exit", "random_exit (control)", "#94a3b8", "-.", 1.5),
        ("entropy", "entropy (aleatoric trap!)", "#d97706", "-", 2.3),
    ]
    for rn, lbl, col, ls, lw in lm_styles:
        xs, ys, hws = _agg_curve(lm_rows, "rules", rn, lm_grid, "mean_steps", lambda v: math.exp(v))
        if not xs:
            continue
        ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)
        if rn in ("kappa_g", "delta", "entropy"):
            ax.fill_between(xs, [y - h for y, h in zip(ys, hws)], [y + h for y, h in zip(ys, hws)], color=col, alpha=0.11)
    ax.axvline(3.0, color="#475569", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Mean Executed Recurrent Steps $\\bar{T}$", fontsize=9.5)
    ax.set_ylabel("Validation Perplexity ↓", fontsize=9.5)
    ax.set_title(f"D. Tier 3 WikiText-2 LM (0+1L): Step-Matched Pareto (n={len(lm_rows)})", fontsize=10.5, fontweight="bold")
    ax.set_xlim(1.5, 5.6)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # --- Panel E: Tier 3 LM FLOP-Adjusted Frontier (Effective Core Passes) ---
    ax = axes[1, 1]
    lm_fgrid = [round(2.0 + 0.15 * i, 2) for i in range(28)]  # 2.0 .. 6.05
    for rn, xk, lbl, col, ls, lw in [
        ("logit_kl", "mean_core_passes", "logit_kl (1× + vocab head)", "#7c3aed", "-", 2.1),
        ("fixed_step", "mean_core_passes", "fixed_step (1×/step)", "#0f172a", "--", 2.0),
        ("delta", "mean_core_passes", "delta (1×/step)", "#dc2626", "-", 2.0),
        ("kappa_g", "mean_core_passes_m2", "kappa_g cadence m=2 (1.5×)", "#0284c7", "--", 2.1),
        ("kappa_g", "mean_core_passes", "kappa_g cadence m=1 (2×)", "#0284c7", "-", 2.3),
        ("entropy", "mean_core_passes", "entropy (1× + vocab head)", "#d97706", ":", 2.0),
    ]:
        xs, ys, hws = _agg_curve(lm_rows, "rules", rn, lm_fgrid, xk, lambda v: math.exp(v))
        if xs:
            ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=lbl)
            if rn in ("kappa_g", "fixed_step"):
                ax.fill_between(xs, [y - h for y, h in zip(ys, hws)], [y + h for y, h in zip(ys, hws)], color=col, alpha=0.10)
    ax.set_xlabel("Effective Recurrent Core Passes (incl. FD probes)", fontsize=9.5)
    ax.set_ylabel("Validation Perplexity ↓", fontsize=9.5)
    ax.set_title("E. Tier 3 LM: FLOP-Adjusted Systems Frontier", fontsize=10.5, fontweight="bold")
    ax.set_xlim(2.0, 6.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0")

    # --- Panel F: Tier 3 LM Pre-Registered Paired Differences (L1, L2, L4 in milli-nats + L3/Freeze callout) ---
    ax = axes[1, 2]
    lp = summary["lm_primary"]
    l_holm = summary["lm_holm_0.05"]
    l_seeds = summary["lm_seeds"]
    l_items = [
        ("L1_kappa_vs_delta_nll_auc", "L1: κ_G − δ\nAUC [2,5]", "#0284c7"),
        ("L2_kappa_vs_fixed_nll_auc", "L2: κ_G − fixed\nAUC [2,5]", "#0f766e"),
        ("L4_kappa_vs_delta_nll_T3", "L4: κ_G − δ\n@ T=3.0", "#7c3aed"),
    ]
    ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.7)
    for idx, (k, lbl, col) in enumerate(l_items):
        t = lp[k]
        diffs = [t["per_seed_delta"][str(s)] * 1000.0 for s in l_seeds]  # milli-nats
        mean_mn = float(t["mean_delta"]) * 1000.0
        hw_mn = float(t["half_width_95"]) * 1000.0
        jit = np.linspace(-0.16, 0.16, len(diffs))
        ax.scatter(idx + jit, diffs, color=col, alpha=0.6, s=26, zorder=3, edgecolors="#ffffff", linewidth=0.4)
        ax.errorbar(idx, mean_mn, yerr=hw_mn, fmt="D", color=col, markersize=7, capsize=5, elinewidth=2.1, zorder=4)
        tag = "Holm ✓" if l_holm[k] else "null"
        y_top = max(max(diffs), mean_mn + hw_mn, 0.03)
        span = max(abs(min(diffs)), abs(max(diffs)), 0.5)
        ax.text(
            idx,
            y_top + span * 0.08,
            f"{mean_mn:+.2f}±{hw_mn:.2f} mnats\np={_fmt_p(float(t['p_two_sided']))} ({tag})",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#0f172a",
        )
    l3 = lp["L3_kappa_vs_entropy_nll_auc"]
    sf_kg = summary["lm_state_freeze_audit"].get("kappa_g")
    sf_note = ""
    if sf_kg:
        sf_note = f"\nState-freeze ΔPPL (κ_G): {sf_kg['delta_ppl']['mean_delta']:+.4f} ± {sf_kg['delta_ppl']['half_width_95']:.4f}"
    ax.text(
        0.03,
        0.04,
        f"L3 κ_G − entropy AUC: {l3['mean_delta']*1000:+.1f}±{l3['half_width_95']*1000:.1f} mnats (p={_fmt_p(float(l3['p_two_sided']))}, {'Holm ✓' if l_holm['L3_kappa_vs_entropy_nll_auc'] else 'fail'}){sf_note}",
        transform=ax.transAxes,
        fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_xticks(range(len(l_items)))
    ax.set_xticklabels([x[1] for x in l_items], fontsize=8.4)
    ax.set_xlim(-0.52, len(l_items) - 0.42)
    ax.set_ylabel("Paired Δ Val NLL (milli-nats, ↓ better)", fontsize=9.5)
    ax.set_title("F. Family 2 (LM): Paired 95% Student-t CIs", fontsize=10.5, fontweight="bold")
    lo_y, hi_y = ax.get_ylim()
    ax.set_ylim(lo_y - 0.25 * (hi_y - lo_y), hi_y + 0.24 * (hi_y - lo_y))
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=1.5)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=175, bbox_inches="tight")
    plt.close(fig)


def build_report_markdown(
    maze_rows: List[Dict[str, object]],
    lm_rows: List[Dict[str, object]],
    summary: Dict[str, object],
    fig_name: str,
    maze_json: str,
    lm_json: str,
    tests_json: str,
) -> str:
    mp = summary["maze_primary"]
    mh = summary["maze_holm_0.05"]
    ms = summary["maze_secondary"]
    lp = summary["lm_primary"]
    lh = summary["lm_holm_0.05"]
    ls = summary["lm_secondary"]
    m_seeds = summary["maze_seeds"]
    l_seeds = summary["lm_seeds"]

    def _verdict(test: Dict[str, object], holm_ok: bool) -> str:
        v = str(test["verdict"])
        if v == "supported" and not holm_ok:
            return "nominal only (failed Holm)"
        return v

    lines = [
        f"# Track A Confirmatory Report: Zero-Shot Test-Time Stopping (No Learned Gate, n={len(m_seeds)} Fresh Seeds: {m_seeds[0]}–{m_seeds[-1]})",
        "",
        f"Pre-registration: [`track_a_zeroshot_PREREG.md`](track_a_zeroshot_PREREG.md) (committed prior to all seeds `{m_seeds[0]}–{m_seeds[-1]}`).",
        f"Data: `{maze_json}`, `{lm_json}` | Machine-readable tests: `{tests_json}`.",
        "",
        "## 1. Pre-Registered Primary Verdicts (Within-Checkpoint Paired Student-t, Holm–Bonferroni α = 0.05)",
        "",
        "### Family 1 — Tier 2 ($7\\times 7$ Grid Maze, Anytime Uniform Backbone, $T_{\\max}=8$)",
        "",
        "| ID | Comparison | Dir | n | Paired Δ (95% t-CI) | Two-sided p | Holm | Wins | Target Δ | Verdict |",
        "|---|---|---|---:|---|---:|---|---:|---:|---|",
        f"| **M1** | `kappa_g − delta` ID Exact @ $\\bar{{T}}=3.0$ | `+` | {len(m_seeds)} | {_fmt_ci(mp['M1_kappa_vs_delta_T3'], 2, 'pp')} | {mp['M1_kappa_vs_delta_T3']['p_two_sided']:.4g} | {'reject' if mh['M1_kappa_vs_delta_T3'] else 'fail'} | {mp['M1_kappa_vs_delta_T3']['wins']}/{len(m_seeds)} | 1.0 pp | **{_verdict(mp['M1_kappa_vs_delta_T3'], mh['M1_kappa_vs_delta_T3'])}** |",
        f"| **M2** | `kappa_g − delta` ID AUC $\\bar{{T}}\\in[2,7]$ | `+` | {len(m_seeds)} | {_fmt_ci(mp['M2_kappa_vs_delta_auc'], 2, 'pp')} | {mp['M2_kappa_vs_delta_auc']['p_two_sided']:.4g} | {'reject' if mh['M2_kappa_vs_delta_auc'] else 'fail'} | {mp['M2_kappa_vs_delta_auc']['wins']}/{len(m_seeds)} | 0.5 pp | **{_verdict(mp['M2_kappa_vs_delta_auc'], mh['M2_kappa_vs_delta_auc'])}** |",
        f"| **M3** | `kappa_g − fixed_step` ID AUC $\\bar{{T}}\\in[2,7]$ | `+` | {len(m_seeds)} | {_fmt_ci(mp['M3_kappa_vs_fixed_auc'], 2, 'pp')} | {mp['M3_kappa_vs_fixed_auc']['p_two_sided']:.4g} | {'reject' if mh['M3_kappa_vs_fixed_auc'] else 'fail'} | {mp['M3_kappa_vs_fixed_auc']['wins']}/{len(m_seeds)} | 0.5 pp | **{_verdict(mp['M3_kappa_vs_fixed_auc'], mh['M3_kappa_vs_fixed_auc'])}** |",
        f"| **M4** | `kappa_g − delta` Depth $\\rho(T, d^*)$ @ $\\bar{{T}}=3.0$ | `+` | {len(m_seeds)} | {_fmt_ci(mp['M4_kappa_vs_delta_rho3'], 3)} | {mp['M4_kappa_vs_delta_rho3']['p_two_sided']:.4g} | {'reject' if mh['M4_kappa_vs_delta_rho3'] else 'fail'} | {mp['M4_kappa_vs_delta_rho3']['wins']}/{len(m_seeds)} | 0.150 | **{_verdict(mp['M4_kappa_vs_delta_rho3'], mh['M4_kappa_vs_delta_rho3'])}** |",
        "",
        "### Family 2 — Tier 3 (WikiText-2 Byte Causal LM, Pure 1L-Recurrent Anytime Backbone `0+1L`, $T_{\\max}=6$)",
        "",
        "| ID | Comparison | Dir | n | Paired Δ NLL (95% t-CI) | Two-sided p | Holm | Wins | Target Δ | Verdict |",
        "|---|---|---|---:|---|---:|---|---:|---:|---|",
        f"| **L1** | `kappa_g − delta` Val NLL AUC $\\bar{{T}}\\in[2,5]$ | `−` | {len(l_seeds)} | {_fmt_ci(lp['L1_kappa_vs_delta_nll_auc'], 5, 'nats')} | {lp['L1_kappa_vs_delta_nll_auc']['p_two_sided']:.4g} | {'reject' if lh['L1_kappa_vs_delta_nll_auc'] else 'fail'} | {lp['L1_kappa_vs_delta_nll_auc']['wins']}/{len(l_seeds)} | 0.0005 | **{_verdict(lp['L1_kappa_vs_delta_nll_auc'], lh['L1_kappa_vs_delta_nll_auc'])}** |",
        f"| **L2** | `kappa_g − fixed_step` Val NLL AUC $\\bar{{T}}\\in[2,5]$ | `−` | {len(l_seeds)} | {_fmt_ci(lp['L2_kappa_vs_fixed_nll_auc'], 5, 'nats')} | {lp['L2_kappa_vs_fixed_nll_auc']['p_two_sided']:.4g} | {'reject' if lh['L2_kappa_vs_fixed_nll_auc'] else 'fail'} | {lp['L2_kappa_vs_fixed_nll_auc']['wins']}/{len(l_seeds)} | 0.0005 | **{_verdict(lp['L2_kappa_vs_fixed_nll_auc'], lh['L2_kappa_vs_fixed_nll_auc'])}** |",
        f"| **L3** | `kappa_g − entropy` Val NLL AUC $\\bar{{T}}\\in[2,5]$ | `−` | {len(l_seeds)} | {_fmt_ci(lp['L3_kappa_vs_entropy_nll_auc'], 4, 'nats')} | {lp['L3_kappa_vs_entropy_nll_auc']['p_two_sided']:.4g} | {'reject' if lh['L3_kappa_vs_entropy_nll_auc'] else 'fail'} | {lp['L3_kappa_vs_entropy_nll_auc']['wins']}/{len(l_seeds)} | 0.0100 | **{_verdict(lp['L3_kappa_vs_entropy_nll_auc'], lh['L3_kappa_vs_entropy_nll_auc'])}** |",
        f"| **L4** | `kappa_g − delta` Val NLL @ $\\bar{{T}}=3.0$ | `−` | {len(l_seeds)} | {_fmt_ci(lp['L4_kappa_vs_delta_nll_T3'], 5, 'nats')} | {lp['L4_kappa_vs_delta_nll_T3']['p_two_sided']:.4g} | {'reject' if lh['L4_kappa_vs_delta_nll_T3'] else 'fail'} | {lp['L4_kappa_vs_delta_nll_T3']['wins']}/{len(l_seeds)} | 0.0005 | **{_verdict(lp['L4_kappa_vs_delta_nll_T3'], lh['L4_kappa_vs_delta_nll_T3'])}** |",
        "",
        f"![Track A Zero-Shot Test-Time Stopping Pareto Frontiers & Paired Verdicts]({fig_name})",
        "",
        "## 2. Full Rule-by-Rule Summary Tables (Mean ± SD, 95% Student-t Half-Width)",
        "",
        "### Tier 2 Maze ($7\\times 7$, 160K params)",
        "",
        "| Rule | Category | Exact @ T=3.0 (%) | AUC [2,7] (%) | Depth ρ @ T=3.0 | AUC @ Passes (m=1) | AUC @ Passes (m=2) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    maze_order = [
        ("oracle", "Ceiling"),
        ("max_cell_entropy", "Readout"),
        ("entropy", "Readout"),
        ("logit_kl", "Readout"),
        ("fixed_step", "Static"),
        ("kappa_g", "Hidden J_G"),
        ("kappa_g_rel", "Hidden J_G"),
        ("kappa_g_smooth_rho", "Hidden J_G"),
        ("max_cell_kappa_g", "Hidden J_G"),
        ("kappa_g_contractive", "Hidden J_G"),
        ("max_cell_delta", "Hidden δ"),
        ("delta", "Hidden δ"),
        ("random_exit", "Control"),
    ]
    for rn, cat in maze_order:
        t3 = [r["id_rules"][rn]["at_budget"]["3.0"]["metric_at_steps"] for r in maze_rows if r["id_rules"][rn]["at_budget"]["3.0"]["metric_at_steps"] is not None]  # type: ignore[index]
        auc = [r["id_rules"][rn]["auc_steps"] for r in maze_rows if r["id_rules"][rn]["auc_steps"] is not None]  # type: ignore[index]
        rho = [r["id_rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] for r in maze_rows if r["id_rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] is not None]  # type: ignore[index]
        p1 = [r["id_rules"][rn]["auc_core_passes"] for r in maze_rows if r["id_rules"][rn]["auc_core_passes"] is not None]  # type: ignore[index]
        p2 = [r["id_rules"][rn]["auc_core_passes_m2"] for r in maze_rows if r["id_rules"][rn]["auc_core_passes_m2"] is not None]  # type: ignore[index]
        n_tot = len(maze_rows)
        lines.append(
            f"| `{rn}` | {cat} | {_fmt_mean_sd(t3, 2, 100, n_tot)} | {_fmt_mean_sd(auc, 2, 100, n_tot)} | "
            f"{_fmt_mean_sd(rho, 3, 1, n_tot)} | {_fmt_mean_sd(p1, 2, 100, n_tot)} | {_fmt_mean_sd(p2, 2, 100, n_tot)} |"
        )

    lines += [
        "",
        "### Tier 3 WikiText-2 Byte Causal LM (`0+1L`, 987,905 params)",
        "",
        "| Rule | Category | Val PPL @ T=3.0 ↓ | AUC PPL [2,5] ↓ | Surp ρ @ T=3.0 | AUC PPL @ Passes (m=1) ↓ | AUC PPL @ Passes (m=2) ↓ |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    lm_order = [
        ("oracle", "Ceiling"),
        ("logit_kl", "Readout"),
        ("kappa_g", "Hidden J_G"),
        ("fixed_step", "Static"),
        ("kappa_g_rel", "Hidden J_G"),
        ("delta", "Hidden δ"),
        ("abs_rayleigh_g", "Hidden J_G"),
        ("random_exit", "Control"),
        ("entropy", "Readout"),
    ]
    for rn, cat in lm_order:
        t3 = [math.exp(r["rules"][rn]["at_budget"]["3.0"]["metric_at_steps"]) for r in lm_rows if r["rules"][rn]["at_budget"]["3.0"]["metric_at_steps"] is not None]  # type: ignore[index]
        auc = [math.exp(r["rules"][rn]["auc_steps"]) for r in lm_rows if r["rules"][rn]["auc_steps"] is not None]  # type: ignore[index]
        rho = [r["rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] for r in lm_rows if r["rules"][rn]["at_budget"]["3.0"]["difficulty_spearman"] is not None]  # type: ignore[index]
        p1 = [math.exp(r["rules"][rn]["auc_core_passes"]) for r in lm_rows if r["rules"][rn]["auc_core_passes"] is not None]  # type: ignore[index]
        p2 = [math.exp(r["rules"][rn]["auc_core_passes_m2"]) for r in lm_rows if r["rules"][rn]["auc_core_passes_m2"] is not None]  # type: ignore[index]
        n_tot = len(lm_rows)
        lines.append(
            f"| `{rn}` | {cat} | {_fmt_mean_sd(t3, 3, 1, n_tot)} | {_fmt_mean_sd(auc, 3, 1, n_tot)} | "
            f"{_fmt_mean_sd(rho, 3, 1, n_tot)} | {_fmt_mean_sd(p1, 3, 1, n_tot)} | {_fmt_mean_sd(p2, 3, 1, n_tot)} |"
        )

    lines += [
        "",
        "## 3. Mandatory Secondary & Systems Audits",
        "",
        "### FLOP-Adjusted Systems Reality Check (Charging Exact Direct-$G$ FD Probe Passes)",
        f"- **Maze `kappa_g − fixed_step` AUC @ Core Passes ($m=1$ / $m=2$):** {_fmt_ci(ms['sec_kg_vs_fixed_flops_m1_auc'], 2, 'pp')} / {_fmt_ci(ms['sec_kg_vs_fixed_flops_m2_auc'], 2, 'pp')}.",
        f"- **LM `kappa_g − fixed_step` Val NLL AUC @ Core Passes ($m=1$ / $m=2$):** {_fmt_ci(ls['sec_kappa_vs_fixed_flops_m1_nll_auc'], 4, 'nats')} / {_fmt_ci(ls['sec_kappa_vs_fixed_flops_m2_nll_auc'], 4, 'nats')}.",
        "",
        "### Readout-Head & Alternative $J_G$ Audits",
        f"- **Maze `max_cell_entropy − fixed_step` @ T=3.0:** {_fmt_ci(ms['sec_max_ent_vs_fixed_T3'], 2, 'pp')} (p={ms['sec_max_ent_vs_fixed_T3']['p_two_sided']:.4g}).",
        f"- **Maze `logit_kl − fixed_step` AUC [2,7]:** {_fmt_ci(ms['sec_logit_kl_vs_fixed_auc'], 2, 'pp')} (p={ms['sec_logit_kl_vs_fixed_auc']['p_two_sided']:.4g}).",
        f"- **Maze `max_cell_kappa_g − delta` AUC [2,7]:** {_fmt_ci(ms['sec_max_kg_vs_delta_auc'], 2, 'pp')} (p={ms['sec_max_kg_vs_delta_auc']['p_two_sided']:.4g}).",
        f"- **Maze `kappa_g_smooth_rho − kappa_g` AUC [2,7]:** {_fmt_ci(ms['sec_smooth_rho_vs_kg_auc'], 2, 'pp')} (p={ms['sec_smooth_rho_vs_kg_auc']['p_two_sided']:.4g}).",
        f"- **LM `kappa_g − delta` / `fixed` / `entropy` AUC PPL:** {_fmt_ci(ls['sec_kappa_vs_delta_ppl_auc'], 4)} / {_fmt_ci(ls['sec_kappa_vs_fixed_ppl_auc'], 4)} / {_fmt_ci(ls['sec_kappa_vs_entropy_ppl_auc'], 4)}.",
        f"- **LM `logit_kl − fixed_step` / `logit_kl − kappa_g` Val NLL AUC:** {_fmt_ci(ls['sec_logit_kl_vs_fixed_nll_auc'], 5, 'nats')} / {_fmt_ci(ls['sec_logit_kl_vs_kappa_nll_auc'], 5, 'nats')}.",
        "",
        "### True Causal State-Freeze Audit (Tier 3 LM at $\\bar{T} \\approx 3.0$)",
        "",
        "| Rule | n | Freeze Mean Steps | Freeze PPL ↓ | Indep. Readout PPL ↓ | Paired Δ PPL (Freeze − Indep) |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for rn, sf in summary["lm_state_freeze_audit"].items():
        lines.append(
            f"| `{rn}` | {sf['n']} | {sf['mean_freeze_steps']:.3f} | {sf['mean_freeze_ppl']:.4f} | "
            f"{sf['mean_indep_ppl']:.4f} | {_fmt_ci(sf['delta_ppl'], 4)} |"
        )

    # Backbone mean step progressions
    m_steps = [round(statistics.mean(r["id_step_exact"][t] for r in maze_rows) * 100, 2) for t in range(len(maze_rows[0]["id_step_exact"]))]  # type: ignore[index]
    m_kg = [round(statistics.mean(r["id_step_kappa_g"][t] for r in maze_rows), 4) for t in range(len(maze_rows[0]["id_step_kappa_g"]))]  # type: ignore[index]
    m_rq = [round(statistics.mean(r["id_step_rayleigh_g"][t] for r in maze_rows), 4) for t in range(len(maze_rows[0]["id_step_rayleigh_g"]))]  # type: ignore[index]
    l_ppls = [round(statistics.mean(r["val_step_ppl"][t] for r in lm_rows), 3) for t in range(len(lm_rows[0]["val_step_ppl"]))]  # type: ignore[index]
    l_kg = [round(statistics.mean(r["val_step_kappa_g"][t] for r in lm_rows), 4) for t in range(len(lm_rows[0]["val_step_kappa_g"]))]  # type: ignore[index]
    l_rq = [round(statistics.mean(r["val_step_rayleigh_g"][t] for r in lm_rows), 4) for t in range(len(lm_rows[0]["val_step_rayleigh_g"]))]  # type: ignore[index]

    lines += [
        "",
        "## 4. Anytime Backbone Trajectories (15-Seed Means)",
        "",
        f"- **Maze ID Exact Match (steps 1→8):** `{m_steps}` (%)",
        f"- **Maze Direct-$G$ $\\kappa_G^{{(t)}}$ / $\\rho_G^{{(t)}}$:** `{m_kg}` ({m_kg[0]/max(m_kg[-1],1e-6):.1f}× range) / `{m_rq}`",
        f"- **LM Val PPL (steps 1→6):** `{l_ppls}`",
        f"- **LM Direct-$G$ $\\kappa_G^{{(t)}}$ / $\\rho_G^{{(t)}}$:** `{l_kg}` ({l_kg[0]/max(l_kg[-1],1e-6):.1f}× range) / `{l_rq}`",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze Track A zero-shot stopping 15-seed studies.")
    p.add_argument("--maze-json", required=True)
    p.add_argument("--lm-json", required=True)
    p.add_argument("--out-md", required=True)
    p.add_argument("--out-fig", required=True)
    p.add_argument("--out-tests-json", required=True)
    args = p.parse_args(argv)

    maze_rows = json.loads(Path(args.maze_json).read_text())
    lm_rows = json.loads(Path(args.lm_json).read_text())
    # Refuse before writing anything: legacy rows would silently reproduce the dense-sweep m=2 numbers
    require_sparse_cadence_curves(args.maze_json, maze_rows)
    require_sparse_cadence_curves(args.lm_json, lm_rows)
    summary = compute_track_a_tests(maze_rows, lm_rows)

    out_tests = Path(args.out_tests_json)
    out_tests.parent.mkdir(parents=True, exist_ok=True)
    out_tests.write_text(json.dumps(summary, indent=2))

    render_figure(maze_rows, lm_rows, summary, Path(args.out_fig))

    md = build_report_markdown(
        maze_rows=maze_rows,
        lm_rows=lm_rows,
        summary=summary,
        fig_name=Path(args.out_fig).name,
        maze_json=args.maze_json,
        lm_json=args.lm_json,
        tests_json=args.out_tests_json,
    )
    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md)
    print(f"Wrote Track A report to {out_md}, figure to {args.out_fig}, JSON to {out_tests}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
