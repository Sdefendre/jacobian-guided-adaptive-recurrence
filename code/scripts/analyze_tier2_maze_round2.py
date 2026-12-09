#!/usr/bin/env python3
"""Pre-registered paired Student-t analysis and figure generator for Tier 2 Maze Round 2 (15 fresh seeds)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Reuse exact Student-t critical value and power helpers from Tier 1 analysis
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from analyze_tier1_round4 import required_n
from compare_tier1_arms import t_critical


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta function I_x(a, b) (Numerical Recipes)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student-t distribution without SciPy."""
    if df < 1:
        return float("nan")
    if math.isinf(t_stat):
        return 0.0
    x = df / (df + t_stat * t_stat)
    return _reg_inc_beta(0.5 * df, 0.5, x)


def paired_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    seeds: Sequence[int],
    direction: str = "+",
    target_delta: Optional[float] = None,
) -> Dict[str, object]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = t_critical(n - 1) if n > 1 else float("nan")
    hw = t_crit * se_d if n > 1 else float("nan")
    lo, hi = mean_d - hw, mean_d + hw
    t_stat = mean_d / se_d if se_d > 0 else (math.copysign(float("inf"), mean_d) if mean_d != 0 else 0.0)
    p_val = student_t_two_sided_p(t_stat, n - 1) if n > 1 else float("nan")
    wins = sum(1 for d in diffs if (d > 0 if direction == "+" else d < 0))
    ties = sum(1 for d in diffs if d == 0)

    if direction == "+":
        if lo > 0:
            verdict = "supported"
        elif hi < 0:
            verdict = "contradicted"
        else:
            if target_delta is not None and hw > target_delta:
                verdict = "not resolved — underpowered null"
            elif target_delta is not None:
                verdict = "not resolved — null within target margin"
            else:
                verdict = "not resolved"
    else:
        if hi < 0:
            verdict = "supported"
        elif lo > 0:
            verdict = "contradicted"
        else:
            if target_delta is not None and hw > target_delta:
                verdict = "not resolved — underpowered null"
            elif target_delta is not None:
                verdict = "not resolved — null within target margin"
            else:
                verdict = "not resolved"

    req_n = required_n(sd_d, target_delta) if (target_delta is not None and sd_d > 0) else None
    return {
        "n": n,
        "seeds": list(seeds),
        "mean_a": statistics.mean(vals_a),
        "mean_b": statistics.mean(vals_b),
        "mean_delta": mean_d,
        "sd_delta": sd_d,
        "se_delta": se_d,
        "half_width_95": hw,
        "ci_low": lo,
        "ci_high": hi,
        "t_stat": t_stat,
        "p_two_sided": p_val,
        "wins": wins,
        "ties": ties,
        "target_delta": target_delta,
        "required_n_80pct": req_n,
        "verdict": verdict,
        "per_seed_delta": {str(s): d for s, d in zip(seeds, diffs)},
    }


def holm_bonferroni(p_values: Dict[str, float], alpha: float = 0.05) -> Dict[str, bool]:
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    rejected: Dict[str, bool] = {}
    still_rejecting = True
    for rank, (name, p) in enumerate(ordered):
        thresh = alpha / (m - rank)
        if still_rejecting and p <= thresh:
            rejected[name] = True
        else:
            still_rejecting = False
            rejected[name] = False
    return rejected


def _fmt_ci(res: Dict[str, object], dec: int = 2, unit: str = "") -> str:
    m = float(res["mean_delta"])
    hw = float(res["half_width_95"])
    lo = float(res["ci_low"])
    hi = float(res["ci_high"])
    u = f" {unit}" if unit else ""
    return f"{m:+.{dec}f} ± {hw:.{dec}f}{u} ([{lo:+.{dec}f}, {hi:+.{dec}f}])"


def render_figure(
    tests: Dict[str, Dict[str, object]],
    by_mode: Dict[str, Dict[int, Dict]],
    seeds: List[int],
    out_fig: Path,
    pilot_diag_path: Optional[Path] = None,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    def plot_paired_panel(ax, keys_labels_colors, ylabel, title, unit=""):
        ax.axhline(0.0, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.7)
        xs = np.arange(len(keys_labels_colors))
        for idx, (k, lbl, col) in enumerate(keys_labels_colors):
            t = tests[k]
            diffs = [t["per_seed_delta"][str(s)] for s in seeds]
            jitter = np.linspace(-0.18, 0.18, len(diffs))
            ax.scatter(
                idx + jitter,
                diffs,
                color=col,
                alpha=0.58,
                s=28,
                zorder=3,
                edgecolors="#ffffff",
                linewidth=0.4,
            )
            ax.errorbar(
                idx,
                t["mean_delta"],
                yerr=t["half_width_95"],
                fmt="D",
                color=col,
                markersize=7.5,
                capsize=5,
                elinewidth=2.2,
                capthick=1.8,
                zorder=4,
            )
            ax.text(
                idx,
                max(max(diffs), t["ci_high"]) + (max(abs(min(diffs)), abs(max(diffs)), 0.05) * 0.10),
                f"{t['mean_delta']:+.2f}±{t['half_width_95']:.2f}{unit}\np={t['p_two_sided']:.3f} ({t['wins']}/{t['n']})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([x[1] for x in keys_labels_colors], fontsize=9.0)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        # Add generous top headroom for text labels
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.16 * (hi_y - lo_y))

    # Panel A: Primary H1a / H1b (ID Exact Match)
    plot_paired_panel(
        axes[0, 0],
        [
            ("H1a_id_vs_random", "H1a: jgar_v2_fd − random_probe", "#1e3a8a"),
            ("H1b_id_vs_residual", "H1b: jgar_v2_fd − residual_only", "#0f766e"),
        ],
        ylabel="Paired Δ ID Exact-Match (pp)",
        title=f"A. Primary H1: ID Exact-Match (n={len(seeds)} Fresh Seeds, 95% t-CI)",
        unit=" pp",
    )

    # Panel B: Primary H2a / H2b (Depth Spearman rho)
    plot_paired_panel(
        axes[0, 1],
        [
            ("H2a_rho_vs_random", "H2a: jgar_v2_fd − random_probe", "#1e3a8a"),
            ("H2b_rho_vs_residual", "H2b: jgar_v2_fd − residual_only", "#0f766e"),
        ],
        ylabel="Paired Δ Depth Spearman ρ",
        title=f"B. Primary H2: Depth Alignment ρ (n={len(seeds)} Fresh Seeds, 95% t-CI)",
        unit="",
    )

    # Panel C: Secondary OOD Exact-Match & Compute-Match Steps
    plot_paired_panel(
        axes[1, 0],
        [
            ("sec_ood_vs_random", "OOD: v2_fd − random", "#2563eb"),
            ("sec_ood_vs_residual", "OOD: v2_fd − residual", "#0d9488"),
        ],
        ylabel="Paired Δ OOD Exact-Match (pp)",
        title="C. Secondary: OOD Exact-Match (Paths 9–14, 95% t-CI)",
        unit=" pp",
    )

    # Panel D: Direct-G FD trajectory (cancellation floor verification!)
    ax = axes[1, 1]
    kg_traj = [statistics.mean(by_mode["jgar_v2_fd"][s]["id"]["trajectory_kappa"][t] for s in seeds) for t in range(8)]
    rg_traj = [statistics.mean(by_mode["jgar_v2_fd"][s]["id"]["trajectory_rayleigh"][t] for s in seeds) for t in range(8)]
    steps = list(range(1, 9))
    ax.axhline(0.0, color="#475569", linewidth=0.9, alpha=0.6)
    ax.plot(steps, kg_traj, "-s", color="#0f766e", linewidth=2.4, markersize=5.5, label=r"Round 2 direct-$G$ FD $\kappa_G^{(t)}$ (n=15)")
    ax.plot(steps, rg_traj, "-d", color="#1e3a8a", linewidth=2.2, markersize=5.2, label=r"Round 2 direct-$G$ FD signed $\rho_G^{(t)}$ (n=15)")

    if pilot_diag_path is not None and pilot_diag_path.exists():
        pilot_rows = json.loads(pilot_diag_path.read_text())
        old_fd = [r["id"]["trajectory_kappa"] for r in pilot_rows if r["mode"] == "jgar_v2_fd"]
        exact_jvp = [r["id"]["trajectory_kappa"] for r in pilot_rows if r["mode"] == "jgar_v2_dir"]
        if old_fd:
            ax.plot(
                steps,
                [statistics.mean(col) for col in zip(*old_fd)],
                "--^",
                color="#d97706",
                linewidth=1.7,
                markersize=4.5,
                alpha=0.85,
                label=r"Issue #5 old $F$-FD $\kappa_G$ (~0.10 floor)",
            )
        if exact_jvp:
            ax.plot(
                steps,
                [statistics.mean(col) for col in zip(*exact_jvp)],
                ":o",
                color="#334155",
                linewidth=1.7,
                markersize=4.5,
                alpha=0.85,
                label=r"Issue #5 exact JVP $\kappa_G$ (0.047)",
            )
    ax.set_xlabel("Recurrent Step $t$", fontsize=9.5)
    ax.set_ylabel("Probe Magnitude", fontsize=9.5)
    ax.set_title("D. Direct-$G$ FD Eliminates fp32 Cancellation Floor", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.8, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="best")
    ax.grid(alpha=0.25)

    plt.tight_layout(pad=1.6)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze Tier 2 Maze Round 2 pre-registered 15-seed study.")
    p.add_argument("--input-json", required=True)
    p.add_argument("--out-md", required=True)
    p.add_argument("--out-fig", required=True)
    p.add_argument("--out-tests-json", required=True)
    p.add_argument("--pilot-diag-json", default="experiments/tier2_maze_v2_diag_only.json")
    args = p.parse_args(argv)

    rows = json.loads(Path(args.input_json).read_text())
    by_mode: Dict[str, Dict[int, Dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], {})[int(r["seed"])] = r

    required_modes = ("residual_only", "random_probe", "jgar_v2_fd")
    for m in required_modes:
        if m not in by_mode:
            raise ValueError(f"Missing required mode '{m}' in {args.input_json}")
    seeds = sorted(set(by_mode["residual_only"]) & set(by_mode["random_probe"]) & set(by_mode["jgar_v2_fd"]))
    if not seeds:
        raise ValueError("No overlapping seeds across required modes")

    def extract(mode: str, split: str, key: str, scale: float = 1.0) -> List[float]:
        return [float(by_mode[mode][s][split][key]) * scale for s in seeds]

    tests: Dict[str, Dict[str, object]] = {
        "H1a_id_vs_random": paired_test(
            extract("jgar_v2_fd", "id", "exact_match", 100.0),
            extract("random_probe", "id", "exact_match", 100.0),
            seeds,
            direction="+",
            target_delta=1.5,
        ),
        "H1b_id_vs_residual": paired_test(
            extract("jgar_v2_fd", "id", "exact_match", 100.0),
            extract("residual_only", "id", "exact_match", 100.0),
            seeds,
            direction="+",
            target_delta=2.0,
        ),
        "H2a_rho_vs_random": paired_test(
            extract("jgar_v2_fd", "id", "depth_spearman", 1.0),
            extract("random_probe", "id", "depth_spearman", 1.0),
            seeds,
            direction="+",
            target_delta=0.07,
        ),
        "H2b_rho_vs_residual": paired_test(
            extract("jgar_v2_fd", "id", "depth_spearman", 1.0),
            extract("residual_only", "id", "depth_spearman", 1.0),
            seeds,
            direction="+",
            target_delta=0.10,
        ),
        "sec_ood_vs_random": paired_test(
            extract("jgar_v2_fd", "ood", "exact_match", 100.0),
            extract("random_probe", "ood", "exact_match", 100.0),
            seeds,
            direction="+",
            target_delta=5.0,
        ),
        "sec_ood_vs_residual": paired_test(
            extract("jgar_v2_fd", "ood", "exact_match", 100.0),
            extract("residual_only", "ood", "exact_match", 100.0),
            seeds,
            direction="+",
            target_delta=5.0,
        ),
        "sec_cell_vs_random": paired_test(
            extract("jgar_v2_fd", "id", "cell_accuracy", 100.0),
            extract("random_probe", "id", "cell_accuracy", 100.0),
            seeds,
            direction="+",
        ),
        "sec_cell_vs_residual": paired_test(
            extract("jgar_v2_fd", "id", "cell_accuracy", 100.0),
            extract("residual_only", "id", "cell_accuracy", 100.0),
            seeds,
            direction="+",
        ),
        "sec_steps_vs_random": paired_test(
            extract("jgar_v2_fd", "id", "mean_steps", 1.0),
            extract("random_probe", "id", "mean_steps", 1.0),
            seeds,
            direction="+",
        ),
        "sec_steps_vs_residual": paired_test(
            extract("jgar_v2_fd", "id", "mean_steps", 1.0),
            extract("residual_only", "id", "mean_steps", 1.0),
            seeds,
            direction="+",
        ),
    }

    holm = holm_bonferroni(
        {k: float(tests[k]["p_two_sided"]) for k in ("H1a_id_vs_random", "H1b_id_vs_residual", "H2a_rho_vs_random", "H2b_rho_vs_residual")}
    )

    pilot_path = Path(args.pilot_diag_json) if args.pilot_diag_json else None
    render_figure(tests, by_mode, seeds, Path(args.out_fig), pilot_diag_path=pilot_path)

    # Save machine-readable paired tests JSON
    out_tests_path = Path(args.out_tests_json)
    out_tests_path.parent.mkdir(parents=True, exist_ok=True)
    out_tests_path.write_text(json.dumps({"seeds": seeds, "holm_bonferroni_0.05": holm, "tests": tests}, indent=2))

    # Build markdown report
    def arm_fmt(vals: List[float], dec: int = 2) -> str:
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        hw = t_critical(len(vals) - 1) * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return f"{m:.{dec}f} ± {sd:.{dec}f} (95% ±{hw:.{dec}f})"

    kg_traj = [round(statistics.mean(by_mode["jgar_v2_fd"][s]["id"]["trajectory_kappa"][t] for s in seeds), 4) for t in range(8)]
    rg_traj = [round(statistics.mean(by_mode["jgar_v2_fd"][s]["id"]["trajectory_rayleigh"][t] for s in seeds), 4) for t in range(8)]
    step_flag_rand = "NOT compute-matched (|ΔT| > 0.25)" if abs(float(tests["sec_steps_vs_random"]["mean_delta"])) > 0.25 else "compute-matched (|ΔT| ≤ 0.25)"
    step_flag_res = "NOT compute-matched (|ΔT| > 0.25)" if abs(float(tests["sec_steps_vs_residual"]["mean_delta"])) > 0.25 else "compute-matched (|ΔT| ≤ 0.25)"

    lines = [
        f"# Tier 2 Maze (7×7) v0.2 `gated` J_G Confirmatory Study — Report (n={len(seeds)} Fresh Seeds: {seeds[0]}–{seeds[-1]})",
        "",
        "Pre-registration: [`tier2_maze_v2_round2_PREREG.md`](tier2_maze_v2_round2_PREREG.md) (committed prior to all runs).",
        f"Data: `{args.input_json}` | Machine-readable tests: `{args.out_tests_json}`.",
        "",
        "## Primary Pre-Registered Verdicts",
        "",
        "Decision rule: **supported** iff two-sided paired 95% Student-t interval excludes zero in the predicted (`+`) direction; **contradicted** iff it excludes zero in the opposite direction; otherwise **not resolved** (sub-labelled *underpowered null* if achieved 95% HW exceeds pre-declared target Δ, else *null within target margin*).",
        "",
        "| Hypothesis | n | Paired Δ (95% t-CI) | Two-sided p | Holm (α=0.05) | Wins | Target Δ | Verdict |",
        "|---|---:|---|---:|---|---:|---:|---|",
        f"| **H1a** `jgar_v2_fd − random_probe` ID exact | {len(seeds)} | {_fmt_ci(tests['H1a_id_vs_random'], 2, 'pp')} | {tests['H1a_id_vs_random']['p_two_sided']:.4f} | {'reject' if holm['H1a_id_vs_random'] else 'fail'} | {tests['H1a_id_vs_random']['wins']}/{len(seeds)} | 1.5 pp | **{tests['H1a_id_vs_random']['verdict']}** |",
        f"| **H1b** `jgar_v2_fd − residual_only` ID exact | {len(seeds)} | {_fmt_ci(tests['H1b_id_vs_residual'], 2, 'pp')} | {tests['H1b_id_vs_residual']['p_two_sided']:.4f} | {'reject' if holm['H1b_id_vs_residual'] else 'fail'} | {tests['H1b_id_vs_residual']['wins']}/{len(seeds)} | 2.0 pp | **{tests['H1b_id_vs_residual']['verdict']}** |",
        f"| **H2a** `jgar_v2_fd − random_probe` Depth ρ | {len(seeds)} | {_fmt_ci(tests['H2a_rho_vs_random'], 3)} | {tests['H2a_rho_vs_random']['p_two_sided']:.4f} | {'reject' if holm['H2a_rho_vs_random'] else 'fail'} | {tests['H2a_rho_vs_random']['wins']}/{len(seeds)} | 0.070 | **{tests['H2a_rho_vs_random']['verdict']}** |",
        f"| **H2b** `jgar_v2_fd − residual_only` Depth ρ | {len(seeds)} | {_fmt_ci(tests['H2b_rho_vs_residual'], 3)} | {tests['H2b_rho_vs_residual']['p_two_sided']:.4f} | {'reject' if holm['H2b_rho_vs_residual'] else 'fail'} | {tests['H2b_rho_vs_residual']['wins']}/{len(seeds)} | 0.100 | **{tests['H2b_rho_vs_residual']['verdict']}** |",
        "",
        f"![Tier 2 Maze Round 2 Paired Confirmatory Results]({Path(args.out_fig).name})",
        "",
        "## Per-Arm Summary (Mean ± SD, with 95% Student-t Half-Width)",
        "",
        "| Mode (`gated`, 160,622 params) | ID Exact (%) | OOD Exact (%) | ID Cell (%) | Mean Steps (ID) | Depth Spearman ρ | Train s / seed |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in required_modes:
        lines.append(
            f"| `{m}` | "
            f"{arm_fmt(extract(m, 'id', 'exact_match', 100.0), 2)} | "
            f"{arm_fmt(extract(m, 'ood', 'exact_match', 100.0), 2)} | "
            f"{arm_fmt(extract(m, 'id', 'cell_accuracy', 100.0), 2)} | "
            f"{arm_fmt(extract(m, 'id', 'mean_steps', 1.0), 3)} | "
            f"{arm_fmt(extract(m, 'id', 'depth_spearman', 1.0), 3)} | "
            f"{statistics.mean(float(by_mode[m][s]['train_seconds']) for s in seeds):.1f} |"
        )

    lines += [
        "",
        "## Secondary Metrics & Compute-Match Audit",
        "",
        f"- **Compute-match vs `random_probe`:** ΔE[T] = {_fmt_ci(tests['sec_steps_vs_random'], 3, 'steps')} → **{step_flag_rand}**.",
        f"- **Compute-match vs `residual_only`:** ΔE[T] = {_fmt_ci(tests['sec_steps_vs_residual'], 3, 'steps')} → **{step_flag_res}**.",
        f"- **Secondary OOD Exact vs `random_probe`:** {_fmt_ci(tests['sec_ood_vs_random'], 2, 'pp')} (p={tests['sec_ood_vs_random']['p_two_sided']:.4f}, wins {tests['sec_ood_vs_random']['wins']}/{len(seeds)}).",
        f"- **Secondary OOD Exact vs `residual_only`:** {_fmt_ci(tests['sec_ood_vs_residual'], 2, 'pp')} (p={tests['sec_ood_vs_residual']['p_two_sided']:.4f}, wins {tests['sec_ood_vs_residual']['wins']}/{len(seeds)}).",
        f"- **Secondary ID Cell Acc vs `random_probe` / `residual_only`:** {_fmt_ci(tests['sec_cell_vs_random'], 3, 'pp')} / {_fmt_ci(tests['sec_cell_vs_residual'], 3, 'pp')}.",
        "",
        "## Direct-G FD Cancellation-Floor Verification (15-Seed Mean Trajectories)",
        "",
        f"- **Direct-$G$ FD $\\kappa_G^{{(t)}}$ (steps 1→8):** `{kg_traj}` (dynamic range: **{kg_traj[0]/max(kg_traj[-1], 1e-6):.1f}×**, step-8 = `{kg_traj[-1]:.4f}` vs Issue #5 old F-FD floor `0.1010` and exact JVP `0.0470`).",
        f"- **Direct-$G$ FD signed $\\rho_G^{{(t)}}$ (steps 1→8):** `{rg_traj}`.",
        "",
        "## Per-Seed Raw Table",
        "",
        "| Seed | `residual_only` ID% (ρ) | `random_probe` ID% (ρ) | `jgar_v2_fd` ID% (ρ) | ΔID vs rand | ΔID vs res | Δρ vs rand | Δρ vs res |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in seeds:
        r_res = by_mode["residual_only"][s]["id"]
        r_rnd = by_mode["random_probe"][s]["id"]
        r_v2 = by_mode["jgar_v2_fd"][s]["id"]
        lines.append(
            f"| {s} | {r_res['exact_match']*100:.1f}% ({r_res['depth_spearman']:+.3f}) | "
            f"{r_rnd['exact_match']*100:.1f}% ({r_rnd['depth_spearman']:+.3f}) | "
            f"{r_v2['exact_match']*100:.1f}% ({r_v2['depth_spearman']:+.3f}) | "
            f"{(r_v2['exact_match']-r_rnd['exact_match'])*100:+.1f} | "
            f"{(r_v2['exact_match']-r_res['exact_match'])*100:+.1f} | "
            f"{(r_v2['depth_spearman']-r_rnd['depth_spearman']):+.3f} | "
            f"{(r_v2['depth_spearman']-r_res['depth_spearman']):+.3f} |"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {out_md}, figure to {args.out_fig}, JSON to {args.out_tests_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
