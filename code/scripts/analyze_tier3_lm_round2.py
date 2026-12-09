#!/usr/bin/env python3
"""Pre-registered paired Student-t analysis and figure generator for Tier 3 WikiText-2 LM Round 2 (15 fresh seeds)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from analyze_tier2_maze_round2 import _fmt_ci, holm_bonferroni, paired_test
from compare_tier1_arms import t_critical


def render_figure(
    tests: Dict[str, Dict[str, object]],
    by_mode: Dict[str, Dict[int, Dict]],
    seeds: List[int],
    out_fig: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.6), dpi=170)
    fig.patch.set_facecolor("#ffffff")

    def plot_paired_panel(ax, keys_labels_colors, ylabel, title, unit="", dec=2):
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
            span = max(abs(min(diffs)), abs(max(diffs)), abs(float(t["ci_high"])), abs(float(t["ci_low"])), 0.04)
            ax.text(
                idx,
                max(max(diffs), float(t["ci_high"])) + span * 0.12,
                f"{t['mean_delta']:+.{dec}f}±{t['half_width_95']:.{dec}f}{unit}\np={t['p_two_sided']:.4f} ({t['wins']}/{t['n']})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#0f172a",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([x[1] for x in keys_labels_colors], fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        lo_y, hi_y = ax.get_ylim()
        ax.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.18 * (hi_y - lo_y))

    # Panel A: Primary H1a / H1b (Validation PPL, lower is better)
    plot_paired_panel(
        axes[0, 0],
        [
            ("H1a_ppl_vs_random", "H1a: jgar_v2_fd − random_probe", "#1e3a8a"),
            ("H1b_ppl_vs_residual", "H1b: jgar_v2_fd − residual_only", "#0f766e"),
        ],
        ylabel="Paired Δ Val Perplexity (↓ better)",
        title=f"A. Primary H1: Validation PPL (n={len(seeds)} Fresh Seeds, 95% t-CI)",
        unit="",
        dec=3,
    )

    # Panel B: Primary H2a / H2b (Compute-Surprisal Alignment rho(E[T], surp))
    plot_paired_panel(
        axes[0, 1],
        [
            ("H2a_step_surp_vs_random", "H2a: jgar_v2_fd − random_probe", "#1e3a8a"),
            ("H2b_step_surp_vs_residual", "H2b: jgar_v2_fd − residual_only", "#0f766e"),
        ],
        ylabel="Paired Δ ρ(E[T], surprisal) (↑ better)",
        title=f"B. Primary H2: Compute–Surprisal Alignment (n={len(seeds)}, 95% t-CI)",
        unit="",
        dec=3,
    )

    # Panel C: Primary H3 (Intrinsic Diagnostic Signal rho(kappa_G, surp)) + Secondary Steps
    plot_paired_panel(
        axes[1, 0],
        [
            ("H3_kappa_surp_vs_random", "H3: Δρ(κ_G, surp) vs random", "#0f766e"),
            ("sec_steps_vs_random", "Sec: ΔE[T] vs random (steps)", "#d97706"),
        ],
        ylabel="Paired Difference",
        title="C. Primary H3 (Intrinsic κ_G Signal) & Secondary ΔE[T]",
        unit="",
        dec=3,
    )

    # Panel D: 15-seed mean step-wise kappa_G and signed Rayleigh rho_G
    ax = axes[1, 1]
    t_len = len(by_mode["jgar_v2_fd"][seeds[0]]["val"]["trajectory_kappa"])
    steps = list(range(1, t_len + 1))
    kg_mean = [statistics.mean(by_mode["jgar_v2_fd"][s]["val"]["trajectory_kappa"][t] for s in seeds) for t in range(t_len)]
    kg_sd = [statistics.stdev([by_mode["jgar_v2_fd"][s]["val"]["trajectory_kappa"][t] for s in seeds]) if len(seeds) > 1 else 0.0 for t in range(t_len)]
    rg_mean = [statistics.mean(by_mode["jgar_v2_fd"][s]["val"]["trajectory_rayleigh"][t] for s in seeds) for t in range(t_len)]
    rg_sd = [statistics.stdev([by_mode["jgar_v2_fd"][s]["val"]["trajectory_rayleigh"][t] for s in seeds]) if len(seeds) > 1 else 0.0 for t in range(t_len)]

    ax.axhline(0.0, color="#475569", linewidth=0.9, alpha=0.6)
    ax.errorbar(steps, kg_mean, yerr=kg_sd, fmt="-s", color="#0f766e", linewidth=2.3, markersize=5.2, capsize=3, label=r"Direct-$G$ FD $\kappa_G^{(t)}$ (mean ± SD)")
    ax.errorbar(steps, rg_mean, yerr=rg_sd, fmt="-d", color="#1e3a8a", linewidth=2.2, markersize=5.0, capsize=3, label=r"Signed Rayleigh $\rho_G^{(t)}$ (mean ± SD)")
    ax.set_xlabel("Recurrent Step $t$", fontsize=9.5)
    ax.set_ylabel("Per-Token Probe Value", fontsize=9.5)
    ax.set_title(f"D. WikiText-2 Prop. 2 Trajectories (n={len(seeds)}: Pure Contractive Damping)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, frameon=True, facecolor="#f8fafc", edgecolor="#e2e8f0", loc="best")
    ax.grid(alpha=0.25)

    plt.tight_layout(pad=1.6)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_fig, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyze Tier 3 WikiText-2 LM Round 2 pre-registered 15-seed study.")
    p.add_argument("--input-json", required=True)
    p.add_argument("--out-md", required=True)
    p.add_argument("--out-fig", required=True)
    p.add_argument("--out-tests-json", required=True)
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

    def extract(mode: str, key: str) -> List[float]:
        return [float(by_mode[mode][s]["val"][key]) for s in seeds]

    tests: Dict[str, Dict[str, object]] = {
        "H1a_ppl_vs_random": paired_test(
            extract("jgar_v2_fd", "perplexity"),
            extract("random_probe", "perplexity"),
            seeds,
            direction="-",
            target_delta=0.10,
        ),
        "H1b_ppl_vs_residual": paired_test(
            extract("jgar_v2_fd", "perplexity"),
            extract("residual_only", "perplexity"),
            seeds,
            direction="-",
            target_delta=0.10,
        ),
        "H2a_step_surp_vs_random": paired_test(
            extract("jgar_v2_fd", "steps_surprisal_spearman"),
            extract("random_probe", "steps_surprisal_spearman"),
            seeds,
            direction="+",
            target_delta=0.15,
        ),
        "H2b_step_surp_vs_residual": paired_test(
            extract("jgar_v2_fd", "steps_surprisal_spearman"),
            extract("residual_only", "steps_surprisal_spearman"),
            seeds,
            direction="+",
            target_delta=0.15,
        ),
        "H3_kappa_surp_vs_random": paired_test(
            extract("jgar_v2_fd", "kappa_surprisal_spearman"),
            extract("random_probe", "kappa_surprisal_spearman"),
            seeds,
            direction="-",
            target_delta=0.10,
        ),
        "sec_steps_vs_random": paired_test(
            extract("jgar_v2_fd", "mean_steps"),
            extract("random_probe", "mean_steps"),
            seeds,
            direction="-",
        ),
        "sec_steps_vs_residual": paired_test(
            extract("jgar_v2_fd", "mean_steps"),
            extract("residual_only", "mean_steps"),
            seeds,
            direction="-",
        ),
        "sec_nll_vs_random": paired_test(
            extract("jgar_v2_fd", "nll"),
            extract("random_probe", "nll"),
            seeds,
            direction="-",
        ),
        "sec_nll_vs_residual": paired_test(
            extract("jgar_v2_fd", "nll"),
            extract("residual_only", "nll"),
            seeds,
            direction="-",
        ),
    }

    primary_keys = (
        "H1a_ppl_vs_random",
        "H1b_ppl_vs_residual",
        "H2a_step_surp_vs_random",
        "H2b_step_surp_vs_residual",
        "H3_kappa_surp_vs_random",
    )
    holm = holm_bonferroni({k: float(tests[k]["p_two_sided"]) for k in primary_keys})

    render_figure(tests, by_mode, seeds, Path(args.out_fig))

    out_tests_path = Path(args.out_tests_json)
    out_tests_path.parent.mkdir(parents=True, exist_ok=True)
    out_tests_path.write_text(json.dumps({"seeds": seeds, "holm_bonferroni_0.05": holm, "tests": tests}, indent=2))

    def arm_fmt(vals: List[float], dec: int = 3) -> str:
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        hw = t_critical(len(vals) - 1) * sd / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return f"{m:.{dec}f} ± {sd:.{dec}f} (95% ±{hw:.{dec}f})"

    t_len = len(by_mode["jgar_v2_fd"][seeds[0]]["val"]["trajectory_kappa"])
    kg_traj = [round(statistics.mean(by_mode["jgar_v2_fd"][s]["val"]["trajectory_kappa"][t] for s in seeds), 4) for t in range(t_len)]
    rg_traj = [round(statistics.mean(by_mode["jgar_v2_fd"][s]["val"]["trajectory_rayleigh"][t] for s in seeds), 4) for t in range(t_len)]
    step_flag_rand = "NOT compute-matched (|ΔT| > 0.25)" if abs(float(tests["sec_steps_vs_random"]["mean_delta"])) > 0.25 else "compute-matched (|ΔT| ≤ 0.25)"
    step_flag_res = "NOT compute-matched (|ΔT| > 0.25)" if abs(float(tests["sec_steps_vs_residual"]["mean_delta"])) > 0.25 else "compute-matched (|ΔT| ≤ 0.25)"
    low_step_counts = {m: sum(1 for s in seeds if float(by_mode[m][s]["val"]["mean_steps"]) < 2.2) for m in required_modes}

    lines = [
        f"# Tier 3 WikiText-2 Byte-Level LM v0.2 `gated` J_G Confirmatory Study — Report (n={len(seeds)} Fresh Seeds: {seeds[0]}–{seeds[-1]})",
        "",
        "Pre-registration: [`tier3_lm_v2_round2_PREREG.md`](tier3_lm_v2_round2_PREREG.md) (committed prior to all runs).",
        f"Data: `{args.input_json}` | Machine-readable tests: `{args.out_tests_json}`.",
        "",
        "## Primary Pre-Registered Verdicts",
        "",
        "Decision rule: **supported** iff two-sided paired 95% Student-t interval excludes zero in the pre-specified direction; **contradicted** iff it excludes zero in the opposite direction; otherwise **not resolved** (sub-labelled *underpowered null* if achieved 95% HW exceeds pre-declared target Δ, else *null within target margin*).",
        "",
        "| Hypothesis | Dir | n | Paired Δ (95% t-CI) | Two-sided p | Holm (α=0.05) | Wins | Target Δ | Verdict |",
        "|---|---|---:|---|---:|---|---:|---:|---|",
        f"| **H1a** `jgar_v2_fd − random_probe` Val PPL | `−` | {len(seeds)} | {_fmt_ci(tests['H1a_ppl_vs_random'], 3)} | {tests['H1a_ppl_vs_random']['p_two_sided']:.4f} | {'reject' if holm['H1a_ppl_vs_random'] else 'fail'} | {tests['H1a_ppl_vs_random']['wins']}/{len(seeds)} | 0.100 | **{tests['H1a_ppl_vs_random']['verdict']}** |",
        f"| **H1b** `jgar_v2_fd − residual_only` Val PPL | `−` | {len(seeds)} | {_fmt_ci(tests['H1b_ppl_vs_residual'], 3)} | {tests['H1b_ppl_vs_residual']['p_two_sided']:.4f} | {'reject' if holm['H1b_ppl_vs_residual'] else 'fail'} | {tests['H1b_ppl_vs_residual']['wins']}/{len(seeds)} | 0.100 | **{tests['H1b_ppl_vs_residual']['verdict']}** |",
        f"| **H2a** `jgar_v2_fd − random_probe` ρ(E[T], surp) | `+` | {len(seeds)} | {_fmt_ci(tests['H2a_step_surp_vs_random'], 3)} | {tests['H2a_step_surp_vs_random']['p_two_sided']:.4f} | {'reject' if holm['H2a_step_surp_vs_random'] else 'fail'} | {tests['H2a_step_surp_vs_random']['wins']}/{len(seeds)} | 0.150 | **{tests['H2a_step_surp_vs_random']['verdict']}** |",
        f"| **H2b** `jgar_v2_fd − residual_only` ρ(E[T], surp) | `+` | {len(seeds)} | {_fmt_ci(tests['H2b_step_surp_vs_residual'], 3)} | {tests['H2b_step_surp_vs_residual']['p_two_sided']:.4f} | {'reject' if holm['H2b_step_surp_vs_residual'] else 'fail'} | {tests['H2b_step_surp_vs_residual']['wins']}/{len(seeds)} | 0.150 | **{tests['H2b_step_surp_vs_residual']['verdict']}** |",
        f"| **H3** `jgar_v2_fd − random_probe` ρ(κ_G, surp) | `−` | {len(seeds)} | {_fmt_ci(tests['H3_kappa_surp_vs_random'], 3)} | {tests['H3_kappa_surp_vs_random']['p_two_sided']:.4f} | {'reject' if holm['H3_kappa_surp_vs_random'] else 'fail'} | {tests['H3_kappa_surp_vs_random']['wins']}/{len(seeds)} | 0.100 | **{tests['H3_kappa_surp_vs_random']['verdict']}** |",
        "",
        f"![Tier 3 WikiText-2 Round 2 Paired Confirmatory Results]({Path(args.out_fig).name})",
        "",
        "## Per-Arm Summary (Mean ± SD, with 95% Student-t Half-Width)",
        "",
        "| Mode (`gated`, 2,173,676 params) | Val PPL ↓ | Mean Steps $\\bar{T}$ | $\\rho(\\mathbb{E}[T_i], \\text{surp})$ | $\\rho(\\kappa_i, \\text{surp})$ | Train tok/s | Eval tok/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in required_modes:
        lines.append(
            f"| `{m}` | "
            f"{arm_fmt(extract(m, 'perplexity'), 3)} | "
            f"{arm_fmt(extract(m, 'mean_steps'), 3)} | "
            f"{arm_fmt(extract(m, 'steps_surprisal_spearman'), 3)} | "
            f"{arm_fmt(extract(m, 'kappa_surprisal_spearman'), 3)} | "
            f"{statistics.mean(float(by_mode[m][s]['train_tok_per_sec']) for s in seeds):,.0f} | "
            f"{statistics.mean(float(by_mode[m][s]['eval_tok_per_sec']) for s in seeds):,.0f} |"
        )

    lines += [
        "",
        "## Secondary Metrics & Compute-Match Audit",
        "",
        f"- **Compute-match vs `random_probe`:** ΔE[T] = {_fmt_ci(tests['sec_steps_vs_random'], 3, 'steps')} (p={tests['sec_steps_vs_random']['p_two_sided']:.4f}) → **{step_flag_rand}**.",
        f"- **Compute-match vs `residual_only`:** ΔE[T] = {_fmt_ci(tests['sec_steps_vs_residual'], 3, 'steps')} (p={tests['sec_steps_vs_residual']['p_two_sided']:.4f}) → **{step_flag_res}**.",
        f"- **Low-step regime seeds (E[T] < 2.2):** `residual_only` = {low_step_counts['residual_only']}/{len(seeds)}, `random_probe` = {low_step_counts['random_probe']}/{len(seeds)}, `jgar_v2_fd` = {low_step_counts['jgar_v2_fd']}/{len(seeds)}.",
        f"- **Secondary Val NLL vs `random_probe` / `residual_only`:** {_fmt_ci(tests['sec_nll_vs_random'], 4)} / {_fmt_ci(tests['sec_nll_vs_residual'], 4)}.",
        "",
        "## Proposition 2 Direct-G FD Trajectories (15-Seed Mean)",
        "",
        f"- **Per-token $\\kappa_G^{{(t)}}$ (steps 1→{t_len}):** `{kg_traj}` (dynamic range: **{kg_traj[0]/max(kg_traj[-1], 1e-6):.1f}×**).",
        f"- **Per-token signed Rayleigh $\\rho_G^{{(t)}}$ (steps 1→{t_len}):** `{rg_traj}`.",
        "",
        "## Per-Seed Raw Table",
        "",
        "| Seed | `residual_only` PPL (T, ρ_T) | `random_probe` PPL (T, ρ_T) | `jgar_v2_fd` PPL (T, ρ_T, ρ_κ) | ΔPPL vs rand | Δρ_T vs rand | Δρ_κ vs rand |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in seeds:
        v_res = by_mode["residual_only"][s]["val"]
        v_rnd = by_mode["random_probe"][s]["val"]
        v_v2 = by_mode["jgar_v2_fd"][s]["val"]
        lines.append(
            f"| {s} | {v_res['perplexity']:.2f} ({v_res['mean_steps']:.2f}, {v_res['steps_surprisal_spearman']:+.3f}) | "
            f"{v_rnd['perplexity']:.2f} ({v_rnd['mean_steps']:.2f}, {v_rnd['steps_surprisal_spearman']:+.3f}) | "
            f"{v_v2['perplexity']:.2f} ({v_v2['mean_steps']:.2f}, {v_v2['steps_surprisal_spearman']:+.3f}, {v_v2['kappa_surprisal_spearman']:+.3f}) | "
            f"{v_v2['perplexity'] - v_rnd['perplexity']:+.3f} | "
            f"{v_v2['steps_surprisal_spearman'] - v_rnd['steps_surprisal_spearman']:+.3f} | "
            f"{v_v2['kappa_surprisal_spearman'] - v_rnd['kappa_surprisal_spearman']:+.3f} |"
        )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote report to {out_md}, figure to {args.out_fig}, JSON to {args.out_tests_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
