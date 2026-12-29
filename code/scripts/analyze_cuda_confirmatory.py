#!/usr/bin/env python3
"""Pure-Python statistical analyzer & report generator for the CUDA RTX 4090 confirmatory study.

Computes exact paired Student-t CIs & two-sided p-values, deterministic percentile
bootstrap 95% CIs (10,000 resamples), exact two-sided Wilcoxon signed-rank p-values
(via exact sign-sum DP for n <= 20, continuity-corrected normal approximation for
n > 20), and Holm-Bonferroni familywise correction — zero external dependencies.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from analyze_tier1_round4 import required_n  # noqa: E402
from analyze_tier2_maze_round2 import holm_bonferroni, student_t_two_sided_p  # noqa: E402
from compare_tier1_arms import t_critical  # noqa: E402

GROK_THRESHOLD = 0.85

# Published Track E Apple M3 Pro MPS reference medians (PR #24, paper Table 8)
M3_PRO_MPS_REF_MS: Dict[Tuple[int, str, int], float] = {
    (256, "no_probe", 0): 4.605,
    (256, "direct_fd", 1): 9.021,
    (256, "exact_jvp", 1): 30.518,
    (256, "direct_fd", 2): 7.208,
    (256, "exact_jvp", 2): 19.687,
    (512, "no_probe", 0): 8.676,
    (512, "direct_fd", 1): 16.334,
    (512, "exact_jvp", 1): 46.695,
    (512, "direct_fd", 2): 13.282,
    (512, "exact_jvp", 2): 31.388,
    (1024, "no_probe", 0): 21.772,
    (1024, "direct_fd", 1): 41.041,
    (1024, "exact_jvp", 1): 110.374,
    (1024, "direct_fd", 2): 33.856,
    (1024, "exact_jvp", 2): 75.656,
}


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    seed: int = 2026,
) -> Tuple[float, float]:
    """Deterministic percentile bootstrap CI for the sample mean."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    if n == 1:
        return float(values[0]), float(values[0])
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(n_resamples - 1, int(math.floor(alpha * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha) * n_resamples)) - 1))
    return float(means[lo_idx]), float(means[hi_idx])


def _average_abs_ranks(abs_vals: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(abs_vals), key=lambda kv: kv[1])
    ranks = [0.0] * len(abs_vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg
        i = j + 1
    return ranks


def wilcoxon_signed_rank_p(diffs: Sequence[float]) -> Tuple[float, float]:
    """Return (W_stat, two_sided_p) for the Wilcoxon signed-rank test (Pratt zero-drop).

    Uses exact enumeration over all 2^m sign configurations (via integer doubled-rank DP)
    when non-zero count m <= 20, and continuity-corrected normal approximation otherwise.
    """
    nz = [d for d in diffs if abs(d) > 1e-15]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    ranks = _average_abs_ranks([abs(d) for d in nz])
    w_plus = sum(r for d, r in zip(nz, ranks) if d > 0)
    w_minus = sum(r for d, r in zip(nz, ranks) if d < 0)
    w_stat = min(w_plus, w_minus)

    if m <= 20:
        # Doubled ranks are exact integers (average ranks are half-integers).
        r2 = [int(round(2.0 * r)) for r in ranks]
        target2 = int(round(2.0 * w_stat))
        dp: Dict[int, int] = {0: 1}
        for rv in r2:
            nxt: Dict[int, int] = {}
            for s, cnt in dp.items():
                nxt[s] = nxt.get(s, 0) + cnt
                nxt[s + rv] = nxt.get(s + rv, 0) + cnt
            dp = nxt
        tail_count = sum(cnt for s, cnt in dp.items() if s <= target2)
        p_val = min(1.0, 2.0 * tail_count / float(1 << m))
        return float(w_stat), float(p_val)

    # Normal approximation with tie correction for m > 20
    mean_w = m * (m + 1) / 4.0
    # Tie counts
    sorted_r = sorted(ranks)
    tie_corr = 0.0
    i = 0
    while i < m:
        j = i
        while j + 1 < m and sorted_r[j + 1] == sorted_r[i]:
            j += 1
        t_sz = j - i + 1
        if t_sz > 1:
            tie_corr += t_sz * (t_sz * t_sz - 1)
        i = j + 1
    var_w = (m * (m + 1) * (2 * m + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0.0:
        return float(w_stat), 1.0
    z = (abs(w_stat - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return float(w_stat), float(min(1.0, p_val))


def paired_full_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    seeds: Sequence[int],
    direction: str = "+",
    target_delta: Optional[float] = None,
    boot_seed: int = 2026,
) -> Dict[str, Any]:
    """Compute paired Student-t, 95% bootstrap CI, and Wilcoxon signed-rank statistics."""
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    n = len(diffs)
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    se_d = sd_d / math.sqrt(n) if n > 1 else 0.0
    t_crit = t_critical(n - 1) if n > 1 else float("nan")
    hw = t_crit * se_d if n > 1 else float("nan")
    lo, hi = mean_d - hw, mean_d + hw
    t_stat = mean_d / se_d if se_d > 0 else (math.copysign(float("inf"), mean_d) if mean_d != 0 else 0.0)
    p_t = student_t_two_sided_p(t_stat, n - 1) if n > 1 else float("nan")
    boot_lo, boot_hi = bootstrap_ci(diffs, n_resamples=10000, confidence=0.95, seed=boot_seed)
    w_stat, p_w = wilcoxon_signed_rank_p(diffs)
    wins = sum(1 for d in diffs if (d > 0 if direction == "+" else d < 0))
    ties = sum(1 for d in diffs if abs(d) <= 1e-15)

    if direction == "+":
        if lo > 0:
            verdict = "supported"
        elif hi < 0:
            verdict = "contradicted"
        elif target_delta is not None and hw > target_delta:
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
        elif target_delta is not None and hw > target_delta:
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
        "t_ci_low": lo,
        "t_ci_high": hi,
        "boot_ci_low": boot_lo,
        "boot_ci_high": boot_hi,
        "t_stat": t_stat,
        "p_t_two_sided": p_t,
        "wilcoxon_w": w_stat,
        "p_wilcoxon_two_sided": p_w,
        "wins": wins,
        "ties": ties,
        "target_delta": target_delta,
        "required_n_80pct": req_n,
        "verdict": verdict,
        "per_seed_delta": {str(s): d for s, d in zip(seeds, diffs)},
    }


def _dyn_range(traj: Sequence[float]) -> float:
    vals = [float(x) for x in traj if x > 0]
    if len(vals) < 2:
        return 1.0
    return max(vals) / min(vals)


def analyze_tier1(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Run all pre-registered primary and secondary statistical tests for Study 1."""
    by_mode: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(str(r["mode"]), {})[int(r["seed"])] = r

    seeds = sorted(set.intersection(*(set(m.keys()) for m in by_mode.values())))

    def _extract(mode: str, fn) -> List[float]:
        return [float(fn(by_mode[mode][s])) for s in seeds]

    # Per-mode summary
    mode_order = [
        m
        for m in ("fixed", "pondernet", "residual_only", "random_probe", "jgar_dir", "jgar_v2_dir", "jgar_v2_fd")
        if m in by_mode
    ]
    mode_summary: List[Dict[str, Any]] = []
    for mode in mode_order:
        id_acc = _extract(mode, lambda r: r["id"]["accuracy"] * 100.0)
        ood_acc = _extract(mode, lambda r: r["ood"]["accuracy"] * 100.0)
        steps = _extract(mode, lambda r: r["id"]["mean_steps"])
        rho = _extract(mode, lambda r: r["id"]["depth_spearman"])
        train_s = _extract(mode, lambda r: r["train_seconds"])
        eval_ms = _extract(mode, lambda r: r["id"]["eval_ms_per_example"])
        vram_vals = [float(by_mode[mode][s]["peak_cuda_memory_mb"]) for s in seeds if by_mode[mode][s].get("peak_cuda_memory_mb") is not None]
        grokked = sum(1 for s in seeds if by_mode[mode][s]["id"]["accuracy"] >= GROK_THRESHOLD)
        k_trajs = [by_mode[mode][s]["id"]["trajectory_kappa"] for s in seeds]
        r_trajs = [by_mode[mode][s]["id"].get("trajectory_rayleigh", []) for s in seeds]
        mean_k_traj = [statistics.mean(col) for col in zip(*k_trajs)] if k_trajs and k_trajs[0] else []
        mean_r_traj = [statistics.mean(col) for col in zip(*r_trajs)] if r_trajs and r_trajs[0] else []
        k_dyn = _dyn_range(mean_k_traj)
        by_k = {}
        for k_str in ("1", "2", "3", "4"):
            k_accs = _extract(mode, lambda r, ks=k_str: r["id"]["by_depth"][ks]["accuracy"] * 100.0)
            k_steps = _extract(mode, lambda r, ks=k_str: r["id"]["by_depth"][ks]["mean_steps"])
            by_k[k_str] = {
                "acc_mean": statistics.mean(k_accs),
                "acc_sd": statistics.stdev(k_accs) if len(k_accs) > 1 else 0.0,
                "steps_mean": statistics.mean(k_steps),
            }
        mode_summary.append(
            {
                "mode": mode,
                "controller_type": by_mode[mode][seeds[0]].get("controller_type", by_mode[mode][seeds[0]]["config"].get("controller_type", "concat")),
                "params": int(by_mode[mode][seeds[0]]["params"]),
                "n_seeds": len(seeds),
                "id_acc_mean": statistics.mean(id_acc),
                "id_acc_sd": statistics.stdev(id_acc) if len(id_acc) > 1 else 0.0,
                "id_acc_boot_ci": list(bootstrap_ci(id_acc, seed=2026)),
                "ood_acc_mean": statistics.mean(ood_acc),
                "ood_acc_sd": statistics.stdev(ood_acc) if len(ood_acc) > 1 else 0.0,
                "mean_steps_mean": statistics.mean(steps),
                "mean_steps_sd": statistics.stdev(steps) if len(steps) > 1 else 0.0,
                "rho_mean": statistics.mean(rho),
                "rho_sd": statistics.stdev(rho) if len(rho) > 1 else 0.0,
                "grokked_count": grokked,
                "train_s_mean": statistics.mean(train_s),
                "train_s_sd": statistics.stdev(train_s) if len(train_s) > 1 else 0.0,
                "eval_ms_mean": statistics.mean(eval_ms),
                "peak_vram_mb_mean": statistics.mean(vram_vals) if vram_vals else None,
                "peak_vram_mb_max": max(vram_vals) if vram_vals else None,
                "kappa_trajectory_mean": mean_k_traj,
                "rayleigh_trajectory_mean": mean_r_traj,
                "kappa_dynamic_range": k_dyn,
                "by_depth": by_k,
            }
        )

    # Primary pre-registered family (4 hypotheses, Holm-Bonferroni)
    primary_specs = [
        ("H1a_v2fd_vs_random_id", "jgar_v2_fd", "random_probe", lambda r: r["id"]["accuracy"] * 100.0, "+", 5.0),
        ("H1b_v2fd_vs_residual_id", "jgar_v2_fd", "residual_only", lambda r: r["id"]["accuracy"] * 100.0, "+", 5.0),
        ("H2a_v2fd_vs_random_rho", "jgar_v2_fd", "random_probe", lambda r: r["id"]["depth_spearman"], "+", 0.100),
        ("H2b_v2fd_vs_residual_rho", "jgar_v2_fd", "residual_only", lambda r: r["id"]["depth_spearman"], "+", 0.100),
    ]
    primary_tests: Dict[str, Dict[str, Any]] = {}
    for idx, (key, m_a, m_b, fn, direction, target) in enumerate(primary_specs):
        if m_a in by_mode and m_b in by_mode:
            primary_tests[key] = paired_full_test(
                _extract(m_a, fn), _extract(m_b, fn), seeds, direction=direction, target_delta=target, boot_seed=2026 + idx
            )
    holm = holm_bonferroni({k: float(v["p_t_two_sided"]) for k, v in primary_tests.items()}, alpha=0.05)
    for k, rej in holm.items():
        primary_tests[k]["holm_reject"] = rej
        if primary_tests[k]["verdict"] == "supported" and not rej:
            primary_tests[k]["verdict"] = "not resolved — failed Holm-Bonferroni"

    # Secondary paired audits
    secondary_specs = [
        ("S1_v2dir_vs_random_id", "jgar_v2_dir", "random_probe", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S2_v2dir_vs_residual_id", "jgar_v2_dir", "residual_only", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S3_v2dir_vs_random_rho", "jgar_v2_dir", "random_probe", lambda r: r["id"]["depth_spearman"], "+"),
        ("S4_v2dir_vs_residual_rho", "jgar_v2_dir", "residual_only", lambda r: r["id"]["depth_spearman"], "+"),
        ("S5_v2dir_vs_v1dir_id", "jgar_v2_dir", "jgar_dir", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S6_v2dir_vs_v1dir_rho", "jgar_v2_dir", "jgar_dir", lambda r: r["id"]["depth_spearman"], "+"),
        ("S7_v2fd_vs_v2dir_id", "jgar_v2_fd", "jgar_v2_dir", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S8_v2fd_vs_pondernet_id", "jgar_v2_fd", "pondernet", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S9_v2fd_vs_fixed_id", "jgar_v2_fd", "fixed", lambda r: r["id"]["accuracy"] * 100.0, "+"),
        ("S10_v2fd_vs_random_ood", "jgar_v2_fd", "random_probe", lambda r: r["ood"]["accuracy"] * 100.0, "+"),
        ("S11_v2fd_vs_residual_ood", "jgar_v2_fd", "residual_only", lambda r: r["ood"]["accuracy"] * 100.0, "+"),
        ("CM1_v2fd_vs_random_steps", "jgar_v2_fd", "random_probe", lambda r: r["id"]["mean_steps"], "+"),
        ("CM2_v2fd_vs_residual_steps", "jgar_v2_fd", "residual_only", lambda r: r["id"]["mean_steps"], "+"),
        ("CM3_v2dir_vs_random_steps", "jgar_v2_dir", "random_probe", lambda r: r["id"]["mean_steps"], "+"),
        ("CM4_v2dir_vs_residual_steps", "jgar_v2_dir", "residual_only", lambda r: r["id"]["mean_steps"], "+"),
    ]
    secondary_tests: Dict[str, Dict[str, Any]] = {}
    for idx, (key, m_a, m_b, fn, direction) in enumerate(secondary_specs):
        if m_a in by_mode and m_b in by_mode:
            secondary_tests[key] = paired_full_test(
                _extract(m_a, fn), _extract(m_b, fn), seeds, direction=direction, target_delta=None, boot_seed=3026 + idx
            )

    return {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "mode_summary": mode_summary,
        "primary_tests": primary_tests,
        "secondary_tests": secondary_tests,
    }


def render_report(
    tier1_stats: Dict[str, Any],
    tier1_meta: Optional[Dict[str, Any]],
    systems_payload: Optional[Dict[str, Any]],
) -> str:
    """Render concise, publication-grade Markdown report for both Study 1 and Study 2."""
    lines: List[str] = [
        "# NVIDIA CUDA (RTX 4090) Pre-Registered Confirmatory Report",
        "",
        "- **Pre-registration:** [`PREREG.md`](PREREG.md) (committed prior to running any seed `15–29` or CUDA systems sweep).",
        "- **Contributor:** Junhao Chen (`@yisuanwang`), SIGS, Tsinghua University.",
    ]
    if systems_payload and "environment" in systems_payload:
        env = systems_payload["environment"]
        gpu = env.get("gpu", {})
        gpu_desc = f"{gpu.get('gpu_name', 'CUDA GPU')} ({gpu.get('total_vram_gb', '?')} GB, CUDA {gpu.get('cuda_version', '?')})" if gpu else env.get("device", "cpu")
        lines.append(
            f"- **Hardware & Software:** `{gpu_desc}`, PyTorch `{env.get('torch_version', '')}`, Python `{env.get('python_version', '')}`, commit `{env.get('git_commit', '')[:7]}`."
        )
    elif tier1_meta:
        lines.append(
            f"- **Hardware & Software:** `{tier1_meta.get('cuda_device', tier1_meta.get('device_resolved', ''))}`, PyTorch `{tier1_meta.get('torch_version', '')}`, Python `{tier1_meta.get('python_version', '')}`."
        )

    lines += [
        "",
        "---",
        "",
        f"## Study 1: Tier 1 `pointer_chase` ($N=8$, 90 Epochs, $n={tier1_stats['n_seeds']}$ Fresh Seeds `{tier1_stats['seeds'][0]}–{tier1_stats['seeds'][-1]}`)",
        "",
        "### 1.1 Pre-Registered Primary Hypothesis Verdicts (Paired Student-$t$, 10k Bootstrap CI, Exact Wilcoxon, Holm–Bonferroni $\\alpha=0.05$)",
        "",
        "| ID | Comparison | Paired Δ ± 95% $t$-HW | 95% Bootstrap CI | $p_t$ (2-sided) | $p_{\\text{Wilcoxon}}$ | Holm | Wins | Target Δ | Verdict |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    primary_labels = {
        "H1a_v2fd_vs_random_id": ("**H1a**", "`jgar_v2_fd − random_probe` ID (pp)", 2),
        "H1b_v2fd_vs_residual_id": ("**H1b**", "`jgar_v2_fd − residual_only` ID (pp)", 2),
        "H2a_v2fd_vs_random_rho": ("**H2a**", "`jgar_v2_fd − random_probe` Depth $\\rho$", 3),
        "H2b_v2fd_vs_residual_rho": ("**H2b**", "`jgar_v2_fd − residual_only` Depth $\\rho$", 3),
    }
    for key, (hid, label, dec) in primary_labels.items():
        if key not in tier1_stats["primary_tests"]:
            continue
        t = tier1_stats["primary_tests"][key]
        holm_str = "reject" if t.get("holm_reject") else "fail"
        lines.append(
            f"| {hid} | {label} | {t['mean_delta']:+.{dec}f} ± {t['half_width_95']:.{dec}f} | "
            f"[{t['boot_ci_low']:+.{dec}f}, {t['boot_ci_high']:+.{dec}f}] | {t['p_t_two_sided']:.4f} | "
            f"{t['p_wilcoxon_two_sided']:.4f} | {holm_str} | {t['wins']}/{t['n']} | {t['target_delta']:g} | **{t['verdict']}** |"
        )

    lines += [
        "",
        "### 1.2 Per-Mode Summary (Mean ± Sample SD Across $n=15$ Fresh Seeds)",
        "",
        "| Mode | Controller | Params | ID Acc (%) | OOD Acc (%) | Mean Steps $\\bar{T}$ | Depth $\\rho$ | Grokked ($\\ge 85\\%$) | Train s/seed | Peak VRAM (MiB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in tier1_stats["mode_summary"]:
        vram_str = f"{m['peak_vram_mb_mean']:.2f}" if m["peak_vram_mb_mean"] is not None else "—"
        lines.append(
            f"| `{m['mode']}` | `{m['controller_type']}` | {m['params']:,} | "
            f"{m['id_acc_mean']:.2f} ± {m['id_acc_sd']:.2f} | {m['ood_acc_mean']:.2f} ± {m['ood_acc_sd']:.2f} | "
            f"{m['mean_steps_mean']:.3f} ± {m['mean_steps_sd']:.3f} | {m['rho_mean']:+.3f} ± {m['rho_sd']:.3f} | "
            f"{m['grokked_count']}/{m['n_seeds']} | {m['train_s_mean']:.2f} ± {m['train_s_sd']:.2f} | {vram_str} |"
        )

    lines += [
        "",
        "### 1.3 Secondary Paired Audits & Compute-Match Verification (Unadjusted)",
        "",
        "| ID | Comparison | Paired Δ ± 95% $t$-HW | 95% Bootstrap CI | $p_t$ | $p_{\\text{Wilcoxon}}$ | Wins | Note |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    sec_meta = {
        "S1_v2dir_vs_random_id": ("`jgar_v2_dir − random_probe` ID (pp)", 2, False),
        "S2_v2dir_vs_residual_id": ("`jgar_v2_dir − residual_only` ID (pp)", 2, False),
        "S3_v2dir_vs_random_rho": ("`jgar_v2_dir − random_probe` Depth $\\rho$", 3, False),
        "S4_v2dir_vs_residual_rho": ("`jgar_v2_dir − residual_only` Depth $\\rho$", 3, False),
        "S5_v2dir_vs_v1dir_id": ("`jgar_v2_dir − jgar_dir` ($J_G$ vs $J_F$) ID (pp)", 2, False),
        "S6_v2dir_vs_v1dir_rho": ("`jgar_v2_dir − jgar_dir` ($J_G$ vs $J_F$) $\\rho$", 3, False),
        "S7_v2fd_vs_v2dir_id": ("`jgar_v2_fd − jgar_v2_dir` (FD vs JVP) ID (pp)", 2, False),
        "S8_v2fd_vs_pondernet_id": ("`jgar_v2_fd − pondernet` ID (pp)", 2, False),
        "S9_v2fd_vs_fixed_id": ("`jgar_v2_fd − fixed` ID (pp)", 2, False),
        "S10_v2fd_vs_random_ood": ("`jgar_v2_fd − random_probe` OOD (pp)", 2, False),
        "S11_v2fd_vs_residual_ood": ("`jgar_v2_fd − residual_only` OOD (pp)", 2, False),
        "CM1_v2fd_vs_random_steps": ("`jgar_v2_fd − random_probe` $\\Delta\\bar{T}$", 3, True),
        "CM2_v2fd_vs_residual_steps": ("`jgar_v2_fd − residual_only` $\\Delta\\bar{T}$", 3, True),
        "CM3_v2dir_vs_random_steps": ("`jgar_v2_dir − random_probe` $\\Delta\\bar{T}$", 3, True),
        "CM4_v2dir_vs_residual_steps": ("`jgar_v2_dir − residual_only` $\\Delta\\bar{T}$", 3, True),
    }
    for key, (label, dec, is_cm) in sec_meta.items():
        if key not in tier1_stats["secondary_tests"]:
            continue
        t = tier1_stats["secondary_tests"][key]
        if is_cm:
            note = "compute-matched ($|\\Delta\\bar{T}| \\le 0.25$)" if abs(t["mean_delta"]) <= 0.25 else "**NOT compute-matched ($|\\Delta\\bar{T}| > 0.25$)**"
        else:
            note = t["verdict"]
        lines.append(
            f"| `{key.split('_')[0]}` | {label} | {t['mean_delta']:+.{dec}f} ± {t['half_width_95']:.{dec}f} | "
            f"[{t['boot_ci_low']:+.{dec}f}, {t['boot_ci_high']:+.{dec}f}] | {t['p_t_two_sided']:.4f} | "
            f"{t['p_wilcoxon_two_sided']:.4f} | {t['wins']}/{t['n']} | {note} |"
        )

    lines += [
        "",
        "### 1.4 Proposition 2 Diagnostic Check on Tier 1 ($J_G$ vs. $J_F$ Step-Wise Trajectories)",
        "",
        "| Mode | Mean Step-Wise $\\kappa^{(1..6)}$ | Dynamic Range | Mean Step-Wise $\\rho_G^{(1..6)}$ |",
        "|---|---|---:|---|",
    ]
    for m in tier1_stats["mode_summary"]:
        if m["mode"] in ("jgar_dir", "jgar_v2_dir", "jgar_v2_fd"):
            k_str = ", ".join(f"{x:.3f}" for x in m["kappa_trajectory_mean"])
            r_str = ", ".join(f"{x:+.3f}" for x in m["rayleigh_trajectory_mean"]) if m["mode"] != "jgar_dir" else "— ($J_F$)"
            lines.append(f"| `{m['mode']}` | `[{k_str}]` | **{m['kappa_dynamic_range']:.2f}×** | `{r_str}` |")

    if systems_payload:
        lines += ["", "---", "", "## Study 2: NVIDIA RTX 4090 CUDA Systems & Break-Even Scaling (Track E)"]
        if "study_2a_dt_scaling" in systems_payload:
            s2a = systems_payload["study_2a_dt_scaling"]["summary"]
            lines += [
                "",
                "### 2.1 Hidden Dimension $D$ × Recurrence Depth $T$ Scaling (`B=8, L=64`, FP32, Counterbalanced)",
                "",
                "| $D$ | $T$ | Method ($m$) | Median (ms) | p95 (ms) | Ratio vs Base | Emp. $\\hat{c}_{\\text{probe}}$ | Emp. Eq. (12) Break-Even $\\bar{T}/T_{\\max}$ | Token-Steps/s | Peak VRAM (MiB) |",
                "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in s2a:
                if r["mode"] in ("no_probe", "residual_only", "direct_g_fd", "exact_jvp"):
                    label = f"`{r['mode']}` (m={r['cadence']})" if r["cadence"] > 0 else "`no_probe`"
                    vram_str = f"{r['peak_vram_mib']:.2f}" if isinstance(r["peak_vram_mib"], (int, float)) else "—"
                    lines.append(
                        f"| {r['d_model']} | {r['total_steps']} | {label} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | "
                        f"{r['latency_ratio']:.2f}× | {r['c_probe_emp']:.3f} | {r['breakeven_ratio_emp']:.3f} | "
                        f"{r['token_steps_per_s']:,.0f} | {vram_str} |"
                    )

            errs = systems_payload["study_2a_dt_scaling"]["numerical_errors"]
            lines += [
                "",
                "### 2.2 CUDA FP32 Numerical Accuracy: Direct-$G$ FD vs. Naive-$F$ FD Against Exact `torch.func.jvp`",
                "",
                "| $D$ | $T$ | Pairs | Direct-$G$ FD $\\kappa_G$ med / max err | Direct-$G$ FD $\\rho_G$ med / max err | Naive-$F$ FD $\\kappa_G$ med / max err | Naive-$F$ FD $\\rho_G$ med / max err |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for e in errs:
                lines.append(
                    f"| {e['d_model']} | {e['total_steps']} | {e['n_pairs']} | "
                    f"{e['direct_fd_kappa_median_err']:.2e} / {e['direct_fd_kappa_max_err']:.2e} | "
                    f"{e['direct_fd_rho_median_err']:.2e} / {e['direct_fd_rho_max_err']:.2e} | "
                    f"{e['naive_fd_kappa_median_err']:.2e} / {e['naive_fd_kappa_max_err']:.2e} | "
                    f"{e['naive_fd_rho_median_err']:.2e} / {e['naive_fd_rho_max_err']:.2e} |"
                )

        if "study_2a_exact_jacobian" in systems_payload:
            lines += [
                "",
                "### 2.3 Exact Full Materialized Jacobian (`torch.func.jacrev`, Table 2 $\\mathcal{O}(D^2)$ Wall, $B=1, L=16$)",
                "",
                "| $D$ | State $N=LD$ | $J$ Matrix (MiB) | `no_probe` (ms) | `direct_g_fd` (ms) | `exact_jvp` (ms) | `exact_jacobian` (ms) | Jac / JVP | Jac / FD | $\\Delta$VRAM FD / JVP / Jac (MiB) | $|\\kappa_{\\text{JVP}} - \\kappa_{\\text{Jac}}|$ | $|\\kappa_{\\text{FD}} - \\kappa_{\\text{Jac}}|$ |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for r in systems_payload["study_2a_exact_jacobian"]:
                k_jj = f"{r['kappa_jvp_vs_jac_abs_err']:.2e}" if r["kappa_jvp_vs_jac_abs_err"] != "" else "—"
                k_fj = f"{r['kappa_fd_vs_jac_abs_err']:.2e}" if r["kappa_fd_vs_jac_abs_err"] != "" else "—"
                vram_triple = (
                    f"{r['direct_g_fd_delta_vram_mib']:.2f} / {r['exact_jvp_delta_vram_mib']:.2f} / {r['exact_jacobian_delta_vram_mib']:.2f}"
                    if isinstance(r["exact_jacobian_delta_vram_mib"], (int, float))
                    else f"{r['direct_g_fd_delta_vram_mib']} / {r['exact_jvp_delta_vram_mib']} / {r['exact_jacobian_delta_vram_mib']}"
                )
                jac_ms = f"{r['exact_jacobian_ms']:.3f}" if isinstance(r["exact_jacobian_ms"], (int, float)) else str(r["exact_jacobian_ms"])
                j_jvp = f"{r['jac_over_jvp_ratio']:.2f}×" if isinstance(r["jac_over_jvp_ratio"], (int, float)) else f"{r['jac_over_jvp_ratio']}"
                j_fd = f"{r['jac_over_fd_ratio']:.2f}×" if isinstance(r["jac_over_fd_ratio"], (int, float)) else f"{r['jac_over_fd_ratio']}"
                lines.append(
                    f"| {r['d_model']} | {r['state_dim']:,} | {r['jacobian_fp32_mib']:.1f} | {r['no_probe_ms']:.3f} | "
                    f"{r['direct_g_fd_ms']:.3f} | {r['exact_jvp_ms']:.3f} | {jac_ms} | "
                    f"{j_jvp} | {j_fd} | {vram_triple} | {k_jj} | {k_fj} |"
                )

        if "study_2b_track_e_cuda" in systems_payload:
            te = systems_payload["study_2b_track_e_cuda"]
            by_key = {(r["length"], r["mode"], r["cadence"]): r for r in te["summary"]}
            lengths = sorted({r["length"] for r in te["summary"]})
            lines += [
                "",
                f"### 2.4 Track E Direct Replication on NVIDIA RTX 4090 CUDA vs. Apple M3 Pro MPS (PR #24, Table 8)",
                "",
                f"Frozen Track A Causal LM (`d=256, H=8, d_ff=1024, T=6, B=1, FP32`), seeds `1–3`, 5 warm-up + 20 counterbalanced timed rounds (`{te['n_raw_timings']}` CUDA timings, `{te['n_integrity_checks']}` parity checks, all parity OK: `{te['all_parity_ok']}`).",
                "",
                "| $L$ | Metric | `no_probe` | `direct_fd` ($m=1$) | `exact_jvp` ($m=1$) | `direct_fd` ($m=2$) | `exact_jvp` ($m=2$) |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
            for L in lengths:
                def _cell(mode: str, cad: int) -> str:
                    r = by_key[(L, mode, cad)]
                    return f"{r['median_ms_mean']:.3f} ± {r['median_ms_sd']:.3f}"

                def _vcell(mode: str, cad: int) -> str:
                    r = by_key[(L, mode, cad)]
                    return f"{r['peak_vram_mib_mean']:.2f}" if isinstance(r["peak_vram_mib_mean"], (int, float)) else str(r["peak_vram_mib_mean"])

                lines.append(
                    f"| {L} | **RTX 4090 CUDA (ms)** | {_cell('no_probe', 0)} | {_cell('direct_fd', 1)} | "
                    f"{_cell('exact_jvp', 1)} | {_cell('direct_fd', 2)} | {_cell('exact_jvp', 2)} |"
                )
                lines.append(
                    f"| {L} | RTX 4090 Peak VRAM (MiB) | {_vcell('no_probe', 0)} | {_vcell('direct_fd', 1)} | "
                    f"{_vcell('exact_jvp', 1)} | {_vcell('direct_fd', 2)} | {_vcell('exact_jvp', 2)} |"
                )
                if (L, "no_probe", 0) in M3_PRO_MPS_REF_MS:
                    lines.append(
                        f"| {L} | Apple M3 Pro MPS ref (ms, PR #24) | {M3_PRO_MPS_REF_MS[(L, 'no_probe', 0)]:.3f} | "
                        f"{M3_PRO_MPS_REF_MS[(L, 'direct_fd', 1)]:.3f} | {M3_PRO_MPS_REF_MS[(L, 'exact_jvp', 1)]:.3f} | "
                        f"{M3_PRO_MPS_REF_MS[(L, 'direct_fd', 2)]:.3f} | {M3_PRO_MPS_REF_MS[(L, 'exact_jvp', 2)]:.3f} |"
                    )

            lines += [
                "",
                "Track E CUDA per-token numerical errors (`direct_fd` vs `exact_jvp`, cadence 1):",
                "",
                "| $L$ | Seeds | Total Token-Steps | $\\kappa_G$ Median Err | $\\kappa_G$ Max Err | $\\rho_G$ Median Err | $\\rho_G$ Max Err |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for L in lengths:
                sub = [e for e in te["error_summary"] if e["length"] == L]
                lines.append(
                    f"| {L} | {len(sub)} | {sum(e['n_token_steps'] for e in sub):,} | "
                    f"{statistics.mean(e['kappa_abs_error_median'] for e in sub):.3e} | "
                    f"{max(e['kappa_abs_error_max'] for e in sub):.3e} | "
                    f"{statistics.mean(e['rho_abs_error_median'] for e in sub):.3e} | "
                    f"{max(e['rho_abs_error_max'] for e in sub):.3e} |"
                )

    lines.append("")
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tier1-json", type=Path, required=True)
    p.add_argument("--systems-json", type=Path, default=None)
    p.add_argument("--out-md", type=Path, required=True)
    p.add_argument("--out-tests-json", type=Path, required=True)
    p.add_argument("--out-mode-csv", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    tier1_rows = json.loads(args.tier1_json.read_text())
    meta_path = args.tier1_json.with_suffix(".meta.json")
    tier1_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    systems_payload = json.loads(args.systems_json.read_text()) if args.systems_json and args.systems_json.exists() else None

    tier1_stats = analyze_tier1(tier1_rows)
    args.out_tests_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_tests_json.write_text(json.dumps(tier1_stats, indent=2) + "\n")

    if args.out_mode_csv:
        flat_rows = []
        for m in tier1_stats["mode_summary"]:
            flat_rows.append(
                {
                    "mode": m["mode"],
                    "controller_type": m["controller_type"],
                    "params": m["params"],
                    "n_seeds": m["n_seeds"],
                    "id_acc_mean": round(m["id_acc_mean"], 4),
                    "id_acc_sd": round(m["id_acc_sd"], 4),
                    "ood_acc_mean": round(m["ood_acc_mean"], 4),
                    "ood_acc_sd": round(m["ood_acc_sd"], 4),
                    "mean_steps_mean": round(m["mean_steps_mean"], 4),
                    "mean_steps_sd": round(m["mean_steps_sd"], 4),
                    "rho_mean": round(m["rho_mean"], 4),
                    "rho_sd": round(m["rho_sd"], 4),
                    "grokked_count": m["grokked_count"],
                    "train_s_mean": round(m["train_s_mean"], 3),
                    "peak_vram_mb_mean": round(m["peak_vram_mb_mean"], 3) if m["peak_vram_mb_mean"] is not None else "",
                    "kappa_dynamic_range": round(m["kappa_dynamic_range"], 3),
                }
            )
        with args.out_mode_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)

    md = render_report(tier1_stats, tier1_meta, systems_payload)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md)
    print(f"Wrote report to {args.out_md} and paired tests to {args.out_tests_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
