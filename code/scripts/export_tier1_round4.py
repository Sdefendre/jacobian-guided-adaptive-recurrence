#!/usr/bin/env python3
"""Per-seed export and figure for Tier 1 round 4 (companion to analyze_tier1_round4.py).

Writes, from the same arm specs the pre-registered analysis uses:
  * a long CSV of per-run values (arm, mode, seed, ID, OOD, k=2/3/4, rho, E[T], stalled, train_seconds),
  * a JSON with the per-seed paired differences behind every pre-registered test
    (Part A: fixed 90-30 for k=3, k=4, stalled; Part B: pooled JGAR - random_probe for ID, rho, E[T];
    optionally Part C: adaptive mean 180-90 for k=3, k=4, ID, OOD) with mean, 95% t half-width and verdict,
  * a figure of those per-seed differences with mean and 95% t interval.

This script does not define any new test: every quantity comes from analyze_tier1_round4's metrics,
pooling and decision rule.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from analyze_tier1_round4 import (  # noqa: E402
    JGAR_MODES,
    METRICS,
    STALL_THRESHOLD,
    paired_ci,
    pooled,
    seeds_with,
    verdict,
)
from compare_tier1_arms import MODE_ORDER, Rows, load_arm_spec  # noqa: E402

CSV_METRICS = ("ID", "OOD", "k2", "k3", "k4", "rho", "E[T]")
ADAPTIVE_C = ("pondernet", "random_probe", "jgar_fd")


def stalled(row: dict) -> float:
    return 1.0 if row["id"]["accuracy"] < STALL_THRESHOLD else 0.0


def per_run_rows(arms: Dict[str, Rows]) -> List[dict]:
    out = []
    for arm_name, arm in arms.items():
        for mode in [m for m in MODE_ORDER if m in arm] + sorted(m for m in arm if m not in MODE_ORDER):
            for seed, r in sorted(arm[mode].items()):
                rec = {"arm": arm_name, "mode": mode, "seed": seed}
                for name in CSV_METRICS:
                    rec[name] = METRICS[name][0](r)
                rec["stalled"] = stalled(r)
                rec["train_seconds"] = r.get("train_seconds")
                out.append(rec)
    return out


def _test(label: str, diffs: List[float], seeds: Sequence[int], direction: int, scale: float, unit: str) -> dict:
    m, hw, n = paired_ci(diffs)
    return {
        "label": label,
        "n": n,
        "seeds": list(seeds),
        "per_seed_diff": diffs,
        "mean": m,
        "half_width_95": hw,
        "ci_low": m - hw,
        "ci_high": m + hw,
        "direction": direction,
        "verdict": verdict(m, hw, direction) if direction else "descriptive",
        "display_scale": scale,
        "unit": unit,
    }


def paired_tests(e30: Rows, e90: Rows, seeds: Sequence[int], e180: Optional[Rows] = None,
                 c_seeds: Sequence[int] = ()) -> Dict[str, dict]:
    seeds_with(e30, ["fixed"], seeds)
    seeds_with(e90, list(JGAR_MODES) + ["random_probe", "fixed"], seeds)
    tests: Dict[str, dict] = {}
    for name, label in (("k3", "P1 fixed k=3 (90-30)"), ("k4", "P1 fixed k=4 (90-30)")):
        f, scale, unit = METRICS[name]
        d = [f(e90["fixed"][s]) - f(e30["fixed"][s]) for s in seeds]
        tests[f"A_{name}"] = _test(label, d, seeds, +1, scale, unit)
    d = [stalled(e90["fixed"][s]) - stalled(e30["fixed"][s]) for s in seeds]
    tests["A_stall"] = _test("P2 fixed stalled indicator (90-30)", d, seeds, -1, 1.0, "")
    for name, label, direction in (("ID", "H1 pooled JGAR - random_probe, ID", +1),
                                   ("rho", "H2 pooled JGAR - random_probe, depth rho", +1),
                                   ("E[T]", "pooled JGAR - random_probe, E[T] (compute match)", 0)):
        f, scale, unit = METRICS[name]
        d = [pooled(e90, JGAR_MODES, s, f) - f(e90["random_probe"][s]) for s in seeds]
        tests[f"B_{name}"] = _test(label, d, seeds, direction, scale, unit)
    if e180 is not None:
        seeds_with(e90, list(ADAPTIVE_C) + ["fixed"], c_seeds)
        seeds_with(e180, list(ADAPTIVE_C) + ["fixed"], c_seeds)
        for name, direction in (("k3", +1), ("k4", +1), ("ID", 0), ("OOD", 0)):
            f, scale, unit = METRICS[name]
            d = [pooled(e180, ADAPTIVE_C, s, f) - pooled(e90, ADAPTIVE_C, s, f) for s in c_seeds]
            tests[f"C_{name}"] = _test(f"Part C adaptive {name} (180-90, exploratory)", d, c_seeds, direction, scale, unit)
    return tests


def arm_summary_md(arms: Dict[str, Rows], seeds_by_arm: Dict[str, Sequence[int]]) -> str:
    """Per arm and mode: mean ± 95% t half-width across seeds (not paired) for each metric."""
    from compare_tier1_arms import t_critical
    import math
    import statistics

    cols = ("ID", "k3", "k4", "OOD", "rho", "E[T]")
    lines = []
    for arm_name, arm in arms.items():
        seeds = list(seeds_by_arm[arm_name])
        lines += [f"#### Arm `{arm_name}` (seeds {seeds[0]}–{seeds[-1]} where present, n per mode in the table; mean ± 95% t half-width across seeds, not paired)", "",
                  "| Mode | n | ID (%) | k=3 (%) | k=4 (%) | OOD (%) | ρ | E[T] | stalled (ID < 85%) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for mode in [m for m in MODE_ORDER if m in arm]:
            ss = [s for s in seeds if s in arm[mode]]
            if len(ss) < 2:
                continue
            cells = []
            for name in cols:
                f, scale, _ = METRICS[name]
                v = [f(arm[mode][s]) * scale for s in ss]
                hw = t_critical(len(v) - 1, 0.95) * statistics.stdev(v) / math.sqrt(len(v))
                dec = 3 if name == "rho" else (2 if name == "E[T]" else 1)
                cells.append(f"{statistics.mean(v):.{dec}f} ± {hw:.{dec}f}")
            st = int(sum(stalled(arm[mode][s]) for s in ss))
            lines.append(f"| `{mode}` | {len(ss)} | " + " | ".join(cells) + f" | {st}/{len(ss)} |")
        lines.append("")
    return "\n".join(lines)


def plot(tests: Dict[str, dict], keys: Sequence[str], out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, accent, grid = "#1f1f1e", "#6b6a66", "#2a78d6", "#d9d8d3"
    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.8), squeeze=False)
    for ax, key in zip(axes[0], keys):
        t = tests[key]
        sc = t["display_scale"]
        ys = [d * sc for d in t["per_seed_diff"]]
        xs = [0.4 * (i / max(1, len(ys) - 1) - 0.5) for i in range(len(ys))]  # seed order, no overlap
        ax.axhline(0, color=muted, lw=1, zorder=1)
        ax.scatter(xs, ys, s=28, color="#8a8984", edgecolor="white", linewidth=1, zorder=2, label="per seed")
        ax.errorbar([0.45], [t["mean"] * sc], yerr=[[t["half_width_95"] * sc]], fmt="o", ms=7, color=accent,
                    ecolor=accent, elinewidth=2, capsize=5, zorder=3, label="mean ± 95% t")
        unit = f" ({t['unit']})" if t["unit"] else ""
        ax.set_title(f"{t['label']}\n{t['verdict']}", fontsize=9, color=ink)
        ax.set_ylabel(f"paired Δ{unit}", fontsize=9, color=ink)
        ax.set_xlim(-0.4, 0.8)
        ax.set_xticks([])
        ax.grid(axis="y", color=grid, lw=0.6)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=muted, labelsize=8)
        ax.annotate(f"{t['mean'] * sc:+.{3 if t['unit'] == '' else 1}f}", (0.45, t["mean"] * sc),
                    xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=ink)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=2)
    fig.suptitle(title, fontsize=10, color=ink)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e30", required=True)
    p.add_argument("--e90", required=True)
    p.add_argument("--e180", default="")
    p.add_argument("--seeds", default="0-14")
    p.add_argument("--part-c-seeds", default="0-4")
    p.add_argument("--out-csv", type=Path)
    p.add_argument("--out-json", type=Path)
    p.add_argument("--out-png", type=Path)
    p.add_argument("--out-arm-md", type=Path, help="per-arm, per-mode mean ± 95%% t table")
    args = p.parse_args(argv)

    def parse_seeds(text: str) -> List[int]:
        if "-" in text and "," not in text:
            lo, hi = text.split("-")
            return list(range(int(lo), int(hi) + 1))
        return [int(x) for x in text.split(",") if x.strip()]

    seeds = parse_seeds(args.seeds)
    arms = {"e30": load_arm_spec(args.e30), "e90": load_arm_spec(args.e90)}
    e180 = load_arm_spec(args.e180) if args.e180 else None
    if e180 is not None:
        arms["e180"] = e180
    tests = paired_tests(arms["e30"], arms["e90"], seeds, e180, parse_seeds(args.part_c_seeds))
    if args.out_csv:
        rows = per_run_rows(arms)
        with args.out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved per-run CSV ({len(rows)} rows) to {args.out_csv}")
    if args.out_json:
        payload = {"sources": {"e30": args.e30, "e90": args.e90, "e180": args.e180}, "seeds": seeds,
                   "stall_threshold": STALL_THRESHOLD, "jgar_modes": list(JGAR_MODES), "tests": tests}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved per-seed paired differences to {args.out_json}")
    if args.out_arm_md:
        c_seeds = parse_seeds(args.part_c_seeds)
        sba = {"e30": seeds, "e90": seeds, "e180": c_seeds}
        sub = {k: v for k, v in arms.items()}
        if e180 is not None:  # Part C compares on its own seeds: also show e90 restricted to them
            sub = {"e90 (Part C seeds)": arms["e90"], "e180": e180}
            sba["e90 (Part C seeds)"] = c_seeds
        args.out_arm_md.write_text(arm_summary_md(sub, sba))
        print(f"Saved per-arm summary to {args.out_arm_md}")
    if args.out_png:
        keys = ["A_k3", "A_k4", "A_stall", "B_ID", "B_rho"]
        title = f"Tier 1 round 4 pre-registered tests, n = {len(seeds)} seeds (paired per seed)"
        if e180 is not None:
            keys = ["C_k3", "C_k4", "C_ID", "C_OOD"]
            title = "Tier 1 round 4 Part C (exploratory): 180 − 90 epochs, adaptive mean"
        plot(tests, keys, args.out_png, title)
        print(f"Saved figure to {args.out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
