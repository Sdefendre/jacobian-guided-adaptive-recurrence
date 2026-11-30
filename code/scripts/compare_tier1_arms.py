#!/usr/bin/env python3
"""Compare several train_tier1.py JSON runs ("arms") of the same task/modes/seeds.

Produces a Markdown report (per-arm summary, per-depth table, paired per-seed deltas
between two arms) and a 2x2 comparison figure.

Example:
    python code/scripts/compare_tier1_arms.py \
        --arm "Issue #1 (M4 Pro)=experiments/tier1_pointer_chase_5seed.json" \
        --arm "no warmup (M4)=experiments/tier1_pointer_chase_nowarmup_macmini_5seed.json" \
        --arm "warmup 10 ep=experiments/tier1_pointer_chase_klwarmup10_5seed.json" \
        --paired "no warmup (M4)" "warmup 10 ep" \
        --out-md report.md --out-png compare.png
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

MODE_ORDER = (
    "fixed",
    "pondernet",
    "residual_only",
    "random_probe",
    "jgar_dir",
    "jgar_fd",
    "jgar_hutch",
    "jgar_full",
)
# Two-sided 95% Student-t critical values by degrees of freedom (n - 1).
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
ARM_COLORS = ("#8a8984", "#2a78d6", "#eb6834", "#1baf7a", "#eda100")

Rows = Dict[str, Dict[int, dict]]  # mode -> seed -> row


def load_arm(path: Path) -> Rows:
    rows = json.loads(path.read_text())
    out: Rows = {}
    for r in rows:
        out.setdefault(r["mode"], {})[int(r["seed"])] = r
    return out


def ms(vals: Sequence[float], scale: float = 1.0, dec: int = 1) -> str:
    v = [x * scale for x in vals]
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{dec}f}"
    return f"{statistics.mean(v):.{dec}f} ± {statistics.stdev(v):.{dec}f}"


def metric(arm: Rows, mode: str, split: str, key: str) -> List[float]:
    return [float(r[split][key]) for _, r in sorted(arm.get(mode, {}).items())]


def depth_metric(arm: Rows, mode: str, k: str, key: str) -> List[float]:
    return [float(r["id"]["by_depth"][k][key]) for _, r in sorted(arm.get(mode, {}).items())]


def modes_of(arms: Dict[str, Rows]) -> List[str]:
    present = {m for a in arms.values() for m in a}
    return [m for m in MODE_ORDER if m in present] + sorted(present - set(MODE_ORDER))


def summary_table(arms: Dict[str, Rows]) -> str:
    lines = [
        "| Mode | Arm | ID Acc (%) | OOD Acc (%) | Mean Steps (ID) | Depth ρ (ID) | Train s / seed |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for mode in modes_of(arms):
        for label, arm in arms.items():
            if mode not in arm:
                continue
            train_s = [float(r["train_seconds"]) for r in arm[mode].values()]
            lines.append(
                f"| `{mode}` | {label} | {ms(metric(arm, mode, 'id', 'accuracy'), 100)} | "
                f"{ms(metric(arm, mode, 'ood', 'accuracy'), 100)} | {ms(metric(arm, mode, 'id', 'mean_steps'), 1, 2)} | "
                f"{ms(metric(arm, mode, 'id', 'depth_spearman'), 1, 3)} | {statistics.mean(train_s):.1f} |"
            )
    return "\n".join(lines)


def depth_table(arms: Dict[str, Rows]) -> str:
    any_arm = next(iter(arms.values()))
    any_row = next(iter(next(iter(any_arm.values())).values()))
    ks = sorted(any_row["id"]["by_depth"].keys(), key=int)
    lines = [
        "| Mode | Arm | " + " | ".join(f"k={k}" for k in ks) + " |",
        "|---|---|" + "---|" * len(ks),
    ]
    for mode in modes_of(arms):
        for label, arm in arms.items():
            if mode not in arm:
                continue
            cells = []
            for k in ks:
                acc = statistics.mean(depth_metric(arm, mode, k, "accuracy")) * 100
                st = statistics.mean(depth_metric(arm, mode, k, "mean_steps"))
                cells.append(f"{acc:.1f}% ({st:.2f})")
            lines.append(f"| `{mode}` | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_delta(a: List[float], b: List[float]) -> Tuple[float, float, int, int]:
    """Mean of (b - a), half-width of the 95% t-interval, #seeds b > a, n."""
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    mean = statistics.mean(d)
    hw = T95.get(n - 1, 1.96) * statistics.stdev(d) / math.sqrt(n) if n > 1 else float("nan")
    return mean, hw, sum(1 for x in d if x > 0), n


def paired_table(arms: Dict[str, Rows], ref: str, new: str) -> str:
    a, b = arms[ref], arms[new]
    lines = [
        f"Per-seed paired Δ = ({new}) − ({ref}); same seed ⇒ identical data splits & init. "
        "Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.",
        "",
        "| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    def cell(x: List[float], y: List[float], scale: float, dec: int) -> str:
        m, hw, wins, n = paired_delta([v * scale for v in x], [v * scale for v in y])
        return f"{m:+.{dec}f} ± {hw:.{dec}f} ({wins}/{n})"

    for mode in modes_of(arms):
        if mode not in a or mode not in b:
            continue
        seeds = sorted(set(a[mode]) & set(b[mode]))
        sub_a = {mode: {s: a[mode][s] for s in seeds}}
        sub_b = {mode: {s: b[mode][s] for s in seeds}}
        lines.append(
            f"| `{mode}` | {cell(metric(sub_a, mode, 'id', 'accuracy'), metric(sub_b, mode, 'id', 'accuracy'), 100, 1)} | "
            f"{cell(metric(sub_a, mode, 'ood', 'accuracy'), metric(sub_b, mode, 'ood', 'accuracy'), 100, 1)} | "
            f"{cell(metric(sub_a, mode, 'id', 'mean_steps'), metric(sub_b, mode, 'id', 'mean_steps'), 1, 2)} | "
            f"{cell(metric(sub_a, mode, 'id', 'depth_spearman'), metric(sub_b, mode, 'id', 'depth_spearman'), 1, 3)} | "
            f"{cell(depth_metric(sub_a, mode, '3', 'accuracy'), depth_metric(sub_b, mode, '3', 'accuracy'), 100, 1)} | "
            f"{cell(depth_metric(sub_a, mode, '4', 'accuracy'), depth_metric(sub_b, mode, '4', 'accuracy'), 100, 1)} |"
        )
    return "\n".join(lines)


def per_seed_table(arms: Dict[str, Rows]) -> str:
    lines = ["| Mode | Arm | per-seed ID Acc % (ρ) |", "|---|---|---|"]
    for mode in modes_of(arms):
        for label, arm in arms.items():
            if mode not in arm:
                continue
            cells = [
                f"s{s}: {r['id']['accuracy'] * 100:.1f} ({r['id']['depth_spearman']:+.2f})"
                for s, r in sorted(arm[mode].items())
            ]
            lines.append(f"| `{mode}` | {label} | " + ", ".join(cells) + " |")
    return "\n".join(lines)


def plot(arms: Dict[str, Rows], out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    modes = modes_of(arms)
    labels = list(arms.keys())
    colors = {lab: ARM_COLORS[i % len(ARM_COLORS)] for i, lab in enumerate(labels)}
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.6), dpi=150)
    fig.patch.set_facecolor("#fcfcfb")
    n_arms = len(labels)
    width = 0.8 / n_arms
    x = list(range(len(modes)))

    def grouped(ax, split: str, key: str, scale: float, ylabel: str, ttl: str, ylim=None):
        for i, lab in enumerate(labels):
            arm = arms[lab]
            means, sds, xs = [], [], []
            for j, m in enumerate(modes):
                vals = [v * scale for v in metric(arm, m, split, key)]
                if not vals:
                    continue
                xs.append(j - 0.4 + width * (i + 0.5))
                means.append(statistics.mean(vals))
                sds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)
            ax.bar(xs, means, width * 0.9, yerr=sds, capsize=2, color=colors[lab], label=lab,
                   error_kw={"elinewidth": 0.9, "ecolor": muted})
        ax.set_xticks(x)
        ax.set_xticklabels(modes, rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(ttl, fontweight="bold", color=ink, loc="left")
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        if ylim:
            ax.set_ylim(*ylim)

    grouped(axes[0, 0], "id", "accuracy", 100, "ID accuracy (%)", "(a) ID accuracy, mean ± SD over seeds", (0, 128))
    axes[0, 0].set_yticks(range(0, 101, 20))
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper center", ncol=2)
    grouped(axes[0, 1], "id", "depth_spearman", 1, "Spearman ρ(E[T|x], k)", "(b) Depth alignment ρ (ID), mean ± SD", (-1, 1))
    axes[0, 1].axhline(0, color=muted, linewidth=0.8)

    adaptive = [m for m in modes if m != "fixed"]
    any_row = next(iter(next(iter(arms[labels[0]].values())).values()))
    ks = sorted(any_row["id"]["by_depth"].keys(), key=int)
    for ax, key, scale, ylabel, ttl in (
        (axes[1, 0], "accuracy", 100, "ID accuracy (%)", "(c) Accuracy by hop depth k — adaptive modes pooled"),
        (axes[1, 1], "mean_steps", 1, "E[T | k]", "(d) Expected halting step by hop depth k — adaptive modes pooled"),
    ):
        for lab in labels:
            pooled = [[v * scale for m in adaptive for v in depth_metric(arms[lab], m, k, key)] for k in ks]
            if not all(pooled):
                continue
            mean = [statistics.mean(p) for p in pooled]
            sem = [statistics.stdev(p) / math.sqrt(len(p)) if len(p) > 1 else 0.0 for p in pooled]
            ax.errorbar([int(k) for k in ks], mean, yerr=sem, color=colors[lab], marker="o", markersize=6,
                        linewidth=2, capsize=3, label=lab)
        if key == "accuracy":
            for lab in labels:
                if "fixed" in arms[lab]:
                    fixed = [statistics.mean(depth_metric(arms[lab], "fixed", k, key)) * 100 for k in ks]
                    ax.plot([int(k) for k in ks], fixed, color=colors[lab], linestyle=":", linewidth=1.4)
            ax.text(0.99, 0.02, "dotted = fixed T=6 of same arm; bars = ±1 SEM (7 modes × seeds)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=muted)
            ax.set_ylim(0, 105)
        ax.set_xticks([int(k) for k in ks])
        ax.set_xlabel("hop depth k (ID)")
        ax.set_ylabel(ylabel)
        ax.set_title(ttl, fontweight="bold", color=ink, loc="left")
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8)

    for ax in axes.flat:
        ax.set_facecolor("#fcfcfb")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    if title:
        fig.suptitle(title, fontweight="bold", color=ink, x=0.01, ha="left")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved comparison plot to {out_png}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help="LABEL=path/to/results.json (repeatable, ordered)")
    p.add_argument("--paired", nargs=2, action="append", default=[], metavar=("REF", "NEW"),
                   help="Add a paired per-seed delta table NEW − REF (repeatable)")
    p.add_argument("--out-md", type=Path)
    p.add_argument("--out-png", type=Path)
    p.add_argument("--title", default="")
    args = p.parse_args(argv)

    arms: Dict[str, Rows] = {}
    for spec in args.arm:
        label, _, path = spec.rpartition("=")  # labels may contain "="
        arms[label] = load_arm(Path(path))

    parts = ["## Summary (mean ± SD over seeds)", "", summary_table(arms), "",
             "## Per-depth ID accuracy (mean E[T|k] in parentheses), mean over seeds", "", depth_table(arms)]
    for ref, new in args.paired:
        parts += ["", f"## Paired deltas: {new} vs {ref}", "", paired_table(arms, ref, new)]
    parts += ["", "## Per-seed ID accuracy (ρ)", "", per_seed_table(arms), ""]
    md = "\n".join(parts)
    if args.out_md:
        args.out_md.write_text(md)
        print(f"Saved Markdown report to {args.out_md}")
    else:
        print(md)
    if args.out_png:
        plot(arms, args.out_png, args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
