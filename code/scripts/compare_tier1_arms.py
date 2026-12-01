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
ARM_COLORS = ("#8a8984", "#2a78d6", "#eb6834", "#1baf7a", "#eda100")

Rows = Dict[str, Dict[int, dict]]  # mode -> seed -> row


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta (Numerical Recipes, Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c if abs(1.0 + aa / c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(ln_front) * _betacf(a, b, x) / a
    return 1.0 - math.exp(ln_front) * _betacf(b, a, 1.0 - x) / b


def t_critical(df: int, confidence: float = 0.95) -> float:
    """Two-sided Student-t critical value t_{(1+conf)/2, df} (pure Python, no scipy)."""
    if df < 1:
        return float("nan")
    tail = (1.0 - confidence) / 2.0  # upper-tail probability

    def upper_tail(t: float) -> float:  # P(T > t) for t >= 0
        return 0.5 * _reg_inc_beta(df / 2.0, 0.5, df / (df + t * t))

    lo, hi = 0.0, 1.0
    while upper_tail(hi) > tail:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if upper_tail(mid) > tail:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load_arm(path: Path) -> Rows:
    rows = json.loads(path.read_text())
    out: Rows = {}
    for r in rows:
        out.setdefault(r["mode"], {})[int(r["seed"])] = r
    return out


def load_arm_spec(spec: str) -> Rows:
    """Load one arm from ``path`` or from seed-split files joined with '+' (``a.json+b.json``).

    Rows are merged by (mode, seed); a duplicate (mode, seed) across files is an error, so a
    seed can never be silently counted twice or overwritten.
    """
    merged: Rows = {}
    for part in spec.split("+"):
        for mode, rows in load_arm(Path(part)).items():
            dest = merged.setdefault(mode, {})
            for seed, row in rows.items():
                if seed in dest:
                    raise ValueError(f"duplicate (mode={mode}, seed={seed}) when merging {spec!r}")
                dest[seed] = row
    return {m: dict(sorted(r.items())) for m, r in merged.items()}


def ms(vals: Sequence[float], scale: float = 1.0, dec: int = 1) -> str:
    v = [x * scale for x in vals]
    if not v:
        return "—"
    if len(v) == 1:
        return f"{v[0]:.{dec}f}"
    return f"{statistics.mean(v):.{dec}f} ± {statistics.stdev(v):.{dec}f}"


def metric(arm: Rows, mode: str, split: str, key: str) -> List[float]:
    return [float(r[split][key]) for _, r in sorted(arm.get(mode, {}).items())]


READOUT_KEY = "last_step_readout"  # derived: accuracy of the final recurrent step's own readout


def _depth_value(entry: dict, key: str):
    if key == READOUT_KEY:
        steps = entry.get("step_accuracy") or []
        return float(steps[-1]) if steps else None
    return float(entry[key])


def depth_by_seed(arm: Rows, mode: str, k: str, key: str) -> Dict[int, float]:
    """Seed -> per-depth metric, only for seeds whose ID eval split contains depth k (and the metric)."""
    out: Dict[int, float] = {}
    for s, r in sorted(arm.get(mode, {}).items()):
        entry = r["id"]["by_depth"].get(k)
        if entry is None:
            continue
        v = _depth_value(entry, key)
        if v is not None:
            out[s] = v
    return out


def has_readout(arm: Rows) -> bool:
    return any(
        e.get("step_accuracy") for rows in arm.values() for r in rows.values() for e in r["id"]["by_depth"].values()
    )


def depth_metric(arm: Rows, mode: str, k: str, key: str) -> List[float]:
    return list(depth_by_seed(arm, mode, k, key).values())


def all_depths(arms: Dict[str, Rows]) -> List[str]:
    ks = {k for arm in arms.values() for rows in arm.values() for r in rows.values() for k in r["id"]["by_depth"]}
    return sorted(ks, key=int)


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
    ks = all_depths(arms)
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
                accs = depth_metric(arm, mode, k, "accuracy")
                if not accs:
                    cells.append("—")
                    continue
                acc = statistics.mean(accs) * 100
                st = statistics.mean(depth_metric(arm, mode, k, "mean_steps"))
                cells.append(f"{acc:.1f}% ({st:.2f})")
            lines.append(f"| `{mode}` | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def readout_table(arms: Dict[str, Rows]) -> str:
    """Final-step readout accuracy by depth (diagnostic; independent of the halting distribution)."""
    ks = all_depths(arms)
    lines = [
        "| Mode | Arm | " + " | ".join(f"k={k}" for k in ks) + " |",
        "|---|---|" + "---:|" * len(ks),
    ]
    for mode in modes_of(arms):
        for label, arm in arms.items():
            if mode not in arm or not has_readout(arm):
                continue
            cells = []
            for k in ks:
                vals = depth_metric(arm, mode, k, READOUT_KEY)
                cells.append(ms(vals, 100) if vals else "—")
            lines.append(f"| `{mode}` | {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_delta(a: List[float], b: List[float]) -> Tuple[float, float, int, int]:
    """Mean of (b - a), half-width of the 95% t-interval, #seeds b > a, n."""
    d = [y - x for x, y in zip(a, b)]
    n = len(d)
    mean = statistics.mean(d)
    hw = t_critical(n - 1) * statistics.stdev(d) / math.sqrt(n) if n > 1 else float("nan")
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
        if len(x) < 2:
            return "—"
        m, hw, wins, n = paired_delta([v * scale for v in x], [v * scale for v in y])
        return f"{m:+.{dec}f} ± {hw:.{dec}f} ({wins}/{n})"

    def depth_cell(mode: str, k: str) -> str:
        da = depth_by_seed(a, mode, k, "accuracy")
        db = depth_by_seed(b, mode, k, "accuracy")
        common = sorted(set(da) & set(db))  # only seeds where both arms evaluated depth k
        return cell([da[s] for s in common], [db[s] for s in common], 100, 1)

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
            f"{depth_cell(mode, '3')} | {depth_cell(mode, '4')} |"
        )
    if has_readout(a) and has_readout(b):
        lines += [
            "",
            "Final-step readout accuracy (diagnostic: argmax of the last recurrent step's own logits, "
            "ignoring the halting distribution), paired Δ by depth:",
            "",
            "| Mode | Δ k=1 (pp) | Δ k=2 (pp) | Δ k=3 (pp) | Δ k=4 (pp) |",
            "|---|---:|---:|---:|---:|",
        ]

        def readout_cell(mode: str, k: str) -> str:
            da = depth_by_seed(a, mode, k, READOUT_KEY)
            db = depth_by_seed(b, mode, k, READOUT_KEY)
            common = sorted(set(da) & set(db))
            return cell([da[s] for s in common], [db[s] for s in common], 100, 1)

        for mode in modes_of(arms):
            if mode not in a or mode not in b:
                continue
            lines.append(f"| `{mode}` | " + " | ".join(readout_cell(mode, k) for k in ("1", "2", "3", "4")) + " |")
    return "\n".join(lines)


def grok_table(arms: Dict[str, Rows], threshold: float) -> str:
    """Count runs whose ID accuracy reaches ``threshold`` (a fraction), per mode and arm."""
    labels = list(arms)
    lines = [
        "| Mode | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    totals = {lab: [0, 0] for lab in labels}
    for mode in modes_of(arms):
        cells = []
        for lab in labels:
            rows = arms[lab].get(mode, {})
            hit = sum(1 for r in rows.values() if float(r["id"]["accuracy"]) >= threshold)
            cells.append(f"{hit}/{len(rows)}" if rows else "—")
            if mode != "fixed":
                totals[lab][0] += hit
                totals[lab][1] += len(rows)
        lines.append(f"| `{mode}` | " + " | ".join(cells) + " |")
    lines.append("| **adaptive total** | " + " | ".join(f"**{h}/{n}**" for h, n in totals.values()) + " |")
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
    ks = all_depths(arms)
    for ax, key, scale, ylabel, ttl in (
        (axes[1, 0], "accuracy", 100, "ID accuracy (%)", "(c) Accuracy by hop depth k — adaptive modes pooled"),
        (axes[1, 1], "mean_steps", 1, "E[T | k]", "(d) Expected halting step by hop depth k — adaptive modes pooled"),
    ):
        for lab in labels:
            # Average the adaptive modes within each seed first (modes sharing a seed share data),
            # then take mean ± SEM across seeds.
            xs, mean, sem = [], [], []
            for k in ks:
                per_seed: Dict[int, List[float]] = {}
                for m in adaptive:
                    for s, v in depth_by_seed(arms[lab], m, k, key).items():
                        per_seed.setdefault(s, []).append(v * scale)
                seed_means = [statistics.mean(v) for v in per_seed.values()]
                if not seed_means:
                    continue
                xs.append(int(k))
                mean.append(statistics.mean(seed_means))
                sem.append(statistics.stdev(seed_means) / math.sqrt(len(seed_means)) if len(seed_means) > 1 else 0.0)
            if not xs:
                continue
            ax.errorbar(xs, mean, yerr=sem, color=colors[lab], marker="o", markersize=6,
                        linewidth=2, capsize=3, label=lab)
        if key == "accuracy":
            for lab in labels:
                if "fixed" in arms[lab]:
                    fk = [k for k in ks if depth_metric(arms[lab], "fixed", k, key)]
                    fixed = [statistics.mean(depth_metric(arms[lab], "fixed", k, key)) * 100 for k in fk]
                    ax.plot([int(k) for k in fk], fixed, color=colors[lab], linestyle=":", linewidth=1.4)
            ax.text(0.99, 0.02, "dotted = fixed T=6 of same arm; bars = ±1 SEM across seeds (modes averaged within seed)",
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


def chance_accuracy(arms: Dict[str, Rows]) -> float | None:
    """Chance accuracy (%) = 100 / num_classes from the logged configs; None if absent or inconsistent."""
    classes = {
        int(r["config"]["num_classes"])
        for arm in arms.values()
        for rows in arm.values()
        for r in rows.values()
        if isinstance(r.get("config"), dict) and r["config"].get("num_classes")
    }
    return 100.0 / classes.pop() if len(classes) == 1 else None


def plot_readout(arms: Dict[str, Rows], out_png: Path, title: str, depths: Sequence[str] = ("3", "4")) -> None:
    """Per-step readout accuracy curves (t = 1..T) at the given hop depths, adaptive modes pooled per seed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [lab for lab in arms if has_readout(arms[lab])]
    if not labels:
        print("No per-step readout data; skipping readout plot")
        return
    colors = {lab: ARM_COLORS[i % len(ARM_COLORS)] for i, lab in enumerate(arms)}
    ink, muted, grid = "#0b0b0b", "#52514e", "#e4e3df"
    chance = chance_accuracy(arms)
    fig, axes = plt.subplots(1, len(depths), figsize=(6.2 * len(depths), 4.2), dpi=150, squeeze=False)
    fig.patch.set_facecolor("#fcfcfb")
    for ax, k in zip(axes[0], depths):
        for lab in labels:
            arm = arms[lab]
            adaptive = [m for m in modes_of({lab: arm}) if m != "fixed"]
            per_seed: Dict[int, List[List[float]]] = {}
            for m in adaptive:
                for s, r in arm[m].items():
                    e = r["id"]["by_depth"].get(k)
                    if e and e.get("step_accuracy"):
                        per_seed.setdefault(s, []).append([v * 100 for v in e["step_accuracy"]])
            if not per_seed:
                continue
            seed_curves = [[statistics.mean(col) for col in zip(*curves)] for curves in per_seed.values()]
            t = list(range(1, len(seed_curves[0]) + 1))
            mean = [statistics.mean(col) for col in zip(*seed_curves)]
            sem = [statistics.stdev(col) / math.sqrt(len(col)) if len(col) > 1 else 0.0 for col in zip(*seed_curves)]
            ax.errorbar(t, mean, yerr=sem, color=colors[lab], marker="o", markersize=5, linewidth=2, capsize=3,
                        label=f"{lab} (adaptive, pooled)")
            if "fixed" in arm:
                fixed_curves = [
                    [v * 100 for v in r["id"]["by_depth"][k]["step_accuracy"]]
                    for r in arm["fixed"].values()
                    if k in r["id"]["by_depth"] and r["id"]["by_depth"][k].get("step_accuracy")
                ]
                if fixed_curves:
                    ax.plot(t, [statistics.mean(c) for c in zip(*fixed_curves)], color=colors[lab], linestyle=":",
                            linewidth=1.4)
        if chance is not None:
            ax.axhline(chance, color=muted, linewidth=0.8, linestyle="--")
        ax.set_xlabel("recurrent step t (readout of step t's own logits)")
        ax.set_ylabel("ID accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Per-step readout accuracy, k={k} hops", fontweight="bold", color=ink, loc="left")
        ax.grid(color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_facecolor("#fcfcfb")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=7.5, loc="upper left")
    chance_note = f"dashed = chance ({chance:.1f}%); " if chance is not None else ""
    axes[0][-1].text(0.99, 0.02, f"dotted = fixed T=6 of same arm; {chance_note}bars = ±1 SEM across seeds",
                     transform=axes[0][-1].transAxes, ha="right", va="bottom", fontsize=7, color=muted)
    if title:
        fig.suptitle(title, fontweight="bold", color=ink, x=0.01, ha="left")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved readout plot to {out_png}")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", action="append", required=True, help="LABEL=path/to/results.json, or LABEL=a.json+b.json to merge seed-split files (repeatable, ordered)")
    p.add_argument("--paired", nargs=2, action="append", default=[], metavar=("REF", "NEW"),
                   help="Add a paired per-seed delta table NEW − REF (repeatable)")
    p.add_argument("--out-md", type=Path)
    p.add_argument("--out-png", type=Path)
    p.add_argument("--out-readout-png", type=Path, help="Per-step readout accuracy figure (needs step_accuracy logs)")
    p.add_argument("--title", default="")
    p.add_argument("--grok-threshold", type=float, default=None,
                   help="If set (fraction, e.g. 0.85), add a table counting runs with ID accuracy >= threshold")
    args = p.parse_args(argv)

    arms: Dict[str, Rows] = {}
    for spec in args.arm:
        label, _, path = spec.rpartition("=")  # labels may contain "="
        arms[label] = load_arm_spec(path)

    parts = ["## Summary (mean ± SD over seeds)", "", summary_table(arms), "",
             "## Per-depth ID accuracy (mean E[T|k] in parentheses), mean over seeds", "", depth_table(arms)]
    if any(has_readout(a) for a in arms.values()):
        parts += ["", "## Final-step readout accuracy by depth (diagnostic, mean ± SD over seeds)", "",
                  "Accuracy of the last recurrent step's own logits, ignoring the halting distribution. "
                  "Only arms whose JSON logs `step_accuracy` are shown.", "", readout_table(arms)]
    for ref, new in args.paired:
        parts += ["", f"## Paired deltas: {new} vs {ref}", "", paired_table(arms, ref, new)]
    if args.grok_threshold is not None:
        parts += ["", f"## Runs reaching ID accuracy ≥ {args.grok_threshold * 100:.0f}% (grokked; below = stalled)", "",
                  grok_table(arms, args.grok_threshold)]
    parts += ["", "## Per-seed ID accuracy (ρ)", "", per_seed_table(arms), ""]
    md = "\n".join(parts)
    if args.out_md:
        args.out_md.write_text(md)
        print(f"Saved Markdown report to {args.out_md}")
    else:
        print(md)
    if args.out_png:
        plot(arms, args.out_png, args.title)
    if args.out_readout_png:
        plot_readout(arms, args.out_readout_png, args.title)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
