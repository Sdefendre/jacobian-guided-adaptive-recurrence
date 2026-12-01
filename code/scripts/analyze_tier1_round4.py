#!/usr/bin/env python3
"""Pre-registered analysis for Tier 1 round 4 (see experiments/tier1_pointer_chase_round4_PREREG.md).

Part A: `fixed` T=6, 90 vs 30 epochs (P1: k=3 and k=4 rise; P2: stall rate falls).
Part B: pooled JGAR vs `random_probe` at 90 epochs (H1: ID accuracy, H2: depth rho), plus secondary
        per-mode comparisons vs `random_probe` and `residual_only`.
Part C (exploratory): 180 vs 90 epochs for the adaptive mean of pondernet / random_probe / jgar_fd.

Decision rule: a prediction is supported only if its paired 95% Student-t interval excludes zero in the
predicted direction; inside the interval is "not resolved"; excluding zero the other way is "contradicted".

Arm specs use the same syntax as compare_tier1_arms.py (``a.json+b.json`` merges seed-split files).
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from compare_tier1_arms import Rows, load_arm_spec, t_critical  # noqa: E402

JGAR_MODES = ("jgar_dir", "jgar_fd", "jgar_hutch", "jgar_full")
STALL_THRESHOLD = 0.85
Metric = Callable[[dict], float]

METRICS: Dict[str, Tuple[Metric, float, str]] = {
    # name: (extractor, display scale, unit)
    "ID": (lambda r: r["id"]["accuracy"], 100.0, "pp"),
    "OOD": (lambda r: r["ood"]["accuracy"], 100.0, "pp"),
    "k2": (lambda r: r["id"]["by_depth"]["2"]["accuracy"], 100.0, "pp"),
    "k3": (lambda r: r["id"]["by_depth"]["3"]["accuracy"], 100.0, "pp"),
    "k4": (lambda r: r["id"]["by_depth"]["4"]["accuracy"], 100.0, "pp"),
    "rho": (lambda r: r["id"]["depth_spearman"], 1.0, ""),
    "E[T]": (lambda r: r["id"]["mean_steps"], 1.0, "steps"),
}


# ----------------------------------------------------------------------------- pure-python statistics
def paired_ci(diffs: Sequence[float], confidence: float = 0.95) -> Tuple[float, float, int]:
    """Mean, t half-width and n of paired differences."""
    n = len(diffs)
    if n < 2:
        raise ValueError("need at least 2 paired differences")
    mean = statistics.mean(diffs)
    hw = t_critical(n - 1, confidence) * statistics.stdev(diffs) / math.sqrt(n)
    return mean, hw, n


def verdict(mean: float, hw: float, direction: int) -> str:
    """Decision rule: direction=+1 predicts an increase, -1 a decrease."""
    if abs(mean) <= hw or hw != hw:  # inside interval (or undefined)
        return "not resolved"
    return "supported" if (mean > 0) == (direction > 0) else "contradicted"


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b (yes->no) and c (no->yes)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0**n
    return min(1.0, 2.0 * tail)


def required_n(sd: float, delta: float, power: float = 0.80, confidence: float = 0.95, n_max: int = 100000) -> int:
    """Fixed point of n = ((t_{(1+conf)/2, n-1} + t_{power, n-1}) * sd / delta)^2."""
    if sd <= 0:
        return 2
    n = 2
    for _ in range(1000):
        t_a = t_critical(n - 1, confidence)
        t_b = t_critical(n - 1, 2.0 * power - 1.0)  # two-sided (2p-1) => one-sided upper quantile p
        new = max(2, math.ceil(((t_a + t_b) * sd / delta) ** 2))
        if new == n or new > n_max:
            return min(new, n_max)
        n = new
    return n


# ----------------------------------------------------------------------------- helpers
def seeds_with(arm: Rows, modes: Sequence[str], seeds: Sequence[int]) -> List[int]:
    missing = [(m, s) for m in modes for s in seeds if s not in arm.get(m, {})]
    if missing:
        raise ValueError(f"missing runs (mode, seed): {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    return list(seeds)


def pooled(arm: Rows, modes: Sequence[str], seed: int, metric: Metric) -> float:
    return statistics.mean(metric(arm[m][seed]) for m in modes)


def fmt(mean: float, hw: float, scale: float, unit: str, dec: int = 1) -> str:
    u = f" {unit}" if unit else ""
    return f"{mean * scale:+.{dec}f} ± {hw * scale:.{dec}f}{u}"


def ups(diffs: Sequence[float]) -> str:
    return f"{sum(1 for d in diffs if d > 0)}/{len(diffs)}"


# ----------------------------------------------------------------------------- Part A
def part_a(e30: Rows, e90: Rows, seeds: Sequence[int]) -> str:
    seeds_with(e30, ["fixed"], seeds)
    seeds_with(e90, ["fixed"], seeds)
    lines = [
        f"### Part A — `fixed` T=6, 90 vs 30 epochs (n = {len(seeds)} seeds, paired 90 − 30)",
        "",
        "| Prediction / metric | 30 ep mean | 90 ep mean | Paired Δ (95% t) | seeds up | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, direction, label in (("k3", +1, "**P1** k=3 accuracy"), ("k4", +1, "**P1** k=4 accuracy"),
                                   ("ID", 0, "ID accuracy (descriptive)"), ("k2", 0, "k=2 accuracy (descriptive)"),
                                   ("OOD", 0, "OOD accuracy (descriptive)")):
        f, scale, unit = METRICS[name]
        a = [f(e30["fixed"][s]) for s in seeds]
        b = [f(e90["fixed"][s]) for s in seeds]
        d = [y - x for x, y in zip(a, b)]
        m, hw, _ = paired_ci(d)
        v = verdict(m, hw, direction) if direction else "—"
        lines.append(
            f"| {label} | {statistics.mean(a) * scale:.1f}% | {statistics.mean(b) * scale:.1f}% | "
            f"{fmt(m, hw, scale, unit)} | {ups(d)} | {v} |"
        )
    st30 = [1.0 if e30["fixed"][s]["id"]["accuracy"] < STALL_THRESHOLD else 0.0 for s in seeds]
    st90 = [1.0 if e90["fixed"][s]["id"]["accuracy"] < STALL_THRESHOLD else 0.0 for s in seeds]
    d = [y - x for x, y in zip(st30, st90)]
    m, hw, n = paired_ci(d)
    b = sum(1 for x, y in zip(st30, st90) if x == 1 and y == 0)  # stalled -> grokked
    c = sum(1 for x, y in zip(st30, st90) if x == 0 and y == 1)  # grokked -> stalled
    lines += [
        "",
        f"**P2** — stall rate (ID < {STALL_THRESHOLD * 100:.0f}%): {int(sum(st30))}/{n} stalled at 30 epochs → "
        f"{int(sum(st90))}/{n} at 90 epochs. Paired Δ (stalled indicator, 90 − 30) = {m:+.3f} ± {hw:.3f} "
        f"→ **{verdict(m, hw, -1)}**. Discordant pairs: {b} stalled→grokked, {c} grokked→stalled; "
        f"exact McNemar p = {mcnemar_exact(b, c):.3f} (descriptive only).",
        "",
        "Per-seed `fixed` ID accuracy (30 → 90): "
        + ", ".join(f"s{s}: {e30['fixed'][s]['id']['accuracy'] * 100:.1f} → {e90['fixed'][s]['id']['accuracy'] * 100:.1f}" for s in seeds),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Part B
def part_b(e90: Rows, seeds: Sequence[int], id_target: float = 5.0, rho_target: float = 0.10) -> str:
    seeds_with(e90, list(JGAR_MODES) + ["random_probe", "residual_only"], seeds)
    n = len(seeds)
    lines = [f"### Part B — JGAR vs `random_probe` at 90 epochs (n = {n} seeds, paired per seed)", ""]
    lines += [
        "| Hypothesis | pooled JGAR mean | `random_probe` mean | Paired Δ (95% t) | seeds JGAR > rp | Verdict | half-width vs target |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    power_notes = []
    for name, label, target in (("ID", "**H1** ID accuracy", id_target), ("rho", "**H2** depth ρ", rho_target)):
        f, scale, unit = METRICS[name]
        pj = [pooled(e90, JGAR_MODES, s, f) for s in seeds]
        rp = [f(e90["random_probe"][s]) for s in seeds]
        d = [x - y for x, y in zip(pj, rp)]
        m, hw, _ = paired_ci(d)
        v = verdict(m, hw, +1)
        hw_disp = hw * scale
        under = hw_disp > target
        dec = 1 if name == "ID" else 3
        lines.append(
            f"| {label} | {statistics.mean(pj) * scale:.{dec}f} | {statistics.mean(rp) * scale:.{dec}f} | "
            f"{fmt(m, hw, scale, unit, dec)} | {ups(d)} | {v} | ±{hw_disp:.{dec}f} "
            f"{'> ' if under else '≤ '}{target:g} |"
        )
        sd = statistics.stdev(d) * scale
        need = required_n(sd, target)
        status = "underpowered null" if (under and v == "not resolved") else v
        power_notes.append(
            f"- {label}: achieved 95% half-width ±{hw_disp:.{dec}f} (target {target:g}); paired SD {sd:.{dec}f}; "
            f"n for 80% power at Δ = {target:g}: **{need}**. Classification: **{status}**."
        )
    ets = []
    pj_t = [pooled(e90, JGAR_MODES, s, METRICS["E[T]"][0]) for s in seeds]
    rp_t = [METRICS["E[T]"][0](e90["random_probe"][s]) for s in seeds]
    d = [x - y for x, y in zip(pj_t, rp_t)]
    m, hw, _ = paired_ci(d)
    ets.append(
        f"- Compute match (steps): pooled JGAR E[T] − `random_probe` E[T] = {m:+.2f} ± {hw:.2f} steps "
        f"→ {'**not compute-matched in steps** (|Δ| > 0.25)' if abs(m) > 0.25 else 'within the 0.25-step tolerance'}."
    )
    lines += ["", "Power / half-width (pre-registered check):", *power_notes, *ets, ""]

    # Secondary per-mode comparisons
    lines += [
        "#### Secondary (per mode; no multiplicity correction)",
        "",
        "Each cell: paired Δ (mode − reference) ± 95% t half-width, seeds where Δ > 0. "
        "★ = interval excludes zero. ⚠ in the E[T] column = |ΔE[T]| > 0.25 steps (not compute-matched in steps).",
        "",
        "| Mode | vs | Δ ID (pp) | Δ k=3 (pp) | Δ k=4 (pp) | Δ OOD (pp) | Δ ρ | Δ E[T] |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    excl = 0
    total = 0
    for mode in JGAR_MODES:
        for ref in ("random_probe", "residual_only"):
            cells = []
            for name in ("ID", "k3", "k4", "OOD", "rho", "E[T]"):
                f, scale, unit = METRICS[name]
                d = [f(e90[mode][s]) - f(e90[ref][s]) for s in seeds]
                m, hw, _ = paired_ci(d)
                star = abs(m) > hw
                total += 1
                excl += int(star)
                dec = 3 if name == "rho" else (2 if name == "E[T]" else 1)
                flag = " ⚠" if name == "E[T]" and abs(m) > 0.25 else ""
                cells.append(f"{m * scale:+.{dec}f} ± {hw * scale:.{dec}f} ({ups(d)}){' ★' if star else ''}{flag}")
            lines.append(f"| `{mode}` | `{ref}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"{excl} of {total} secondary intervals exclude zero; about {0.05 * total:.1f} would by chance at 95% "
        "if every true difference were zero (no multiplicity correction).",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- Part C (exploratory)
def part_c(e90: Rows, e180: Rows, seeds: Sequence[int], modes: Sequence[str] = ("pondernet", "random_probe", "jgar_fd")) -> str:
    seeds_with(e90, list(modes) + ["fixed"], seeds)
    seeds_with(e180, list(modes) + ["fixed"], seeds)
    lines = [
        f"### Part C (exploratory) — 180 vs 90 epochs, seeds {seeds[0]}–{seeds[-1]} (n = {len(seeds)})",
        "",
        f"Adaptive = mean of {', '.join(f'`{m}`' for m in modes)} within each seed.",
        "",
        "| Quantity | 90 ep mean | 180 ep mean | Paired Δ (180 − 90, 95% t) | seeds up | Verdict |",
        "|---|---:|---:|---:|---:|---|",
    ]
    rows = [("k3", modes, +1, "adaptive k=3 (prediction)"), ("k4", modes, +1, "adaptive k=4 (prediction)"),
            ("ID", modes, 0, "adaptive ID"), ("OOD", modes, 0, "adaptive OOD (k=5–8)"), ("rho", modes, 0, "adaptive ρ"),
            ("k3", ("fixed",), 0, "`fixed` k=3"), ("k4", ("fixed",), 0, "`fixed` k=4"), ("ID", ("fixed",), 0, "`fixed` ID"),
            ("OOD", ("fixed",), 0, "`fixed` OOD (k=5–8)")]
    for name, ms, direction, label in rows:
        f, scale, unit = METRICS[name]
        a = [pooled(e90, ms, s, f) for s in seeds]
        b = [pooled(e180, ms, s, f) for s in seeds]
        d = [y - x for x, y in zip(a, b)]
        m, hw, _ = paired_ci(d)
        dec = 3 if name == "rho" else 1
        suffix = "" if name == "rho" else "%"
        lines.append(
            f"| {label} | {statistics.mean(a) * scale:.{dec}f}{suffix} | {statistics.mean(b) * scale:.{dec}f}{suffix} | "
            f"{fmt(m, hw, scale, unit, dec)} | {ups(d)} | {verdict(m, hw, direction) if direction else '—'} |"
        )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e30", required=True, help="30-epoch arm spec (needs `fixed` for all seeds)")
    p.add_argument("--e90", required=True, help="90-epoch arm spec (all modes, all seeds)")
    p.add_argument("--e180", default="", help="180-epoch arm spec for exploratory Part C")
    p.add_argument("--seeds", default="0-14", help="seed range a-b or comma list")
    p.add_argument("--part-c-seeds", default="0-4")
    p.add_argument("--out-md", type=Path)
    args = p.parse_args(argv)

    def parse_seeds(text: str) -> List[int]:
        if "-" in text and "," not in text:
            lo, hi = text.split("-")
            return list(range(int(lo), int(hi) + 1))
        return [int(x) for x in text.split(",") if x.strip()]

    seeds = parse_seeds(args.seeds)
    e30 = load_arm_spec(args.e30)
    e90 = load_arm_spec(args.e90)
    parts = [part_a(e30, e90, seeds), "", part_b(e90, seeds)]
    if args.e180:
        parts += ["", part_c(e90, load_arm_spec(args.e180), parse_seeds(args.part_c_seeds))]
    md = "\n".join(parts) + "\n"
    if args.out_md:
        args.out_md.write_text(md)
        print(f"Saved round-4 analysis to {args.out_md}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
