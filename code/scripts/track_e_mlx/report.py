"""Audit and summarize Track E MLX tables using only the standard library."""

import argparse
import csv
import gzip
import json
import math
import statistics as st
from collections import defaultdict
from itertools import product
from pathlib import Path

RECORDED = (
    Path(__file__).resolve().parents[3] / "experiments" / "track_e_mlx" / "recorded"
)
PATHS = ("math", "sdpa")
SEEDS = (1, 2, 3)
MODES = [("none", 0)] + list(
    product(("jvp", "fd", "residual_only", "random_probe"), (1, 2))
)


def records(file: Path) -> list[dict[str, str]]:
    with gzip.open(file, "rt", newline="") as f:
        return list(csv.DictReader(f))


def check_parity(checks: list[dict]) -> dict[str, float]:
    """The tolerance applies to parity with the CPU reference, not to FD."""
    pending = set(product(SEEDS, PATHS, range(1, 7)))
    maxima = defaultdict(float)
    for row in checks:
        key = row["seed"], row["path"], row["step"]
        if key not in pending:
            raise ValueError(f"unexpected or duplicate parity row {key}")
        pending.remove(key)
        fields = ["g", "h_next"]
        if row["step"] < 6:
            fields.extend(("jvp", "kappa", "rho"))
        if row["step"] == 1:
            fields.extend(("future_g", "future_jvp"))
        for field in fields:
            if not 0 <= row[field] <= 1e-4:
                raise ValueError(f"parity failure at {key} in {field}")
            maxima[field] = max(maxima[field], row[field])
    if pending:
        raise ValueError("missing parity records")
    return dict(maxima)


def timing(rows: list[dict[str, str]]) -> dict:
    """Check the full schedule before excluding warmups from the estimators."""
    slots = defaultdict(set)
    conditions = defaultdict(set)
    positions = defaultdict(list)
    hashes = {}
    samples = defaultdict(list)
    if len(rows) != 1350:
        raise ValueError("expected 270 warmups and 1080 timed trials per run")
    for row in rows:
        seed, path = int(row["seed"]), row["path"]
        mode, cadence = row["mode"], int(row["cadence"])
        phase, rnd, slot = row["phase"], int(row["round"]), int(row["slot"])
        ns = int(row["ns"])
        rounds = {"warmup": 5, "timed": 20}.get(phase, 0)
        if (
            seed not in SEEDS
            or path not in PATHS
            or (mode, cadence) not in MODES
            or not 0 <= rnd < rounds
            or not 0 <= slot < 9
            or ns <= 0
        ):
            raise ValueError("invalid trial")
        n = {0: 0, 1: 5, 2: 3}[cadence]
        counts = tuple(
            int(row[k]) for k in ("steps", "probes", "fd_extra", "jvp_calls")
        )
        if counts != (6, n, n * (mode == "fd"), n * (mode == "jvp")):
            raise ValueError("incorrect probe accounting")
        fingerprint = row["final_hash"]
        if len(bytes.fromhex(fingerprint)) != 32 or fingerprint != hashes.setdefault(
            (seed, path), fingerprint
        ):
            raise ValueError("final state changed within a seed and path")
        group = (seed, path, phase, rnd)
        if slot in slots[group] or (mode, cadence) in conditions[group]:
            raise ValueError("duplicate slot or condition")
        slots[group].add(slot)
        conditions[group].add((mode, cadence))
        if phase == "timed":
            key = (path, seed, mode, cadence)
            samples[key].append(ns / 1e6)
            positions[key].append(slot)
    if any(
        not 2 <= order.count(i) <= 3 for order in positions.values() for i in range(9)
    ):
        raise ValueError("unbalanced trial positions")

    results = {}
    for path, (mode, cadence) in product(PATHS, MODES):
        stats = defaultdict(list)
        for seed in SEEDS:
            baseline = st.median(samples[path, seed, "none", 0])
            times = sorted(samples[path, seed, mode, cadence])
            med = st.median(times)
            stats["median_ms"].append(med)
            stats["p95_ms"].append(times[math.ceil(0.95 * len(times)) - 1])
            stats["extra_ms"].append(med - baseline)
            stats["extra_pct"].append(100 * (med / baseline - 1))
        results[f"{path}-{mode}-{cadence}"] = {
            k: {"by_seed": v, "mean": st.mean(v), "sample_sd": st.stdev(v)}
            for k, v in stats.items()
        }
    return results


def numeric(rows: list[dict[str, str]]) -> dict:
    """One per-token trace supports both cadences because the probes are read-only."""
    pending = set(product(PATHS, SEEDS, range(1, 6), range(256)))
    abs_err = defaultdict(list)
    for row in rows:
        path, seed, step, token = (
            row["path"],
            int(row["seed"]),
            int(row["step"]),
            int(row["token"]),
        )
        key = (path, seed, step, token)
        if key not in pending:
            raise ValueError(f"unexpected or duplicate error record {key}")
        pending.remove(key)
        for k in ("k", "r"):
            diff = abs(float(row["fd_" + k]) - float(row["exact_" + k]))
            if not math.isfinite(diff):
                raise ValueError("non-finite probe statistic")
            for cadence in (1, 2):
                if (step - 1) % cadence == 0:
                    abs_err[path, cadence, k, seed].append(diff)
    if pending:
        raise ValueError("incomplete probe table")
    out = {}
    for path, cadence, k in product(PATHS, (1, 2), ("k", "r")):
        errors = [abs_err[path, cadence, k, s] for s in SEEDS]
        medians = [st.median(v) for v in errors]
        out[f"{path}-{cadence}-{k}"] = {
            "median_by_seed": medians,
            "mean_median": st.mean(medians),
            "sd_median": st.stdev(medians),
            "max_by_seed": [max(v) for v in errors],
        }
    return out


def audit(root: Path) -> dict:
    if (root / "exception.log").exists():
        raise ValueError("aborted run")
    runs = defaultdict(list)
    for row in records(root / "timings.csv.gz"):
        runs[row["run"]].append(row)
    meta = json.loads((root / "environment.json").read_text())
    if not runs or runs.keys() != meta["runs"].keys():
        raise ValueError("inconsistent run list")
    return {
        "max_abs": check_parity(json.loads((root / "parity.json").read_text())),
        "fd_abs": numeric(records(root / "errors.csv.gz")),
        "cost": {label: timing(rows) for label, rows in runs.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=RECORDED)
    parser.add_argument(
        "--json", action="store_true", help="include individual seed values"
    )
    args = parser.parse_args()
    data = audit(args.data)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("Maximum absolute differences", data["max_abs"])
    print("FD errors (mean of seed medians, worst)")
    for key, row in data["fd_abs"].items():
        print(f"{key:12} {row['mean_median']:.6g}  {max(row['max_by_seed']):.6g}")
    print(
        "Run       Condition               Median ms         p95 ms         Added ms       Added %"
    )
    for label, table in data["cost"].items():
        for name, stats in table.items():
            values = [f"{v['mean']:.3f} ± {v['sample_sd']:.3f}" for v in stats.values()]
            print(f"{label:7} {name:20}", "   ".join(values))


if __name__ == "__main__":
    main()
