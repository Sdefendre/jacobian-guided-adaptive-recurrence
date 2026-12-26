"""Exhaust all programs, then fit a first-event rule using only terminal answers."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.d16.data import digest
from scripts.d16.stop import random_times

from .data import BASE, SEEDS, training
from .engine import Engine
from .rules import CONDITIONS, decode, trace

BITS = (np.arange(64)[:, None] >> np.arange(6)) & 1
MATCH = ((CONDITIONS[:, None] == -1) | (CONDITIONS[:, None] == BITS)).all(-1)


def select(times, exact):
    cap = exact.shape[1] - 1
    hits = exact[np.arange(len(exact)), times - 1].sum(1)
    steps = np.minimum(times, cap).sum(1)
    size = (CONDITIONS != -1).sum(1)
    best = np.lexsort((np.arange(len(times)), size, steps, -hits))[0]
    return dict(
        condition=CONDITIONS[best].tolist(),
        hits=int(hits[best]),
        steps=int(steps[best]),
        missing=int((times[best] > cap).sum()),
        exact_count=int((hits == len(exact)).sum()),
        ties_before_complexity=int(
            ((hits == hits[best]) & (steps == steps[best])).sum()
        ),
    )


def stops(rows, code, seed, cap=32):
    x, y = rows.reshape(-1, 2, 11, 11).transpose(1, 0, 2, 3)
    floor = x != 0
    counts = floor.sum((1, 2))
    totals = np.zeros(6)
    # First occurrence of each of the 64 possible feature patterns per example.
    first = np.full((2, len(x), 64), cap + 1, np.int32)
    offset = np.arange(len(x))[:, None, None] * 64
    exact = np.zeros((len(x), cap + 1), bool)
    for t, (mask, state, changes) in enumerate(trace(x, code, cap), 1):
        exact[:, t - 1] = (mask == y).all((1, 2))
        totals += [(v & floor).sum() for v in state]
        for f, features in zip(first, (state, changes)):
            pattern = sum(v.astype(np.uint8) << i for i, v in enumerate(features))
            present = (
                np.bincount((offset + pattern)[floor], minlength=f.size).reshape(
                    f.shape
                )
                > 0
            )
            f[present & (f > t)] = t
    if not exact[:, cap - 1].all():
        raise ValueError("NumPy rejected the packed engine's training fit")
    result = {}
    for name, f in zip(("state", "residual_only"), first):
        times = np.stack([f[:, pattern].min(1) for pattern in MATCH])
        result[name] = select(times, exact)
    rates = totals / (counts.sum() * cap)
    rng = np.random.default_rng(seed + 200)
    times = np.stack([random_times(rng, c, rates, counts, cap) for c in CONDITIONS])
    result["random_probe"] = dict(**select(times, exact), rates=rates.tolist())
    return result


def fit(engine, rows, seed):
    t = time.perf_counter()
    fits, stats = engine.search(rows)
    names = ("candidates", "after_unique", "after_ties", "grid_scores")
    item = dict(
        seed=seed,
        sha256=digest(rows),
        by_k=[dict(zip(names, s)) for s in stats.tolist()],
        survivors=fits.tolist(),
        search_seconds=round(time.perf_counter() - t, 4),
    )
    if not len(fits):
        return dict(**item, failed=True)
    cost = [(k, int(table).bit_count()) for k, _, _, _, table, _ in fits]
    cheapest = min(cost)
    chosen = np.random.default_rng(seed).choice(
        [i for i, c in enumerate(cost) if c == cheapest]
    )
    code = fits[chosen].tolist()
    t = time.perf_counter()
    policies = stops(rows, code, seed)
    return dict(
        **item,
        failed=False,
        code=code,
        rule=decode(code),
        stop=policies,
        stop_seconds=round(time.perf_counter() - t, 4),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "fits.json")
    parser.add_argument(
        "--cache", type=Path, help="Optional new directory for raw training arrays."
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    if args.cache:
        args.cache.mkdir()
    start = time.perf_counter()
    runs = []
    seen = set()
    with tempfile.TemporaryDirectory() as d:
        engine = Engine(d)
        for seed in SEEDS:
            rows = training(seed, seen)
            if args.cache:
                np.save(args.cache / f"train_{seed}", rows)
            print(seed, "data ready", flush=True)
            run = fit(engine, rows, seed)
            print({k: v for k, v in run.items() if k != "survivors"}, flush=True)
            runs.append(run)
    with args.out.open("x") as f:
        json.dump(
            dict(
                python=platform.python_version(),
                numpy=np.__version__,
                arch=platform.machine(),
                seconds=round(time.perf_counter() - start, 4),
                runs=runs,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
