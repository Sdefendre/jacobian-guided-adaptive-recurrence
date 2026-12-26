"""Post-hoc checks of the saved study. No training or model selection."""

import argparse
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np

from .data import BASE, dataset, digest, distances
from .evaluate import Simulator, settings
from .search import RULES, SLOTS


def decode(run):
    """Check the four recovered equations and stop condition before using the proof."""
    rule, tests = settings(run)
    if RULES[SLOTS, run["actions"]].tolist() != rule:
        raise ValueError("Actions disagree with gate record")
    source = rule[1][0]
    direction = rule[2:].index([3, 1, 3, 1])
    message = 1 - direction
    cond = [1, 1, -1, -1]
    cond[2 + direction] = 0
    if not (
        source in (0, 1)
        and rule[0][:3] == [1 - source, 2 + message, 1]
        and rule[1][:3] == [source, 1, 1]
        and rule[2 + message] == [2, 2 + direction, 0, 0]
        and cond == tests[0]
    ):
        raise ValueError("The proposed mechanism does not describe this fit")
    return source, direction


def stress(sim, rule, tests):
    snake = np.zeros((101, 101), np.uint8)
    snake[1:100:2, 1:100] = 1
    snake[2:100:4, 99] = 1
    snake[4:100:4, 1] = 1
    snake[1, 1], snake[99, 1] = 2, 3
    square = np.ones_like(snake)
    square[0, 0], square[-1, -1] = 2, 3
    result = {}
    for name, x in (("corridor", snake), ("square", square)):
        t, m = sim(x, rule, tests, 0)
        src, dst = (tuple(np.argwhere(x == k)[0]) for k in (2, 3))
        d = distances(x, src)[dst]
        result[name] = dict(
            distance=d,
            tick=int(t[0]),
            cells=int(m[0].sum()),
            union_exact=bool(np.array_equal(m[0], x != 0)),
            single=bool(
                m[0].sum() == d + 1 and m[0][src] and distances(m[0], src).get(dst) == d
            ),
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=BASE / "fits.json")
    parser.add_argument("--transfer", type=Path, default=BASE / "transfer.json")
    parser.add_argument("--out", type=Path, default=BASE / "audit.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out.")
    start = time.perf_counter()
    raw = args.fits.read_bytes()
    records = json.loads(raw)["runs"]
    scores = json.loads(args.transfer.read_bytes())
    if hashlib.sha256(raw).hexdigest() != scores["fits_sha256"]:
        raise ValueError("Fits do not match evaluation")
    seen = set()
    panels = {}
    ecc = {}
    for i, kind in enumerate(("dfs", "prim")):
        rows = dataset(91901 + i, seen, kind, 128)
        if digest(rows) != scores["panels"][kind]["sha256"]:
            raise ValueError("Panel mismatch")
        panels[kind] = rows.reshape(-1, 2, 101, 101)
        for token in (2, 3):
            ecc[kind, token] = [
                max(distances(x, tuple(np.argwhere(x == token)[0])).values())
                for x, _ in panels[kind]
            ]
    results = []
    with tempfile.TemporaryDirectory() as d:
        sim = Simulator(d)
        for run, test in zip(records, scores["runs"], strict=True):
            if (run["seed"], run["arm"]) != (test["seed"], test["arm"]):
                raise ValueError("Run mismatch")
            source, direction = decode(run)
            rule, tests = settings(run)
            saved = []
            for kind, rows in panels.items():
                expected = 3 * rows[:, 1].sum((1, 2)).astype(int) - 2
                stable = np.maximum(expected, np.array(ecc[kind, source + 2]) + 1) + 1
                np.testing.assert_array_equal(test[kind]["state_ticks"], expected)
                np.testing.assert_array_equal(test[kind]["convergence_ticks"], stable)
                saved.extend((stable - expected).tolist())
            item = dict(
                seed=run["seed"],
                arm=run["arm"],
                from_start=source == 0,
                direction_slot=direction,
                verified_pairs=len(saved),
                median_saved=statistics.median(saved),
                saved_one=saved.count(1),
                max_saved=max(saved),
            )
            if run["arm"] == "adaptive":
                item.update(stress(sim, rule, tests))
                for name, indices in (
                    ("no_link_retention", [2 + direction]),
                    ("no_cell_retention", [0, 1]),
                ):
                    gates = np.array(rule)
                    gates[indices, 3] = 0
                    hits = signals = converged = 0
                    for panel in panels.values():
                        for x, y in panel:
                            t, m = sim(x, gates, tests, 0)
                            hits += int(t[0] > 0 and np.array_equal(m[0], y))
                            signals += int(t[0] > 0)
                            converged += int(t[3] > 0 and np.array_equal(m[3], y))
                    item[name] = dict(
                        hits=hits, signals=signals, convergence_hits=converged
                    )
            results.append(item)
            print(item, flush=True)
    with args.out.open("x") as f:
        json.dump(
            dict(runs=results, seconds=round(time.perf_counter() - start, 4)),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
