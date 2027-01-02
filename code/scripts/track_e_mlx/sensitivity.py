"""Exploratory replay of stopping rules on fixed L256 traces. No early exit is run."""

import argparse
import csv
import math
import sys
from collections import Counter
from itertools import accumulate, product
from pathlib import Path

from .report import PATHS, RECORDED, SEEDS, numeric, records


def threshold(calibration: list[list[float]], target: int) -> float:
    """Fit a step budget, choosing the smaller threshold in the event of a tie.

    Each prefix minimum at or below the threshold removes one step from
    the six-step fallback. Count equal breakpoints together.
    """
    mins = Counter(x for scores in calibration for x in accumulate(scores, min))
    n = len(calibration)
    total = 6 * n
    best = (abs(total - target * n), math.nextafter(min(mins), -math.inf))
    for tau, count in sorted(mins.items()):
        total -= count
        best = min(best, (abs(total - target * n), tau))
    return best[1]


def stop(scores: list[float], tau: float) -> int:
    return next((i for i, x in enumerate(scores, 1) if x <= tau), 6)


def replay(data: list[dict[str, str]]) -> list[dict]:
    """Hold out each seed, sharing its fitted threshold between exact and FD."""
    numeric(data)  # Reject incomplete, nonfinite or duplicate traces.
    rows = {
        (r["path"], int(r["seed"]), int(r["token"]), int(r["step"])): r for r in data
    }
    output = []
    for path, score in product(PATHS, ("k", "r")):
        series = {
            (method, s): [
                [
                    abs(float(rows[path, s, t, i][method + "_" + score]))
                    for i in range(1, 6)
                ]
                for t in range(256)
            ]
            for method, s in product(("exact", "fd"), SEEDS)
        }
        for target, seed in product((2, 3, 4, 5), SEEDS):
            training = [x for s in SEEDS if s != seed for x in series["exact", s]]
            tau = threshold(training, target)
            exact = [stop(x, tau) for x in series["exact", seed]]
            fd = [stop(x, tau) for x in series["fd", seed]]
            early = sum(b < a for a, b in zip(exact, fd, strict=True))
            late = sum(b > a for a, b in zip(exact, fd, strict=True))
            output.append(
                {
                    "path": path,
                    "score": "kappa" if score == "k" else "abs_rho",
                    "target": target,
                    "seed": seed,
                    "tau": tau,
                    "calibration_mean": sum(stop(x, tau) for x in training)
                    / len(training),
                    "exact_mean": sum(exact) / len(exact),
                    "fd_mean": sum(fd) / len(fd),
                    "earlier": early,
                    "later": late,
                    "mismatch": early + late,
                    "tokens": len(exact),
                }
            )
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=RECORDED)
    result = replay(records(parser.parse_args().data / "errors.csv.gz"))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]))
    writer.writeheader()
    writer.writerows(result)
