"""Three geometry-defined challenges, separate from the random test panels."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest
from scripts.d18.flow_eval import Router
from .engine import Engine
from .evaluate import compare, verify
from .fit import ROOT


def cases(n=1001):
    if n < 5 or n % 2 == 0:
        raise ValueError("Expected odd side at least five")
    grid = np.zeros((n, n), np.uint8)
    grid[1:-1:2, 1:-1] = 1
    grid[2:-1:4, -2] = 1
    grid[4:-1:4, 1] = 1
    grid[1, 1] = 2
    last = 1 if (n // 2) % 2 == 0 else -2
    grid[-2, last] = 3
    yield "end_to_end", grid.copy(), (grid > 0).astype(np.uint8)
    grid[-2, last] = 1
    grid[1, 2] = 3
    yield "adjacent", grid.copy(), (grid > 1).astype(np.uint8)
    grid[1:-1, 1:-1] = 1
    grid[1, 1], grid[-2, -2] = 2, 3
    path = np.zeros_like(grid)
    path[1:-1, 1] = 1
    path[-2, 1:-1] = 1
    yield "open", grid, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "fits.json")
    parser.add_argument("--out", type=Path, default=ROOT / "stress.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    torch.set_num_threads(1)
    raw = args.fits.read_bytes()
    fits = verify(raw)
    results = {}
    with tempfile.TemporaryDirectory() as folder:
        engine, baseline = Engine(folder), Router(folder)
        for k, x, y in cases():
            distance = int(y.sum()) - 1
            data = x[None], y[None], np.array([distance])
            rows = []
            for r in fits:
                scores = compare(engine, baseline, r, data, ("local", "d18", "stay"))
                rows.append(dict(seed=r["seed"], arm=r["arm"], **scores))
            results[k] = dict(
                side=len(x),
                distance=distance,
                digest=digest(np.stack([x, y])),
                runs=rows,
            )
            print(
                k, distance, sum(row["local"]["earliest"] for row in rows), flush=True
            )
    with args.out.open("x") as f:
        json.dump(
            dict(fits_sha256=hashlib.sha256(raw).hexdigest(), cases=results),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
