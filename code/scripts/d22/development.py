"""Compare development traces up to and beyond the learned stopping time."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from scripts.d17.data import training
from scripts.d21.engine import Engine
from .metal import Metal
from .models import ROOT, models


def compare(cpu, gpu, x, route, opts):
    report = {}
    for name in (
        "skip_jgar",
        "skip_lookahead",
        "skip_stay",
        "square_stay",
        "linear_stay",
        "cool_stay",
    ):
        cfg = opts[name]
        _, ticks, _, _ = cpu(x, route, **cfg)
        marks, _, _, ref = cpu(x, route, cfg["mix"], temp=cfg["temp"])
        check, _, stats, _, log = gpu(x, route, **cfg, trace=True)
        _, live, _, _, _ = gpu(x, route, **cfg)
        k = {"jgar": 3, "lookahead": 5, "stay": 6}[cfg["arm"]]
        target = ref[:, :, [0, 1, 2, k]]
        diff = np.abs(log - target)
        active = np.arange(2, 21)[None, :] <= ticks[:, None]
        report[name] = dict(
            mask_mismatches=int((marks != check).any((1, 2)).sum()),
            stop_mismatches=int((ticks != live).sum()),
            max_active=float(diff[active].max()),
            max_after=float(diff[~active].max(initial=0)),
            max_drift=float(stats["drift"].max()),
        )
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "development.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output")
    x = training(122001, set(), 64)[:, 0].reshape(-1, 11, 11)
    runs = {}
    with tempfile.TemporaryDirectory() as folder, Metal(folder, x.size, len(x)) as gpu:
        cpu = Engine(folder)
        for seed, route, opts in models():
            r = compare(cpu, gpu, x, route, opts)
            print(
                seed,
                max(t["max_active"] for t in r.values()),
                max(t["max_after"] for t in r.values()),
                sum(t["mask_mismatches"] + t["stop_mismatches"] for t in r.values()),
            )
            runs[seed] = r
        with args.out.open("x") as out:
            json.dump(
                dict(device=gpu.name, seed=122001, examples=len(x), runs=runs),
                out,
                indent=2,
                allow_nan=False,
            )
            out.write("\n")


if __name__ == "__main__":
    main()
