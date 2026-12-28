"""Exploratory paired CPU remeasurement with the native linear kernel."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile
import time

import numpy as np

from scripts.d16.data import digest
from scripts.d20 import evaluate as linear
from scripts.d20.engine import Engine as Native, TEMP as COOL
from scripts.d20.fit import parents
from .engine import TEMP, Engine
from .evaluate import EXPECTED, distances, panels, score, strip, verify
from .fit import PREVIOUS, ROOT

NAMES = ("skip_jgar", "skip_stay", "square_stay", "native_linear", "native_cool")


def test_set(cache, panels_meta):
    if cache:
        data = {}
        for k in EXPECTED:
            with np.load(cache / (k + ".npz")) as a:
                data[k] = (a["x"], a["y"], a["d"])
    else:
        _, groups = panels(None, None)
        data = groups["main"]
    for k, (x, y, d) in data.items():
        info = panels_meta[k]
        side = int(k.split("_")[0])
        shape = (EXPECTED[k], side, side)
        d = distances(d, shape)
        if (
            x.shape != shape
            or y.shape != shape
            or x.dtype != np.uint8
            or y.dtype != np.uint8
            or d.tolist() != info["lengths"]
            or digest(np.stack((x, y), 1)) != info["digest"]
        ):
            raise ValueError("Fresh panel changed")
        # The native linear scorer also computes deadlines from this array.
        data[k] = x, y, d
    return data


def compare(engines, i, fit, old, route, grids):
    new, native = engines
    models = fit["models"]

    def run(name, grid):
        if name.startswith("native"):
            cool = name == "native_cool"
            return linear.score(
                native,
                grid,
                route,
                old if cool else models["linear"],
                "stay",
                COOL if cool else TEMP,
                0,
                window=True,
            )
        method, arm = name.split("_")
        return score(new, grid, route, models[method], arm, TEMP, 0)

    records = []
    for trial in range(3):
        sums = {
            name: dict(earliest=0, exact=0, rounds=0, seconds=0.0) for name in NAMES
        }
        for j, grid in enumerate(grids.values()):
            offset = (trial + i + j) % len(NAMES)
            for name in NAMES[offset:] + NAMES[:offset]:
                row = run(name, grid)
                for key in sums[name]:
                    sums[name][key] += row[key]
        records.append(sums)
    medians = {name: median(r[name]["seconds"] for r in records) for name in NAMES}
    cool = score(new, strip(), route, dict(old, mix=0.0), "stay", COOL, 0)
    print(
        fit["seed"],
        [round(t * 1000, 2) for t in medians.values()],
        cool["earliest"],
        flush=True,
    )
    return dict(
        seed=fit["seed"], trials=records, median_seconds=medians, cool_strip=cool
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, help="Optional saved D2.1 panels")
    p.add_argument("--out", type=Path, default=ROOT / "repeat.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    start = time.perf_counter()
    previous = (PREVIOUS / "window-fits.json").read_bytes()
    old = linear.verify(previous, window=True)
    raw = (ROOT / "fits.json").read_bytes()
    fits = verify(raw)
    record = json.loads((ROOT / "transfer.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != record["fits_sha256"]:
        raise ValueError("Frozen gates changed")
    grids = test_set(args.inputs, record["panels"])
    with tempfile.TemporaryDirectory() as folder:
        engines = Engine(folder), Native(folder)
        runs = [
            compare(engines, i, f, o, r["route"], grids)
            for i, (f, o, r) in enumerate(zip(fits, old, parents(), strict=True))
        ]
    with args.out.open("x") as out:
        json.dump(
            dict(
                fits_sha256=record["fits_sha256"],
                previous_sha256=hashlib.sha256(previous).hexdigest(),
                seconds=time.perf_counter() - start,
                runs=runs,
            ),
            out,
            indent=2,
            allow_nan=False,
        )
        out.write("\n")


if __name__ == "__main__":
    main()
