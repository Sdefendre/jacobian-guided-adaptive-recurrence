"""Disjoint calibration and held-out cases. No targets enter the router."""

import json
import numpy as np

from scripts.d16.data import digest
from scripts.d22.data import FAMILIES, panel
from scripts.d23.data import ROOT as PREVIOUS, SETS as OLD, excluded

ROOT = PREVIOUS.parent / "d24"
SEEDS = {"calibration": 124001, "A": 124101, "B": 124201}
SHAPES = {"primary": (512, 128), "reverse": (128, 512), "burst": (2048, 128)}
BUDGETS = (1, 8)
CELLS = {f"{name}-{w}": (count, w) for name, count in SHAPES.items() for w in BUDGETS}


def build(name, base, counts, seen, cache=None):
    manifest = {}
    data = []
    for i, (n, total) in enumerate(zip((33, 65), counts, strict=True)):
        rows = []
        for j, kind in enumerate(FAMILIES):
            label = f"{name}_{n}_{kind}"
            seed = base + i * len(FAMILIES) + j
            x, y, d, t = panel(n, kind, total // len(FAMILIES), seed, seen)
            manifest[label] = dict(
                seed=seed,
                digest=digest(np.stack((x, y), 1)),
                lengths=d.tolist(),
                branching_steps=t.tolist(),
            )
            if cache:
                with (cache / (label + ".npz")).open("xb") as dest:
                    np.savez_compressed(dest, x=x, y=y, d=d, branching_steps=t)
            rows.append((x, y, d))
        data.append(
            tuple(
                np.stack(col, axis=1).reshape(-1, *col[0].shape[1:])
                for col in zip(*rows, strict=True)
            )
        )
    return manifest, data


def prior():
    seen = excluded()
    tables = {}
    for name, seed in OLD.items():
        panels, _ = build(name, seed, (512, 512), seen)
        tables.update(panels)
    if (
        len(seen) != 3968
        or tables != json.loads((PREVIOUS / "results.json").read_bytes())["panels"]
    ):
        raise ValueError("D2.3 exclusions changed")
    return seen


def generate(name, seen, cache=None):
    before = len(seen)
    manifest, batch = build(name, SEEDS[name], (2048, 512), seen, cache)
    if len(seen) != before + 2560:
        raise ValueError("Layout collision")
    return manifest, batch


def request(data, cell):
    counts, _ = CELLS[cell]
    return tuple(
        tuple(col[:size] for col in side)
        for side, size in zip(data, counts, strict=True)
    )
