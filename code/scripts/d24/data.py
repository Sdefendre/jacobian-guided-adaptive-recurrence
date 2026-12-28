"""Disjoint calibration and held-out cases. No targets enter the router."""

from hashlib import sha256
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

# Only the original, byte-identical records predate per-command timings.
ARCHIVE = {
    "calibration": "d363f625f2b82894ff865338e96415d97105d0cc97228ff24a325b84fdf62437",
    "results": "978eda82738b2c8dc2a50437481e0af69b09dcab2802d1aced404a7c4e36e1bb",
    "direct": "8fc5ba622f9b92202b640909e98f857708a63a1824cc48b4217788b8bd4d05bb",
}


def read_record(folder, name):
    raw = (folder / f"{name}.json").read_bytes()
    sha = sha256(raw).hexdigest()
    doc = json.loads(raw)
    if sha != ARCHIVE[name] and doc["metadata"].get("format_version") != 2:
        raise ValueError(f"Unknown or modified legacy record: {name}")
    return doc, sha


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
