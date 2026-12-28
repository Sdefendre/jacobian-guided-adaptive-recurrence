"""Regenerate D2.2 exclusions and create balanced, nested requests."""

import json
import numpy as np

from scripts.d16.data import digest, key
from scripts.d22.data import FAMILIES, panel, samples
from scripts.d22.models import ROOT as PREVIOUS, PINS
from .dispatch import SIDES

ROOT = PREVIOUS.parent / "d23"
SETS = {"A": 123101, "B": 123201}
SHAPES = {
    "primary": (512, 128),
    "short": (128, 128),
    "reverse": (128, 512),
    "wide": (512, 512),
    "grouped": (512, 128),
}


def excluded():
    previous = {}
    for tag, seed in (("transfer", 122201), ("packed", 122301), ("small", 122401)):
        saved = json.loads((PREVIOUS / (tag + ".json")).read_bytes())
        info, batches = samples(seed_base=seed, previous=previous)
        if info != saved["panels"] or saved["pins"] != PINS:
            raise ValueError("D2.2 exclusion set changed")
        previous.update({(tag, n): batch for n, batch in batches.items()})
    seen = {key(g) for x, _, _ in previous.values() for g in x}
    if len(seen) != 1920:
        raise ValueError("Unexpected D2.2 overlap")
    return seen


def generate(cache=None):
    seen = excluded()
    manifest, batches = {}, {}
    for name, base in SETS.items():
        batches[name] = {}
        for i, side in enumerate(SIDES):
            rows = []
            for j, family in enumerate(FAMILIES):
                seed = base + len(FAMILIES) * i + j
                x, y, d, t = panel(side, family, 128, seed, seen)
                label = f"{name}_{side}_{family}"
                manifest[label] = dict(
                    seed=seed,
                    digest=digest(np.stack((x, y), 1)),
                    lengths=d.tolist(),
                    branching_steps=t.tolist(),
                )
                rows.append((x, y, d))
                if cache:
                    with (cache / (label + ".npz")).open("xb") as dest:
                        np.savez_compressed(dest, x=x, y=y, d=d, branching_steps=t)
            # Family is the innermost batch axis, so all prefixes are balanced.
            batches[name][side] = tuple(
                np.stack(col, axis=1).reshape(-1, *col[0].shape[1:])
                for col in zip(*rows)
            )
    if len(seen) != 1920 + 2048:
        raise ValueError("Layout overlap")
    return manifest, batches


def request(batches, shape):
    result = []
    for n, count in zip(SIDES, SHAPES[shape], strict=True):
        indices = np.arange(count)
        if shape == "grouped":
            indices = indices.reshape(-1, len(FAMILIES)).T.ravel()
        result.append(tuple(a[indices] for a in batches[n]))
    return result


def targets(batch):
    """Reference checksums computed outside the dispatcher."""
    return [
        dict(
            n=len(d),
            mask=digest(y),
            ticks=digest((2 * d + 1).astype("<i4")),
            rounds=int((2 * d + 1).sum()),
        )
        for _, y, d in batch
    ]
