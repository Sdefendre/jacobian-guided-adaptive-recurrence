"""Extend all earlier symmetry exclusions, then create shuffled fresh sessions."""

import json
import numpy as np

from scripts.d16.data import digest
from scripts.d22.data import FAMILIES, panel
from scripts.d24.data import ROOT as D24, build, generate, prior
from scripts.d25.design import ROOT as D25, SETS
from scripts.d26.design import FRESH
from .design import PREVIOUS, ROOMS, SESSIONS, counts, start


def previous():
    seen = prior()
    info, calibration = generate("calibration", seen)
    for name, panels in (
        ("calibration", info),
        ("results", {**generate("A", seen)[0], **generate("B", seen)[0]}),
        ("direct", build("C", 124301, (2048, 512), seen)[0]),
    ):
        if json.loads((D24 / f"{name}.json").read_bytes())["panels"] != panels:
            raise ValueError("D2.4 panels changed")
    for label, seed in {**SETS, **FRESH}.items():
        if label in SETS:
            expected = json.loads((D25 / f"{label}.json").read_bytes())["panels"]
        else:
            session = "first" if label in ("F", "G") else "second"
            expected = json.loads((PREVIOUS / f"{session}.json").read_bytes())[
                "panels"
            ][label]
        if build(label, seed, (2048, 128), seen)[0] != expected:
            raise ValueError(f"Previous panel {label} changed")
    if len(seen) != 27264:
        raise ValueError("Previous layout count changed")
    return calibration, seen


def shuffled(n, sizes, base, seen, cache):
    rows = []
    labels = []
    manifest = {}
    for j, (family, count) in enumerate(zip(FAMILIES, sizes, strict=True)):
        if not count:
            continue
        seed = base + j
        x, y, d, t = panel(n, family, count, seed, seen)
        name = f"{seed}_{n}_{family}"
        manifest[name] = dict(
            seed=seed,
            digest=digest(np.stack((x, y), 1)),
            lengths=d.tolist(),
            branching_steps=t.tolist(),
        )
        if cache is not None:
            with (cache / f"{name}.npz").open("xb") as f:
                np.savez_compressed(f, x=x, y=y, d=d, branching_steps=t)
        rows.append((x, y, d))
        labels.extend([j] * count)
    order = np.random.default_rng(base + 4).permutation(len(labels))
    batch = tuple(np.concatenate(v)[order] for v in zip(*rows, strict=True))
    return manifest, batch, np.asarray(labels)[order]


def generate_session(session, seen, cache=None):
    if FAMILIES != ("islands", "rooms", "slalom", "forks"):
        raise ValueError("Changed family order")
    size = len(seen)
    base = start(session)
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, labels, inputs = {}, {}, {"large": digest(large[0])}
    for slot, rooms in enumerate(ROOMS, 1):
        info, small, families = shuffled(
            33, counts(rooms), base + 10 * slot, seen, cache
        )
        panels.update(info)
        batches[rooms] = (small, large)
        labels[rooms] = families
        inputs[str(rooms)] = digest(small[0])
    if len(seen) - size != 12416:
        raise ValueError("Layout overlap")
    return panels, inputs, batches, labels


def rebuild(session, cache=None):
    calibration, seen = previous()
    for earlier in SESSIONS[: SESSIONS.index(session)]:
        panels, inputs, _, _ = generate_session(earlier, seen)
        saved = json.loads((PREVIOUS.parent / "d27" / f"{earlier}.json").read_bytes())
        if (panels, inputs) != (saved["panels"], saved["inputs"]):
            raise ValueError("Earlier session changed")
    return calibration, generate_session(session, seen, cache)
