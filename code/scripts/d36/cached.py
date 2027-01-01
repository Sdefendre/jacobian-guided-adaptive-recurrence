"""Fast artifact inspection from retained NPZ files. Does not replay exclusions."""

from pathlib import Path
import numpy as np

from scripts.d16.data import digest
from scripts.d22.data import FAMILIES
from .data import BASES
from .design import CALIBRATION, MIXES, SEEDS, SESSIONS


def restore(session, folder: Path):
    panels, inputs, batches, labels = {}, {}, {}, {}
    base = BASES[SESSIONS.index(session)]

    def read(size, counts, offset):
        rows, group = [], []
        for j, (f, count) in enumerate(zip(FAMILIES, counts, strict=True)):
            if not count:
                continue
            tag = f"{offset + j}_{size}_{f}"
            with np.load(folder / f"{tag}.npz", allow_pickle=False) as z:
                x, y, d, t = (z[k] for k in ("x", "y", "d", "branching_steps"))
            if (
                x.shape != (count, size, size)
                or y.shape != x.shape
                or d.shape != t.shape
                or d.shape != (count,)
            ):
                raise ValueError(f"Changed panel shape in {tag}")
            panels[tag] = dict(
                seed=offset + j,
                digest=digest(np.stack((x, y), 1)),
                lengths=d.tolist(),
                branching_steps=t.tolist(),
            )
            rows.append((x, y, d))
            group.extend([j] * count)
        p = np.random.default_rng(offset + 4).permutation(len(group))
        return tuple(np.concatenate(c)[p] for c in zip(*rows, strict=True)), np.asarray(
            group
        )[p]

    large, _ = read(65, (32,) * 4, base)
    inputs["large"] = digest(large[0])
    for i, (name, counts) in enumerate(MIXES.items(), 1):
        small, labels[name] = read(33, counts, base + 10 * i)
        batches[name] = small, large
        inputs[name] = digest(small[0])
    for i, seed in enumerate(SEEDS):
        name = f"cal-{seed}"
        other, _ = read(65, (32,) * 4, base + 500 + 20 * i)
        small, labels[name] = read(33, CALIBRATION, base + 510 + 20 * i)
        inputs[f"large-{seed}"] = digest(other[0])
        inputs[name] = digest(small[0])
        batches[name] = small, other
    if set(panels) != {p.stem for p in folder.glob("*.npz")}:
        raise ValueError("Unexpected NPZ files")
    return panels, inputs, batches, labels
