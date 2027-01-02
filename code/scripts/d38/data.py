"""Verify the entire D3.7 exclusion set."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from scripts.d16.data import digest, key
from scripts.d22.data import FAMILIES, panel
from scripts.d27.data import shuffled
from scripts.d28.data import verify
from scripts.d32.data import conditioned, orientations
from scripts.d37 import data as previous
from .design import BOUNDARY, MIXES, ROOT, SESSIONS

BASES = (230000, 231000)
PRIOR = 1423488
PER_SESSION = 128 + len(MIXES) * 2048
ARCHIVE = "0db0e1173523ccf43cb21b382693620c14d425653bd96daeefdfb13751dfb22e"


def exclusions():
    calibration, seen = previous.exclusions()
    for session in SESSIONS:
        verify(previous.ROOT / f"{session}.json", previous.generate(session, seen))
    if len(seen) != PRIOR:
        raise ValueError("D3.7 exclusions changed")
    return calibration, seen


def boundary(name, base, seen, cache):
    q, slaloms = BOUNDARY[name]
    manifest, parts = {}, []
    for j, (family, count) in enumerate(zip(FAMILIES, MIXES[name], strict=True)):
        seed = base + j
        x, y, d, t = (
            conditioned(family, seed, q, seen)
            if j < 2
            else panel(33, family, count, seed, seen)
        )
        tag = f"{seed}_33_{family}"
        manifest[tag] = dict(
            seed=seed,
            digest=digest(np.stack((x, y), 1)),
            lengths=d.tolist(),
            branching_steps=t.tolist(),
        )
        if cache is not None:
            with (cache / f"{tag}.npz").open("xb") as f:
                np.savez_compressed(f, x=x, y=y, d=d, branching_steps=t)
        parts.append((x, y, d))
    order = np.random.default_rng(base + 4).permutation(2048)
    batch = tuple(np.concatenate(v)[order] for v in zip(*parts, strict=True))
    a, b = orientations(batch[0])
    if (np.count_nonzero(a + b <= 5), np.count_nonzero(a + b <= 15)) != (
        q,
        slaloms + 128,
    ):
        raise ValueError("Boundary count mismatch")
    return manifest, batch, np.repeat(np.arange(4), MIXES[name])[order]


def generate(session, seen, cache=None):
    i = SESSIONS.index(session)
    base = BASES[i]
    if len(seen) != PRIOR + i * PER_SESSION:
        raise ValueError("Missing earlier exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, inputs, labels = {}, {"large": digest(large[0])}, {}
    for slot, (name, counts) in enumerate(MIXES.items(), 1):
        if name in BOUNDARY:
            info, small, family = boundary(name, base + slot * 10, seen, cache)
        else:
            info, small, family = shuffled(33, counts, base + slot * 10, seen, cache)
        panels.update(info)
        inputs[name] = digest(small[0])
        batches[name] = (small, large)
        labels[name] = family
    if len(seen) != PRIOR + (i + 1) * PER_SESSION:
        raise ValueError("Layout overlap")
    return panels, inputs, batches, labels


def from_archive(path):
    """Optional recording shortcut. Offline replay always regenerates all inputs."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("Expected the audited D3.7 archive")
    seen = set()
    calibration = []
    with ZipFile(BytesIO(raw)) as z:

        def arrays(name, fields):
            with np.load(BytesIO(z.read(name)), allow_pickle=False) as a:
                return tuple(a[f] for f in fields)

        files = [
            n for n in z.namelist() if n.startswith("data/") and n.endswith(".npz")
        ]
        for n in files:
            for grid in arrays(n, ["x"])[0]:
                seen.add(key(grid))
        if len(files) != 2886 or len(seen) != PRIOR:
            raise ValueError("Unexpected prior layouts")
        for size in (33, 65):
            parts = [
                arrays(
                    f"data/calibration/calibration_{size}_{fam}.npz", ("x", "y", "d")
                )
                for fam in FAMILIES
            ]
            calibration.append(
                tuple(
                    np.stack(col, axis=1).reshape(-1, *col[0].shape[1:])
                    for col in zip(*parts, strict=True)
                )
            )
    return calibration, seen


def rebuild(session, cache=None, archive=None):
    calibration, seen = exclusions() if archive is None else from_archive(archive)
    for earlier in SESSIONS[: SESSIONS.index(session)]:
        verify(ROOT / f"{earlier}.json", generate(earlier, seen))
    return calibration, generate(session, seen, cache)
