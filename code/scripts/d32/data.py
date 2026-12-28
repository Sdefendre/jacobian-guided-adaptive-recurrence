"""Verify all earlier session inputs, then add fresh shuffled batches."""

import random
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from scripts.d16.data import digest, key
from scripts.d22.data import FAMILIES, layout, reference, panel
from scripts.d27.data import shuffled
from scripts.d31 import confirm, data as previous
from scripts.d28.data import verify
from .design import BOUNDARY, MIXES, PREVIOUS, ROOT, SESSIONS

PRIOR = 418176
PER_SESSION = 128 + len(MIXES) * 2048


def exclusions():
    calibration, seen = previous.exclusions()
    for session in SESSIONS:
        verify(PREVIOUS / f"{session}.json", previous.generate(session, seen))
    for session in SESSIONS:
        verify(PREVIOUS / f"confirm-{session}.json", confirm.generate(session, seen))
    if len(seen) != PRIOR:
        raise ValueError("D3.1 exclusions changed")
    return calibration, seen


def orientations(x):
    taps = [4, 12, 20, 28]
    return (~x[..., 4:29, :][..., taps].any(-1)).sum(-1), (
        ~x[..., taps, 4:29].any(-2)
    ).sum(-1)


def conditioned(family, seed, q, seen):
    """Condition only the two low-score families, before labels or timing."""
    rng = random.Random(seed)
    rows = []
    for _ in range(50000):
        g, start, goal = layout(33, family, rng)
        a, b = orientations(g)
        special = q == 127 and family == "rooms" and not rows
        if not (a + b == 6 and a and b if special else a + b <= 5):
            continue
        identity = key(g)
        if identity in seen:
            continue
        ref = reference(g, start, goal)
        if ref is None:
            continue
        seen.add(identity)
        g[start], g[goal] = 2, 3
        rows.append((g, *ref))
        if len(rows) == 64:
            x, y, d, t = zip(*rows, strict=True)
            return (
                np.stack(x),
                np.stack(y),
                np.array(d, np.int32),
                np.array(t, np.int32),
            )
    raise RuntimeError("Could not construct boundary fixture")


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
    base = (170000, 171000)[i]
    if len(seen) != PRIOR + PER_SESSION * i:
        raise ValueError("Missing earlier layout exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, labels, inputs = {}, {}, {"large": digest(large[0])}
    for slot, (name, counts) in enumerate(MIXES.items(), 1):
        if name in BOUNDARY:
            info, small, family = boundary(name, base + 10 * slot, seen, cache)
        else:
            info, small, family = shuffled(33, counts, base + 10 * slot, seen, cache)
        panels.update(info)
        batches[name] = (small, large)
        labels[name] = family
        inputs[name] = digest(small[0])
    if len(seen) != PRIOR + PER_SESSION * (i + 1):
        raise ValueError("Unexpected number of new layouts")
    return panels, inputs, batches, labels


ARCHIVE = "6edf30fae76b36ff1ac3282796e7b804b694e0e17e859e8589d47614f3e67882"


def from_archive(path):
    """Optional recording shortcut. Offline replay always regenerates all inputs."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("Expected the audited D3.1 archive")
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
        if len(files) != 846 or len(seen) != PRIOR:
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
