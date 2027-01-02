"""Verify the entire D3.3 exclusion set."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import numpy as np

from scripts.d16.data import digest, key
from scripts.d22.data import FAMILIES
from scripts.d27.data import shuffled
from scripts.d28.data import verify
from scripts.d33 import data as previous
from .design import MIXES, ROOT, SESSIONS

PRIOR = 664704
PER_SESSION = 128 + len(MIXES) * 2048
ARCHIVE = "859e165260a8b176368d6053e7ecfb559bedcd6b292c62919f36b6de6423a2fa"


def exclusions():
    calibration, seen = previous.exclusions()
    for session in SESSIONS:
        verify(previous.ROOT / f"{session}.json", previous.generate(session, seen))
    if len(seen) != PRIOR:
        raise ValueError("D3.3 exclusions changed")
    return calibration, seen


def generate(session, seen, cache=None):
    i = SESSIONS.index(session)
    base = (190000, 191000)[i]
    if len(seen) != PRIOR + i * PER_SESSION:
        raise ValueError("Missing earlier exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, inputs, labels = {}, {"large": digest(large[0])}, {}
    for slot, (name, counts) in enumerate(MIXES.items(), 1):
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
        raise ValueError("Expected the audited D3.3 archive")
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
        if len(files) != 1318 or len(seen) != PRIOR:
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
