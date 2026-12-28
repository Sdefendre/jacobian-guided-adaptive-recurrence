"""Verify all earlier session inputs, then add fresh shuffled batches."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
from scripts.d16.data import digest, key
from scripts.d22.data import FAMILIES
from scripts.d27.data import shuffled
from scripts.d30 import data as previous
from scripts.d28.data import verify
from .design import MIXES, PREVIOUS, ROOT, SESSIONS

PRIOR = 286592
PER_SESSION = 128 + len(MIXES) * 2048


def exclusions():
    calibration, seen = previous.exclusions()
    for session in SESSIONS:
        verify(PREVIOUS / f"{session}.json", previous.generate(session, seen))
    if len(seen) != PRIOR:
        raise ValueError("D3.0 exclusions changed")
    return calibration, seen


def generate(session, seen, cache=None):
    i = SESSIONS.index(session)
    base = (160000, 161000)[i]
    if len(seen) != PRIOR + PER_SESSION * i:
        raise ValueError("Missing earlier layout exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, labels, inputs = {}, {}, {"large": digest(large[0])}
    for slot, (name, counts) in enumerate(MIXES.items(), 1):
        info, small, family = shuffled(33, counts, base + 10 * slot, seen, cache)
        panels.update(info)
        batches[name] = (small, large)
        labels[name] = family
        inputs[name] = digest(small[0])
    if len(seen) != PRIOR + PER_SESSION * (i + 1):
        raise ValueError("Unexpected number of new layouts")
    return panels, inputs, batches, labels


ARCHIVE = "e525826c78ea192bab05bc6b023e46d55582c768ecaa48b9b352b9e164fb1759"


def from_archive(path):
    """Optional recording shortcut. Offline replay always regenerates all inputs."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("Expected the audited D3.0 archive")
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
        if len(files) != 590 or len(seen) != PRIOR:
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
