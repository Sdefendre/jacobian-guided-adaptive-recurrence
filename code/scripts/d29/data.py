"""Verify all earlier session inputs, then add fresh shuffled batches."""

from scripts.d16.data import digest
from scripts.d27.data import shuffled
from scripts.d28 import data as previous
from scripts.d28.data import verify
from .design import MIXES, PREVIOUS, ROOT, SESSIONS

PRIOR = 138624
PER_SESSION = 128 + len(MIXES) * 2048


def exclusions():
    calibration, seen = previous.exclusions()
    for session in SESSIONS:
        verify(PREVIOUS / f"{session}.json", previous.generate(session, seen))
    if len(seen) != PRIOR:
        raise ValueError("D2.8 exclusions changed")
    return calibration, seen


def generate(session, seen, cache=None):
    i = SESSIONS.index(session)
    base = (140000, 141000)[i]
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


def rebuild(session, cache=None):
    calibration, seen = exclusions()
    for earlier in SESSIONS[: SESSIONS.index(session)]:
        verify(ROOT / f"{earlier}.json", generate(earlier, seen))
    return calibration, generate(session, seen, cache)
