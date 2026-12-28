"""Symmetry exclusions and session-specific shuffled input panels."""

import json
from scripts.d16.data import digest
from scripts.d27 import islands
from scripts.d27.data import generate_session, previous, shuffled
from .design import PREVIOUS, ROOT, SESSIONS, MIXES


def verify(path, data):
    doc = json.loads(path.read_bytes())
    if (doc["panels"], doc["inputs"]) != data[:2]:
        raise ValueError(f"Previous layout mismatch in {path}")


def exclusions():
    calibration, seen = previous()
    for session in SESSIONS:
        verify(PREVIOUS / f"{session}.json", generate_session(session, seen))
    verify(PREVIOUS / "islands.json", islands.generate(seen))
    if len(seen) != 64512:
        raise ValueError("D2.7 exclusions changed")
    # Regenerate the interrupted layouts only to exclude them from both
    # complete recordings. No measurement uses these inputs again.
    info = generate("interrupted", seen)[0]
    if len(info) != 43 or max(max(row["lengths"]) for row in info.values()) != 1448:
        raise ValueError("Interrupted layout summary changed")
    return calibration, seen


def generate(session, seen, cache=None):
    i = ("interrupted", *SESSIONS).index(session)
    base = (130000, 132000, 131000)[i]
    if len(seen) != 64512 + 24704 * i:
        raise ValueError("Missing earlier layout exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, labels, inputs = {}, {}, {"large": digest(large[0])}
    for slot, (name, counts) in enumerate(MIXES.items(), 1):
        info, small, family = shuffled(33, counts, base + 10 * slot, seen, cache)
        panels.update(info)
        batches[name] = (small, large)
        labels[name] = family
        inputs[name] = digest(small[0])
    if len(seen) != 64512 + 24704 * (i + 1):
        raise ValueError("Unexpected number of new layouts")
    return panels, inputs, batches, labels


def rebuild(session, cache=None):
    calibration, seen = exclusions()
    for earlier in SESSIONS[: SESSIONS.index(session)]:
        verify(ROOT / f"{earlier}.json", generate(earlier, seen))
    return calibration, generate(session, seen, cache)
