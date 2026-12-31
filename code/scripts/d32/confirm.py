"""Independent D3.2 follow-up on the two unfiltered S896 and S897 mixtures."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np

from scripts.d16.data import digest, key
from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d24.measure import checkpoints, environment
from scripts.d25.run import revision, settle, write_record
from scripts.d27.data import shuffled
from scripts.d28.data import verify
from . import data, design
from .design import ROOT, SEEDS, SESSIONS
from .dispatch import runtime
from .measure import measure
from .run import source_hash, warm

MIXES = {
    f"{name}-{slot}": design.MIXES[name]
    for slot, name in enumerate(("S896", "S897", "S896", "S897"), 1)
}
PRIOR = data.PRIOR + 2 * data.PER_SESSION
PER_SESSION = 128 + 2048 * len(MIXES)


def version():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    slots = tuple(MIXES)[::direction]
    orders = design.schedule(session)
    for j, seed in enumerate(SEEDS[::direction]):
        i = j % len(slots)
        for name in slots[i:] + slots[:i]:
            yield seed, name, next(orders)[2]


def generate(session, seen, cache=None):
    i = SESSIONS.index(session)
    base = (172000, 173000)[i]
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


def earlier(archive, folders):
    calibration, seen = (
        data.exclusions() if archive is None else data.from_archive(archive)
    )
    for session, folder in zip(SESSIONS, folders, strict=True):
        path = ROOT / f"{session}.json"
        if folder is None:
            verify(path, data.generate(session, seen))
            continue
        for name, rec in json.loads(path.read_bytes())["panels"].items():
            with np.load(folder / (name + ".npz")) as f:
                x = f["x"]
                if digest(np.stack((x, f["y"]), 1)) != rec["digest"]:
                    raise ValueError("Changed earlier panel")
                seen.update(key(grid) for grid in x)
    return calibration, seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=SESSIONS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--first", type=Path, help="Optional first main panel cache")
    parser.add_argument("--second", type=Path, help="Optional second main panel cache")
    args = parser.parse_args()
    session = args.session
    dest = args.out or ROOT / f"confirm-{session}.json"
    if dest.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(dest, args.cache)
    start = monotonic()
    source, runner, commit = source_hash(), version(), revision()
    fits = {s: (s, r, o) for s, r, o in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Unexpected model sequence")
    print("Checking exclusions and building", session, commit, flush=True)
    calibration, seen = earlier(args.archive, (args.first, args.second))
    for previous in SESSIONS[: SESSIONS.index(session)]:
        verify(ROOT / f"confirm-{previous}.json", generate(previous, seen))
    panels, inputs, batches, labels = generate(session, seen, args.cache)
    print(
        "Panels",
        len(panels),
        "longest",
        max(max(p["lengths"]) for p in panels.values()),
        flush=True,
    )
    blocks = []
    with runtime() as router:
        meta = environment(router[0])
        meta.update(
            session=session,
            prior_archive=data.ARCHIVE if args.archive is not None else None,
            revision=commit,
            source=source,
            confirmation_source=runner,
            created=datetime.now(timezone.utc).isoformat(),
        )
        warm(router, calibration, fits[SEEDS[0]])
        print("Warmed", meta["device"], "checking load", flush=True)
        meta["samples"] = settle()
        save(folder / "session.json", meta)
        print("Start", meta["samples"][-1], flush=True)
        tick = monotonic()
        for seed, name, order in schedule(session):
            blocks.append(
                measure(
                    router,
                    batches[name],
                    fits[seed],
                    name,
                    order,
                    labels[name],
                    folder / f"{seed}_{name}.json",
                )
            )
            if len(blocks) % len(MIXES) == 0:
                print(seed, "elapsed", round(monotonic() - tick, 2), flush=True)
        meta.update(recording_seconds=monotonic() - tick, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - start, median_load=median(b["load"] for b in blocks)
    )
    doc = dict(metadata=meta, panels=panels, inputs=inputs, blocks=blocks)
    write_record(dest, doc)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(doc, allow_nan=False)):
        raise ValueError("Saved record differs")
    print("Saved", dest, meta["median_load"], meta["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
