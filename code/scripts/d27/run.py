"""Run a single session with durable checkpoints and no timing retries."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

from scripts.d22.evaluate import save
from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import checkpoints, environment
from scripts.d25.design import request
from scripts.d25.run import revision, settle, write_record
from scripts.d26.dispatch import runtime
from scripts.recordings import matches_source
from .data import rebuild
from .design import POLICIES, ROOT, SEEDS, SESSIONS, draw_seed, schedule
from .dispatch import dispatch
from .measure import measure


def source_hash():
    directory = Path(__file__).resolve().parent
    # Pin the follow-up generator too, including when reading the original archive.
    files = [
        directory / f"{k}.py"
        for k in ("data", "design", "dispatch", "measure", "run", "islands")
    ]
    for number in range(20, 27):
        files.extend(
            sorted(
                path
                for path in (directory.parent / f"d{number}").iterdir()
                if path.suffix in {".py", ".cpp", ".mm", ".metal"}
                and path.name != "report.py"
            )
        )
    return sha256(b"\0".join(p.read_bytes() for p in files)).hexdigest()


def verify_recording(session, doc, panels, inputs, *, folder=ROOT):
    """Check the session manifest and identify byte-pinned legacy recordings."""
    meta = doc["metadata"]
    current = source_hash()
    if (
        doc["panels"] != panels
        or doc["inputs"] != inputs
        or meta["session"] != session
        or meta["pins"] != PINS
        or not matches_source(folder / f"{session}.json", doc, current, study=ROOT.name)
    ):
        raise ValueError("Changed source, inputs, session or fits")
    archived = meta["source"] != current
    version = meta.get("format_version")
    if not archived and (type(version) is not int or version != 2):
        raise ValueError("Expected D2.7 recording format version 2")
    return archived


def warm(router, calibration, fit):
    _, route, opts = fit
    batch = request(calibration, 2048)
    xs = tuple(side[0] for side in batch)
    refs = targets(batch)
    for k in POLICIES:
        out, _, _ = dispatch(router, k, xs, route, opts["square_stay"], 127999)
        if not correct(grade(out, batch), refs):
            raise ArithmeticError(f"Warmup failure for {k}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=SESSIONS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    session = args.session
    dest = args.out or ROOT / f"{session}.json"
    if dest.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(dest, args.cache)
    start = monotonic()
    version, commit = source_hash(), revision()
    fits = {s: (s, r, o) for s, r, o in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Unexpected model sequence")
    print("Regenerating exclusions and building", session, commit, flush=True)
    calibration, (panels, inputs, batches, labels) = rebuild(session, args.cache)
    print(
        "Panels",
        len(panels),
        "longest",
        max(max(p["lengths"]) for p in panels.values()),
        flush=True,
    )
    blocks = []
    with runtime() as router:
        meta = environment(router)
        meta.update(
            session=session,
            revision=commit,
            source=version,
            created=datetime.now(timezone.utc).isoformat(),
        )
        warm(router, calibration, fits[SEEDS[0]])
        print("Warmed", meta["device"], "checking load", flush=True)
        meta["samples"] = settle()
        save(folder / "session.json", meta)
        print("Start", meta["samples"][-1], flush=True)
        tick = monotonic()
        for seed, rooms, order in schedule(session):
            blocks.append(
                measure(
                    router,
                    batches[rooms],
                    fits[seed],
                    rooms,
                    order,
                    draw_seed(session, rooms, seed),
                    labels[rooms],
                    folder / f"{seed}_{rooms}.json",
                )
            )
            if len(blocks) % 6 == 0:
                print(
                    seed,
                    "elapsed",
                    round(monotonic() - tick, 2),
                    [(b["rooms"], b["result"]["winner"]) for b in blocks[-6:]],
                    flush=True,
                )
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
