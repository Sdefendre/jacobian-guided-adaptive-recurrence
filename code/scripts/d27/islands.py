"""Independent, exploratory no-room check. Only the inputs and seeds change."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d24.measure import checkpoints, environment
from scripts.d25.run import revision, settle, write_record
from scripts.d26.dispatch import runtime
from .data import generate_session, previous, shuffled
from .design import ROOT, SEEDS, SESSIONS, schedule
from .measure import measure
from .run import source_hash, verify_recording, warm

COUNTS = (0, 256, 512, 683, 1024, 1536)


def island_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def sequence():
    for (seed, _, order), idx in zip(schedule("first"), range(48), strict=True):
        i, offset = divmod(idx, 6)
        count = (512, 0, 1024, 256, 1536, 683)[(offset + i) % 6]
        draw = 129500 + 10 * (COUNTS.index(count) + 1) + i
        yield seed, count, draw, order


def generate(seen, cache=None):
    if len(seen) != 52096:
        raise ValueError("Incomplete exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, 129000, seen, cache)
    batches, labels, inputs = {}, {}, {"large": digest(large[0])}
    for slot, count in enumerate(COUNTS, 1):
        half = (2048 - count) // 2
        sizes = (count, 0, 2048 - count - half, half)
        info, small, families = shuffled(33, sizes, 129000 + 10 * slot, seen, cache)
        panels.update(info)
        batches[count] = (small, large)
        labels[count] = families
        inputs[str(count)] = digest(small[0])
    if len(seen) != 64512:
        raise ValueError("Layout overlap")
    return panels, inputs, batches, labels


def main_exclusions(seen, folder):
    """Rebuild the exclusions from one consistent pair of main sessions."""
    source = None
    for session in SESSIONS:
        panels, inputs, _, _ = generate_session(session, seen)
        doc = json.loads((folder / f"{session}.json").read_bytes())
        verify_recording(session, doc, panels, inputs, folder=folder)
        if source is not None and source != doc["metadata"]["source"]:
            raise ValueError("Main sessions used different scoring code")
        source = doc["metadata"]["source"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "islands.json")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(args.out, args.cache)
    start = monotonic()
    source, extra, commit = source_hash(), island_hash(), revision()
    fits = {f[0]: f for f in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Unexpected fits")
    print("Building exclusions for island check", commit, flush=True)
    calibration, seen = previous()
    main_exclusions(seen, args.records)
    panels, inputs, batches, labels = generate(seen, args.cache)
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
            session="islands",
            revision=commit,
            source=source,
            island_source=extra,
            created=datetime.now(timezone.utc).isoformat(),
        )
        warm(router, calibration, fits[SEEDS[0]])
        meta["samples"] = settle()
        save(folder / "session.json", meta)
        print("Start", meta["device"], meta["samples"][-1], flush=True)
        tick = monotonic()
        for seed, count, draw, order in sequence():
            block = measure(
                router,
                batches[count],
                fits[seed],
                0,
                order,
                draw,
                labels[count],
                folder / f"{seed}_{count}.json",
            )
            blocks.append(dict(block, islands=count))
            if len(blocks) % 6 == 0:
                print(
                    seed,
                    round(monotonic() - tick, 2),
                    [(b["islands"], b["result"]["winner"]) for b in blocks[-6:]],
                    flush=True,
                )
        meta.update(recording_seconds=monotonic() - tick, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - start, median_load=median(b["load"] for b in blocks)
    )
    doc = dict(metadata=meta, panels=panels, inputs=inputs, blocks=blocks)
    write_record(args.out, doc)
    if json.loads(args.out.read_bytes()) != json.loads(
        json.dumps(doc, allow_nan=False)
    ):
        raise ValueError("Saved record differs")
    print("Saved", args.out, meta["median_load"], meta["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
