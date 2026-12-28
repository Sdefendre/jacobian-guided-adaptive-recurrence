"""Run exactly one session. Each completed block gets its own durable record."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic

from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import checkpoints, environment
from scripts.d25.design import request
from scripts.d25.run import revision, settle, write_record
from .design import ORDER, POLICIES, ROOT, SEEDS, join, rebuild, schedule
from .dispatch import dispatch, runtime
from .measure import measure


def source_hash():
    return sha256(
        b"\0".join(
            Path(__file__).with_name(k + ".py").read_bytes()
            for k in ("design", "dispatch", "measure", "run")
        )
    ).hexdigest()


def warm(router, cal, fit):
    _, route, opts = fit
    base = request(cal, 2048)
    for data in (base, join(base, base)):
        xs = tuple(d[0] for d in data)
        refs = targets(data)
        for k in POLICIES:
            out = dispatch(router, k, xs, route, opts["square_stay"])
            if not correct(grade(out, data), refs):
                raise ArithmeticError(f"Warmup failure for {k}")
            del out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=ORDER)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    session = args.session
    dest = args.out or ROOT / f"{session}.json"
    if dest.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(dest, args.cache)
    start = monotonic()
    version = source_hash()
    commit = revision()
    fits = {s: (s, r, o) for s, r, o in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Wrong fits")
    calibration, info, data = rebuild(session, args.cache)
    panels = {k: info[k] for k in ORDER[session] if len(k) == 1}
    print(
        "Verified layouts",
        session,
        list(panels),
        "longest",
        max(max(p["lengths"]) for v in panels.values() for p in v.values()),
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
        for seed, name, order in schedule(session):
            block = measure(
                router,
                data[name],
                fits[seed],
                name,
                order,
                folder / f"{seed}_{name}.json",
            )
            blocks.append(block)
            if len(blocks) % 6 == 0:
                print(
                    seed,
                    "elapsed",
                    round(monotonic() - tick, 2),
                    [
                        (
                            b["batch"],
                            b["result"]["winner"],
                            b["result"]["tests"]["primary"]["passed"],
                        )
                        for b in blocks[-6:]
                    ],
                    flush=True,
                )
        meta.update(recording_seconds=monotonic() - tick, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - start, median_load=median(b["load"] for b in blocks)
    )
    doc = dict(metadata=meta, panels=panels, blocks=blocks)
    write_record(dest, doc)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(doc, allow_nan=False)):
        raise ValueError("Saved record differs")
    print("Saved", dest, meta["median_load"], meta["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
