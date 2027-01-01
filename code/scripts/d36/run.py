"""Run a single session with durable checkpoints and no timing retries."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import monotonic, perf_counter_ns, time_ns, monotonic_ns

from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import checkpoints, environment
from scripts.d25.design import request
from scripts.d25.run import revision, settle, write_record
from .data import ARCHIVE, rebuild
from .design import (
    CANDIDATES,
    MIXES,
    POLICIES,
    ROOT,
    SEEDS,
    SESSIONS,
    schedule,
    quality,
)
from .dispatch import dispatch, runtime
from .measure import measure, calibrate


def source_hash():
    directory = Path(__file__).resolve().parent
    files = [
        directory / f"{k}.py" for k in ("data", "design", "dispatch", "measure", "run")
    ]
    for number in range(16, 36):
        files.extend(
            sorted(
                path
                for path in (directory.parent / f"d{number}").iterdir()
                if path.suffix in {".py", ".cpp", ".mm", ".metal"}
                and path.name != "report.py"
            )
        )
    return sha256(b"\0".join(p.read_bytes() for p in files)).hexdigest()


def warm(router, calibration, fit):
    _, route, opts = fit
    base = request(calibration, 2048)
    slalom = tuple(col[2::4].copy() for col in calibration[0])
    repeated = tuple(col.repeat(4, axis=0) for col in slalom)
    for batch in (base, (repeated, base[1])):
        xs = tuple(side[0] for side in batch)
        refs = targets(batch)
        for k in POLICIES:
            out, *_ = dispatch(
                router, k, xs, route, opts["square_stay"], perf_counter_ns(), 128
            )
            if not correct(grade(out, batch), refs):
                raise ArithmeticError(f"Warmup failure for {k}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=SESSIONS)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--prior-archive", type=Path, help="Optional verified D3.5 study ZIP"
    )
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
    print("Checking exclusions and building", session, commit, flush=True)
    calibration, (panels, inputs, batches, labels) = rebuild(
        session, args.cache, args.prior_archive
    )
    print(
        "Panels",
        len(panels),
        "longest",
        max(max(p["lengths"]) for p in panels.values()),
        flush=True,
    )
    blocks = []
    calibrations = {}
    with runtime() as router:
        meta = environment(router[0])
        meta.update(
            session=session,
            prior_archive=ARCHIVE if args.prior_archive is not None else None,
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
        clocks = time_ns(), monotonic_ns()
        for seed, name, order in schedule(session):
            if str(seed) not in calibrations:
                tag = f"cal-{seed}"
                rec = calibrate(
                    router,
                    batches[tag],
                    fits[seed],
                    session,
                    labels[tag],
                    folder / f"{tag}.json",
                )
                calibrations[str(seed)] = rec
                print(
                    "Frozen",
                    seed,
                    rec["decision"],
                    "price_ns",
                    rec["price_ns"],
                    flush=True,
                )
            blocks.append(
                measure(
                    router,
                    batches[name],
                    fits[seed],
                    name,
                    order,
                    labels[name],
                    folder / f"{seed}_{name}.json",
                    calibrations[str(seed)],
                    clocks,
                )
            )
            if len(blocks) % len(MIXES) == 0:
                print(
                    seed,
                    "elapsed",
                    round(monotonic() - tick, 2),
                    f"within 10% out of {len(MIXES)}",
                    {
                        k: sum(b["result"]["within"][k] for b in blocks[-len(MIXES) :])
                        for k in CANDIDATES
                    },
                    flush=True,
                )
        meta.update(recording_seconds=monotonic() - tick, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - start, median_load=median(b["load"] for b in blocks)
    )
    meta["quality"] = quality(meta["samples"], blocks)
    print("Quality", meta["quality"], flush=True)
    doc = dict(
        metadata=meta,
        calibrations=calibrations,
        panels=panels,
        inputs=inputs,
        blocks=blocks,
    )
    write_record(dest, doc)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(doc, allow_nan=False)):
        raise ValueError("Saved record differs")
    print("Saved", dest, meta["median_load"], meta["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
