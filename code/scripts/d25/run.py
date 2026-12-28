"""Launch one D2.5 recording in a fresh process. Never resume or overwrite."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from statistics import median
from time import monotonic, sleep

from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import checkpoints, environment
from scripts.d24.router import runtime
from .design import (
    ROOT,
    COUNTS,
    LOAD_LIMIT,
    POLICIES,
    SEEDS,
    SETS,
    rebuild,
    request,
    schedule,
)
from .dispatch import dispatch
from .measure import measure


def source_hash():
    directory = Path(__file__).parent
    return hashlib.sha256(
        b"\0".join(
            (directory / f"{k}.py").read_bytes()
            for k in ("design", "dispatch", "measure", "run")
        )
    ).hexdigest()


def revision():
    r = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
    )
    return r.stdout.strip() if r.returncode == 0 else "archive"


def settle():
    """Bound the wait. Once started, include every observation."""
    start = monotonic()
    samples = []
    while True:
        elapsed = monotonic() - start
        samples.append([elapsed, os.getloadavg()[0]])
        if len(samples) >= 3 and max(x[1] for x in samples[-3:]) <= LOAD_LIMIT:
            break
        if elapsed >= 90:
            break
        sleep(min(5, 90 - elapsed))
    return samples


def warm(router, calibration, fit):
    _, route, opts = fit
    for n in COUNTS:
        data = request(calibration, n)
        refs = targets(data)
        xs = tuple(side[0] for side in data)
        for k in POLICIES:
            out = dispatch(router, k, xs, route, opts["square_stay"])
            if not correct(grade(out, data), refs):
                raise ArithmeticError(f"Warmup failed for {n}, {k}")
            del out


def write_record(path, doc):
    """Keep each trial on one line so review diffs stay readable."""

    def dump(x):
        return json.dumps(x, allow_nan=False, separators=(",", ":"))

    with path.open("x") as f:
        f.write(
            dump({k: v for k, v in doc.items() if k != "blocks"})[:-1]
            + ',\n"blocks":[\n'
        )
        for i, block in enumerate(doc["blocks"]):
            if i:
                f.write(",\n")
            f.write(
                dump({k: v for k, v in block.items() if k != "trials"})[:-1]
                + ',\n"trials":{\n'
            )
            f.write(
                ",\n".join(dump(k) + ":" + dump(v) for k, v in block["trials"].items())
            )
            f.write("}}")
        f.write("\n]}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=SETS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    name = args.session
    dest = args.out or ROOT / f"{name}.json"
    if dest.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(dest, args.cache)
    started = monotonic()
    version = source_hash()
    commit = revision()
    fits = {s: (s, r, o) for s, r, o in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Wrong fits")
    calibration, cases = rebuild(name, args.cache)
    panels, batch = cases[name]
    print(
        "Verified",
        name,
        len(panels),
        "panels, longest distance",
        max(max(v["lengths"]) for v in panels.values()),
        flush=True,
    )
    blocks = []
    with runtime({}) as router:
        meta = environment(router)
        meta.update(
            format_version=2,
            source=version,
            revision=commit,
            session=name,
            created=datetime.now(timezone.utc).isoformat(),
        )
        warm(router, calibration, fits[SEEDS[0]])
        print(meta["device"], "warmup complete, checking load", flush=True)
        meta["samples"] = settle()
        save(folder / "session.json", meta)
        print("Start", meta["samples"][-1], flush=True)
        start = monotonic()
        for seed, n, order in schedule(name):
            block = measure(
                router,
                request(batch, n),
                fits[seed],
                order,
                folder / f"{seed}_{n}.json",
            )
            blocks.append(block)
            if len(blocks) % 5 == 0:
                burst = next(b for b in blocks[-5:] if b["count"] == 2048)
                t = burst["result"]
                print(
                    name,
                    seed,
                    "elapsed",
                    round(monotonic() - start, 1),
                    "burst ms",
                    {k: round(v, 2) for k, v in t["ms"].items()},
                    "passes",
                    [k for k, v in t["tests"].items() if v["passed"]],
                    flush=True,
                )
        meta.update(recording_seconds=monotonic() - start, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - started,
        median_load=median(b["load"] for b in blocks),
    )
    doc = dict(metadata=meta, panels=panels, blocks=blocks)
    write_record(dest, doc)
    if json.loads(dest.read_bytes()) != json.loads(json.dumps(doc, allow_nan=False)):
        raise ValueError("Failed record round trip")
    print(
        "Saved",
        dest,
        "load",
        meta["median_load"],
        "seconds",
        meta["total_seconds"],
        flush=True,
    )


if __name__ == "__main__":
    main()
