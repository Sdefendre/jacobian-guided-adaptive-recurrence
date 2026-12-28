"""Audit saved timing blocks and render an offline explorer without a GPU."""

import argparse
from datetime import datetime
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from .design import (
    COUNTS,
    LOAD_LIMIT,
    ROOT,
    SEEDS,
    SETS,
    TESTS,
    rebuild,
    request,
    schedule,
    threshold,
)
from .measure import check_trials
from .run import source_hash


# Only these two published files predate per-command timing.
ARCHIVE = {
    "D": "90136d49badb959f9885283ac63748cbf0dc285cd969f110f5ea4f3e515d5919",
    "E": "7e7f438fdeae518639625cd4cc78119f3f6d6b0b86027577055ff345a8d6d17f",
}
ARCHIVE_SOURCE = "65b4896af8f22d8afde79d59aee77ff79f389baec708d0b9c2544fa91237d38d"


def read_record(folder, name):
    raw = (folder / f"{name}.json").read_bytes()
    archived = sha256(raw).hexdigest() == ARCHIVE[name]
    doc = json.loads(raw)
    if not archived and doc["metadata"].get("format_version") != 2:
        raise ValueError(f"Unknown or modified legacy record: {name}")
    return doc, archived


def validate(name, doc, cases, *, archived=False):
    """Regenerate targets from layouts and recompute all paired decisions."""
    panels, batch = cases
    meta = doc["metadata"]
    if (
        meta["session"] != name
        or meta["source"] != (ARCHIVE_SOURCE if archived else source_hash())
        or meta["pins"] != PINS
        or doc["panels"] != panels
    ):
        raise ValueError("Mismatched session, inputs, code or models")
    samples = meta["samples"]
    if (
        len(samples) < 3
        or any(not isfinite(x) or x < 0 for pair in samples for x in pair)
        or any(b[0] - a[0] < 4.99 and b[0] < 90 for a, b in zip(samples, samples[1:]))
        or (samples[-1][0] < 90 and max(x[1] for x in samples[-3:]) > LOAD_LIMIT)
    ):
        raise ValueError("Invalid load wait")
    refs = {n: targets(request(batch, n)) for n in COUNTS}
    records = {n: [] for n in COUNTS}
    loads = []
    calls = predictions = ticks = columns = 0
    max_drift = 0.0
    for b, (seed, n, order) in zip(doc["blocks"], schedule(name), strict=True):
        if (b["seed"], b["count"], b["order"], b["refs"]) != (seed, n, order, refs[n]):
            raise ValueError("Changed order, pairing or reference")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Invalid load")
        loads.append(b["load"])
        result = check_trials(b["trials"], refs[n], archived=archived)
        if b["result"] != result:
            raise ValueError("Wrong median, comparator or pass decision")
        records[n].append(dict(seed=seed, **result))
        for row in b["trials"].values():
            reps = len(row["wall_ns"])
            calls += reps
            for side in row["sides"]:
                predictions += reps * side["timely"]
                ticks += reps * side["rounds"]
                columns += reps * side["columns"]
                max_drift = max(max_drift, side["max_drift"])
    if meta["median_load"] != median(loads):
        raise ValueError("Wrong load summary")
    return dict(
        records=records,
        load=median(loads),
        minimum=min(loads),
        maximum=max(loads),
        lower=median(loads) <= LOAD_LIMIT,
        calls=calls,
        predictions=predictions,
        ticks=ticks,
        columns=columns,
        max_drift=max_drift,
    )


def audit(folder=ROOT):
    if tuple(s for s, _, _ in models()) != SEEDS:
        raise ValueError("Unexpected model seeds")
    _, cases = rebuild()
    sessions = {}
    hardware = None
    last = None
    for name in SETS:
        doc, archived = read_record(folder, name)
        meta = doc["metadata"]
        config = tuple(
            meta[k]
            for k in ("device", "cores", "os", "python", "numpy", "torch", "source")
        )
        start = datetime.fromisoformat(meta["created"])
        if last is not None and (config != hardware or start <= last):
            raise ValueError("Environment or scorer changed, or sessions out of order")
        last, hardware = start, config
        sessions[name] = validate(name, doc, cases[name], archived=archived)
    groups = {
        n: [r for s in sessions.values() for r in s["records"][n]] for n in COUNTS
    }
    return dict(
        sessions=sessions,
        counts=COUNTS,
        tests=TESTS,
        threshold=threshold(groups),
        loadLimit=LOAD_LIMIT,
        qualified=all(s["lower"] for s in sessions.values()),
    )


def comparison(rows, key):
    candidate = TESTS[key][0]
    a = [r["ms"][candidate] for r in rows]
    b = [r["ms"][r["tests"][key]["best"]] for r in rows]
    return dict(
        candidate=mean(a),
        spread=stdev(a),
        control=mean(b),
        control_sd=stdev(b),
        saving=100 * (1 - mean(a) / mean(b)),
        worst=100 * min(1 - i / j for i, j in zip(a, b, strict=True)),
        passes=sum(r["tests"][key]["passed"] for r in rows),
    )


def render(data):
    text = Path(__file__).with_name("results.template.html").read_text()
    return text.replace(
        "/* DATA */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh report destination")
    data = audit(args.records)
    print(
        "Lower load",
        data["qualified"],
        "first sustained primary margin",
        data["threshold"],
    )
    for name, s in data["sessions"].items():
        print(name, {k: v for k, v in s.items() if k != "records"})
        for n, rows in s["records"].items():
            for key in TESTS:
                print(
                    name,
                    n,
                    key,
                    "{candidate:.2f} ± {spread:.2f} vs {control:.2f} ± {control_sd:.2f}, "
                    "{saving:.2f}% worst {worst:.2f}% {passes}/8".format(
                        **comparison(rows, key)
                    ),
                )
    with args.out.open("x") as dest:
        dest.write(render(data))


if __name__ == "__main__":
    main()
