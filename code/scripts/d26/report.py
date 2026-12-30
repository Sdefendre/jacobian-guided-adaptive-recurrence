"""Rebuild layouts and audit paired comparisons independently of live devices."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from scripts.d22.data import FAMILIES
from scripts.d22.models import models, PINS
from scripts.d23.data import targets
from scripts.d25.design import LOAD_LIMIT
from scripts.recordings import matches_source
from .design import ROOT, SEEDS, TESTS, ORDER, POLICIES, rebuild, schedule
from .measure import assignment, check_trials
from .mix import NAMES, mixtures, mix_hash, sequence
from .run import source_hash


def validate(session, doc, panels, batches, *, folder=ROOT):
    meta = doc["metadata"]
    current = source_hash()
    if not matches_source(folder / f"{session}.json", doc, current, study=ROOT.name):
        raise ValueError("Unknown source or modified historical recording")
    archived = meta["source"] != current
    if not archived and meta.get("format_version") != 2:
        raise ValueError("Expected D2.6 recording format version 2")
    if session == "mix":
        conditions, batches = mixtures(batches)
        if doc["conditions"] != conditions or meta["mix_source"] != mix_hash():
            raise ValueError("Changed exploratory inputs or mixture code")
        names = NAMES
        originals = ("F", "G")
        expected = sequence()
    else:
        names = sorted(ORDER[session], key=lambda k: (len(k), k))
        originals = [k for k in names if len(k) == 1]
        expected = schedule(session)
    if (
        doc["panels"] != {k: panels[k] for k in originals}
        or meta["session"] != session
        or meta["pins"] != PINS
    ):
        raise ValueError("Input, session, source or model mismatch")
    samples = meta["samples"]
    if (
        len(samples) < 3
        or any(not isfinite(x) or x < 0 for pair in samples for x in pair)
        or any(
            b[0] <= a[0] or (b[0] < 90 and b[0] - a[0] < 4.99)
            for a, b in zip(samples, samples[1:])
        )
        or (samples[-1][0] < 90 and max(p[1] for p in samples[-3:]) > LOAD_LIMIT)
    ):
        raise ValueError("Changed load trace")
    refs = {k: targets(batches[k]) for k in names}
    masks = {k: assignment(tuple(v[0] for v in batches[k])) for k in names}
    data = {k: [] for k in names}
    loads = []
    calls = predictions = ticks = columns = 0
    drift = 0
    for b, (seed, name, order) in zip(doc["blocks"], expected, strict=True):
        if (b["batch"], b["seed"], b["order"], b["refs"]) != (
            name,
            seed,
            order,
            refs[name],
        ):
            raise ValueError("Request, sequence or reference changed")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Bad block load")
        loads.append(b["load"])
        trials = b["trials"]
        result = check_trials(trials, refs[name], masks[name], archived=archived)
        if result != b["result"]:
            raise ValueError("Changed medians or decisions")
        device = {}
        for k, t in trials.items():
            device[k] = median(t["device_ns"]) / 1e6
            n = len(t["wall_ns"])
            calls += n
            for side in t["sides"]:
                predictions += n * side["timely"]
                ticks += n * side["rounds"]
                columns += n * side["columns"]
                drift = max(drift, side["max_drift"])
        data[name].append(dict(seed=seed, load=b["load"], device=device, **result))
    if median(loads) != meta["median_load"]:
        raise ValueError("Wrong load statistic")
    for v in data.values():
        v.sort(key=lambda row: row["seed"])
    return dict(
        batches=data,
        load=median(loads),
        minimum=min(loads),
        maximum=max(loads),
        calls=calls,
        predictions=predictions,
        ticks=ticks,
        columns=columns,
        drift=drift,
    )


def audit(folder=ROOT):
    if tuple(s for s, _, _ in models()) != SEEDS:
        raise ValueError("Unexpected model sequence")
    _, panels, batches = rebuild()
    rooms = FAMILIES.index("rooms")
    for name in panels:
        small = batches[name][0][0]
        counts = np.count_nonzero(small, axis=(1, 2))
        room_mask = np.arange(len(small)) % len(FAMILIES) == rooms
        if not (np.all(counts[room_mask] == 809) and np.all(counts[~room_mask] <= 762)):
            raise ValueError("Density no longer separates room layouts")
    sessions = {}
    last = hardware = None
    for session in (*ORDER, "mix"):
        doc = json.loads((folder / f"{session}.json").read_bytes())
        meta = doc["metadata"]
        start = datetime.fromisoformat(meta["created"])
        config = tuple(
            meta[k]
            for k in ("device", "cores", "os", "python", "numpy", "torch", "source")
        )
        if last is not None and (start <= last or config != hardware):
            raise ValueError("Environment, scorer or recording order changed")
        hardware, last = config, start
        sessions[session] = validate(session, doc, panels, batches, folder=folder)
    return dict(
        exploratory=sessions.pop("mix"),
        conditions=doc["conditions"],
        sessions=sessions,
        tests=TESTS,
        policies=POLICIES,
        limit=LOAD_LIMIT,
    )


def compare(rows, key):
    arm = TESTS[key][0]
    a = [r["ms"][arm] for r in rows]
    b = [r["ms"][r["tests"][key]["best"]] for r in rows]
    return dict(
        mean=mean(a),
        sd=stdev(a),
        ref=mean(b),
        ref_sd=stdev(b),
        saving=100 * (1 - mean(a) / mean(b)),
        worst=100 * min(1 - i / j for i, j in zip(a, b, strict=True)),
        passes=sum(r["tests"][key]["passed"] for r in rows),
    )


def describe(data):
    for session, v in {**data["sessions"], "mix": data["exploratory"]}.items():
        print(session, {k: t for k, t in v.items() if k != "batches"})
        for name, rows in v["batches"].items():
            print(session, name, "winners", dict(Counter(r["winner"] for r in rows)))
            for key in TESTS:
                print(
                    session,
                    name,
                    key,
                    "{mean:.2f} ± {sd:.2f} vs {ref:.2f} ± {ref_sd:.2f}, "
                    "{saving:.2f}% worst {worst:.2f}% {passes}/8".format(
                        **compare(rows, key)
                    ),
                )
    for size in (1, 2):
        group = [
            r
            for v in data["sessions"].values()
            for name, rows in v["batches"].items()
            if len(name) == size
            for r in rows
        ]
        print(
            "Size",
            size,
            len(group),
            "pairs",
            {k: sum(r["tests"][k]["passed"] for r in group) for k in TESTS},
        )
    for name in ("D", "E", "DE"):
        a, b = (s["batches"][name] for s in data["sessions"].values())
        print(
            name,
            "winner changes",
            sum(x["winner"] != y["winner"] for x, y in zip(a, b, strict=True)),
        )


def render(data):
    html = Path(__file__).with_name("results.template.html").read_text()
    return html.replace(
        "/* DATA */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    data = audit(args.records)
    describe(data)
    with args.out.open("x") as f:
        f.write(render(data))


if __name__ == "__main__":
    main()
