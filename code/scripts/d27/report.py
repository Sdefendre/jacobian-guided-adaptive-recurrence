"""Replay input generation, paired comparisons and work checks without Metal."""

import argparse
from collections import Counter
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from scripts.d25.design import LOAD_LIMIT
from .data import generate_session, previous
from .design import POLICIES, ROOT, SEEDS, SESSIONS, TESTS, draw_seed, schedule
from . import islands
from .measure import assignments, check_trials
from scripts.recordings import matches_source
from .run import source_hash


def validate(session, doc, generated):
    meta = doc["metadata"]
    panels, inputs, batches, labels = generated
    if (
        doc["panels"] != panels
        or doc["inputs"] != inputs
        or meta["session"] != session
        or meta["pins"] != PINS
        or not matches_source(ROOT / f"{session}.json", doc, source_hash())
    ):
        raise ValueError("Changed source, inputs, session or fits")
    samples = meta["samples"]
    if (
        len(samples) < 3
        or any(not isfinite(v) or v < 0 for pair in samples for v in pair)
        or any(
            b[0] <= a[0] or (b[0] < 90 and b[0] - a[0] < 4.99)
            for a, b in zip(samples, samples[1:])
        )
        or (samples[-1][0] < 90 and max(p[1] for p in samples[-3:]) > LOAD_LIMIT)
    ):
        raise ValueError("Invalid load history")
    refs = {rooms: targets(batch) for rooms, batch in batches.items()}
    calls = predictions = ticks = columns = 0
    drift = 0
    rows = []
    extra = session == "islands"
    if extra and meta["island_source"] != islands.island_hash():
        raise ValueError("Changed follow-up source")
    expected = (
        islands.sequence()
        if extra
        else (
            (seed, n, draw_seed(session, n, seed), order)
            for seed, n, order in schedule(session)
        )
    )
    for b, (seed, level, draw, order) in zip(doc["blocks"], expected, strict=True):
        if (
            b["seed"],
            b["rooms"],
            b.get("islands"),
            b["draw"],
            b["order"],
            b["refs"],
        ) != (
            seed,
            0 if extra else level,
            level if extra else None,
            draw,
            order,
            refs[level],
        ):
            raise ValueError("Changed schedule or reference")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Invalid block load")
        groups = assignments(batches[level][0][0], draw)
        if level == 2048 and not np.array_equal(groups["dense8"], groups["tail8"]):
            raise ValueError("Negative control differs")
        trials = b["trials"]
        result = check_trials(trials, refs[level], groups, labels[level])
        if result != b["result"]:
            raise ValueError("Changed decision or timing")
        device, selection, families = {}, {}, {}
        for k, t in trials.items():
            device[k] = median(t["device_ns"]) / 1e6
            selection[k] = median(t["selection_ns"]) / 1e6
            families[k] = t["gpu_small"]["families"]
            n = len(t["wall_ns"])
            calls += n
            for side in t["sides"]:
                predictions += n * side["timely"]
                ticks += n * side["rounds"]
                columns += n * side["columns"]
                drift = max(drift, side["max_drift"])
        rows.append(
            dict(
                seed=seed,
                level=level,
                load=b["load"],
                device=device,
                selection=selection,
                families=families,
                **result,
            )
        )
    loads = [r["load"] for r in rows]
    if median(loads) != meta["median_load"]:
        raise ValueError("Changed median load")
    return dict(
        rows=rows,
        load=median(loads),
        minimum=min(loads),
        maximum=max(loads),
        calls=calls,
        predictions=predictions,
        ticks=ticks,
        columns=columns,
        drift=drift,
    )


def audit():
    if tuple(s for s, _, _ in models()) != SEEDS:
        raise ValueError("Unexpected fits")
    _, seen = previous()
    sessions = {}
    last = config = None
    for session in (*SESSIONS, "islands"):
        doc = json.loads((ROOT / f"{session}.json").read_bytes())
        meta = doc["metadata"]
        stamp = datetime.fromisoformat(meta["created"])
        machine = tuple(
            meta[k]
            for k in ("device", "cores", "python", "os", "numpy", "torch", "source")
        )
        if last is not None and (stamp <= last or machine != config):
            raise ValueError("Changed hardware, software, scorer or session order")
        last, config = stamp, machine
        panels = (
            islands.generate(seen)
            if session == "islands"
            else generate_session(session, seen)
        )
        sessions[session] = validate(session, doc, panels)
    if len(seen) != 64512:
        raise ValueError("Wrong number of distinct layouts")
    return dict(
        extra=sessions.pop("islands"),
        sessions=sessions,
        policies=POLICIES,
        tests=TESTS,
        fits=SEEDS,
    )


def describe(data):
    combined = []
    for name, session in {**data["sessions"], "islands": data["extra"]}.items():
        print(name, {k: v for k, v in session.items() if k != "rows"})
        if name != "islands":
            combined.extend(session["rows"])
        for level in sorted({r["level"] for r in session["rows"]}):
            rows = [r for r in session["rows"] if r["level"] == level]
            print(name, level, "winners", dict(Counter(r["winner"] for r in rows)))
            for key, (policy, _) in TESTS.items():
                a = [r["ms"][policy] for r in rows]
                b = [r["ms"][r["tests"][key]["best"]] for r in rows]
                print(
                    key,
                    f"{mean(a):.3f} ± {stdev(a):.3f} vs {mean(b):.3f} ± {stdev(b):.3f}",
                    f"{100 * (1 - mean(a) / mean(b)):.2f}%",
                    sum(r["tests"][key]["passed"] for r in rows),
                    "passes",
                )
    for title, group in (
        ("mixed", [r for r in combined if r["level"] != 2048]),
        ("control", [r for r in combined if r["level"] == 2048]),
        ("all", combined),
    ):
        print(
            title,
            len(group),
            "wins / passes",
            {
                k: tuple(
                    sum(r["tests"][k][metric] for r in group)
                    for metric in ("win", "passed")
                )
                for k in TESTS
            },
        )


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    return template.replace(
        "/* DATA */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    data = audit()
    describe(data)
    with args.out.open("x") as f:
        f.write(render(data))


if __name__ == "__main__":
    main()
