"""Offline audit of the saved sessions. Running it never starts a GPU job."""

import argparse
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median, stdev

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from scripts.d25.design import LOAD_LIMIT
from .data import exclusions, generate
from .design import (
    CANDIDATES,
    MAIN,
    MIXES,
    POLICIES,
    ROOT,
    SEEDS,
    SESSIONS,
    SHIFT,
    compare,
    schedule,
    verdict,
)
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
        raise ValueError("Source, input or fit mismatch")
    samples = meta["samples"]
    if (
        len(samples) < 3
        or any(
            len(pair) != 2 or any(not isfinite(v) or v < 0 for v in pair)
            for pair in samples
        )
        or any(
            b[0] <= a[0] or (b[0] < 90 and b[0] - a[0] < 4.99)
            for a, b in zip(samples, samples[1:])
        )
        or (samples[-1][0] < 90 and max(p[1] for p in samples[-3:]) > LOAD_LIMIT)
    ):
        raise ValueError("Changed pre-run load check")
    refs = {k: targets(v) for k, v in batches.items()}
    selections = {k: assignments(v[0][0]) for k, v in batches.items()}
    calls = predictions = ticks = columns = 0
    drift = 0
    rows = []
    for b, (seed, name, order) in zip(doc["blocks"], schedule(session), strict=True):
        groups, _, info = selections[name]
        if (b["seed"], b["batch"], b["order"], b["scores"], b["refs"]) != (
            seed,
            name,
            order,
            info,
            refs[name],
        ):
            raise ValueError("Changed schedule, reference or wall counts")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Invalid block load")
        trials = b["trials"]
        result = check_trials(trials, refs[name], groups, labels[name])
        if result != b["result"]:
            raise ValueError("Changed timing or comparison")
        device, selection = {}, {}
        for k, t in trials.items():
            device[k] = median(t["device_ns"]) / 1e6
            selection[k] = median(t["selection_ns"]) / 1e6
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
                batch=name,
                load=b["load"],
                device=device,
                calls_ns={k: v["wall_ns"] for k, v in trials.items()},
                selection=selection,
                **result,
            )
        )
    expected_calls = len(SEEDS) * len(MIXES) * len(POLICIES) * 8
    if (calls, predictions) != (expected_calls, expected_calls * 2176):
        raise ValueError("Incomplete recording")
    loads = [r["load"] for r in rows]
    if median(loads) != meta["median_load"]:
        raise ValueError("Wrong median load")
    batches_info = {}
    for name, (groups, _, info) in selections.items():
        batches_info[name] = dict(
            eligible=info["eligible"],
            cutoff=info["cutoff"],
            broad=info["broad"],
            histogram=info["histogram"],
            gpu={k: len(v) for k, v in groups.items()},
            families={
                k: [int((labels[name][v] == j).sum()) for j in range(4)]
                for k, v in groups.items()
            },
        )
    return dict(
        rows=rows,
        inputs=batches_info,
        load=median(loads),
        minimum=min(loads),
        maximum=max(loads),
        calls=calls,
        predictions=predictions,
        ticks=ticks,
        columns=columns,
        drift=drift,
    )


def regenerate():
    """Rebuild in order so the second session excludes the entire first."""
    _, seen = exclusions()
    for session in SESSIONS:
        yield generate(session, seen)


def audit(inputs=None):
    if tuple(f[0] for f in models()) != SEEDS:
        raise ValueError("Unexpected fits")
    sessions = {}
    last = config = None
    for session, generated in zip(
        SESSIONS, regenerate() if inputs is None else inputs, strict=True
    ):
        doc = json.loads((ROOT / f"{session}.json").read_bytes())
        meta = doc["metadata"]
        stamp = datetime.fromisoformat(meta["created"])
        machine = tuple(
            meta[k]
            for k in ("device", "cores", "python", "os", "numpy", "torch", "source")
        )
        if last is not None and (stamp <= last or machine != config):
            raise ValueError("Changed session order, machine or scorer")
        last, config = stamp, machine
        sessions[session] = validate(session, doc, generated)
    return dict(
        sessions=sessions,
        policies=POLICIES,
        main=MAIN,
        shift=SHIFT,
        mixes=MIXES,
        fits=SEEDS,
    )


def summarize(rows, arm, rival):
    comparisons = [compare(r, arm, rival) for r in rows]
    a = [r["twice_ns"][arm] / 2e6 for r in rows]
    b = [
        r["twice_ns"][c["baseline"]] / 2e6
        for r, c in zip(rows, comparisons, strict=True)
    ]
    return dict(
        time=mean(a),
        sd=stdev(a),
        ref=mean(b),
        ref_sd=stdev(b),
        saving=100 * (1 - mean(a) / mean(b)),
        worst=100 * max(v / w - 1 for v, w in zip(a, b, strict=True)),
        wins=sum(c["win"] for c in comparisons),
        saves=sum(c["saved"] for c in comparisons),
        within=sum(c["within"] for c in comparisons),
    )


def predicted_branch(info):
    """Exploratory rule recorded after session one. No observed time enters."""
    return "fixed256" if info["eligible"] < 256 and info["broad"] >= 1024 else "flex8"


def proxy(rows, inputs):
    """Reuse a control median. This proxy excludes the decision cost."""
    proposed = []
    agreement = 0
    misses = []
    for row in rows:
        choice = predicted_branch(inputs[row["batch"]])
        times = row["twice_ns"]
        chosen = times[choice]
        best = times[row["best"]]
        agreement += int(best == chosen)
        if 10 * chosen > 11 * best:
            misses.append(
                (row["batch"], row["seed"], choice, 100 * (chosen / best - 1))
            )
        proposed.append(dict(twice_ns={**times, "proxy": chosen}))
    return dict(
        agreement=agreement,
        misses=misses,
        **{k: summarize(proposed, "proxy", k) for k in ("best", "flex8", "fixed256")},
    )


def describe(data):
    for session, v in data["sessions"].items():
        print(session, {k: t for k, t in v.items() if k not in ("rows", "inputs")})
        for name in MIXES:
            rows = [r for r in v["rows"] if r["batch"] == name]
            print(
                session,
                name,
                "512th score",
                v["inputs"][name]["cutoff"],
                "GPU",
                v["inputs"][name]["gpu"],
            )
            print("Fixed256 vs Flex8", summarize(rows, "fixed256", "flex8"))
            for arm in CANDIDATES:
                print(arm, summarize(rows, arm, "best"))
        for title, names in (("main", MAIN), ("transfer", SHIFT)):
            rows = [r for r in v["rows"] if r["batch"] in names]
            print(session, title, "Untimed proxy", proxy(rows, v["inputs"]))
            for arm in CANDIDATES:
                print(session, title, arm, verdict(rows, arm))
                for rival in (
                    "best",
                    "flex8",
                    "fixed256",
                    "d28",
                    "queue8",
                    "fixed512",
                    "cpu8",
                    "metal",
                ):
                    print(rival, summarize(rows, arm, rival))
                for r in rows:
                    if not r["within"][arm]:
                        print("Breach", arm, r["batch"], r["seed"], r["best"])
                for changed in (False, True):
                    sub = [
                        r
                        for r in rows
                        if (
                            v["inputs"][r["batch"]]["gpu"][arm]
                            != v["inputs"][r["batch"]]["gpu"]["flex8"]
                        )
                        == changed
                    ]
                    if sub:
                        print(
                            "Changed route",
                            changed,
                            len(sub),
                            summarize(sub, arm, "flex8"),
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
