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
from .data import ARCHIVE, exclusions, generate
from .design import (
    BRANCHES,
    REPEATS,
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
        or meta["prior_archive"] not in (None, ARCHIVE)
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
        groups, _, info, _ = selections[name]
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
                choice=info["choice"],
                eligible=info["eligible"],
                broad=info["broad"],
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
    for name, (groups, _, info, _) in selections.items():
        batches_info[name] = dict(
            eligible=info["eligible"],
            choice=info["choice"],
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


def variation(rows, repeat):
    """Measure the repeated control against its original without pooling either."""
    ref = REPEATS[repeat]
    pairs = [(r["twice_ns"][repeat], r["twice_ns"][ref]) for r in rows]
    gaps = [100 * abs(a - b) / b for a, b in pairs]
    return dict(
        signed=100 * (sum(a for a, _ in pairs) / sum(b for _, b in pairs) - 1),
        median_absolute=median(gaps),
        max_absolute=max(gaps),
        above=sum(10 * a > 11 * b for a, b in pairs),
        below=sum(10 * a < 9 * b for a, b in pairs),
    )


def diagnostics(rows):
    """Decompose mean excess time against the faster original into two terms."""
    if len(rows) < 2:
        raise ValueError("Need multiple paired times")
    t = [r["twice_ns"] for r in rows]
    selected = [q[r["choice"]] for q, r in zip(t, rows, strict=True)]
    best = [min(q[k] for k in BRANCHES) for q in t]
    switches = [q["switch8"] for q in t]

    def fixed_wins(row, controls):
        a, b = controls
        return (row[b] < row[a]) - (row[b] > row[a])

    result = dict(
        count=len(t),
        correct=sum(a == b for a, b in zip(selected, best, strict=True)),
        proxy_ms=mean(selected) / 2e6,
        live_ms=mean(switches) / 2e6,
        best_ms=mean(best) / 2e6,
        choice_gap_ms=(sum(selected) - sum(best)) / (len(t) * 2e6),
        live_gap_ms=(sum(switches) - sum(selected)) / (len(t) * 2e6),
        proxy_within=sum(10 * a <= 11 * b for a, b in zip(selected, best, strict=True)),
        winner_changes=sum(
            fixed_wins(q, BRANCHES) != fixed_wins(q, REPEATS) for q in t
        ),
        repeats={k: variation(rows, k) for k in REPEATS},
        candidates={},
    )
    for arm in CANDIDATES:
        result["candidates"][arm] = dict(
            verdict=verdict(rows, arm),
            comparisons={
                rival: summarize(rows, arm, rival)
                for rival in ("best", "repeat", *BRANCHES, "cpu8", "metal", *CANDIDATES)
                if rival != arm
            },
        )
    return result


def prediction(rows, threshold):
    """Offline diagnostic. Price the selected branch with its timed repeat."""

    def choose(r):
        return (
            "fixed256" if r["eligible"] < 256 and r["broad"] >= threshold else "flex8"
        )

    repeat = {v: k for k, v in REPEATS.items()}
    values = [
        dict(twice_ns={**r["twice_ns"], "estimate": r["twice_ns"][repeat[choose(r)]]})
        for r in rows
    ]
    changed = [r for r in rows if choose(r) != r["choice"]]
    return dict(
        agreement=sum(
            r["twice_ns"][choose(r)] == r["twice_ns"][r["best"]] for r in rows
        ),
        changed=len(changed),
        improved=sum(
            r["twice_ns"][repeat[choose(r)]] < r["twice_ns"][repeat[r["choice"]]]
            for r in changed
        ),
        comparisons={
            rival: summarize(values, "estimate", rival) for rival in ("best", *BRANCHES)
        },
    )


def summary(study):
    result = {}
    for name, group in (("main", MAIN), ("transfer", SHIFT)):
        per_session = {
            key: [row for row in v["rows"] if row["batch"] in group]
            for key, v in study["sessions"].items()
        }
        combined = [r for rows in per_session.values() for r in rows]
        result[name] = {key: diagnostics(rows) for key, rows in per_session.items()}
        for session, rows in per_session.items():
            result[name][session]["exploratory"] = {
                str(n): prediction(rows, n) for n in (1024, 768)
            }
        # The pooled means are descriptive. Both sessions must pass separately.
        result[name]["combined"] = diagnostics(combined)
        for arm in CANDIDATES:
            result[name]["combined"]["candidates"][arm].pop("verdict")
            result[name]["combined"]["candidates"][arm]["passed_both"] = all(
                result[name][session]["candidates"][arm]["verdict"]["passed"]
                for session in SESSIONS
            )
    return result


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
    print(json.dumps(summary(data), indent=2, allow_nan=False))
    with args.out.open("x") as f:
        f.write(render(data))


if __name__ == "__main__":
    main()
