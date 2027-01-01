"""Offline audit of the saved sessions. Running it never starts a GPU job."""

import argparse
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from scripts.d25.design import LOAD_LIMIT
from .data import ARCHIVE, exclusions, generate
from .design import (
    BRANCHES,
    COUNT,
    disputed,
    quality,
    CANDIDATES,
    COHORTS,
    MIXES,
    POLICIES,
    ROOT,
    SEEDS,
    SESSIONS,
    schedule,
    verdict,
)
from .measure import assignments, check_trials, check_calibration
from .run import source_hash
from scripts.recordings import matches_source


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
    selections = {}
    calibrations = doc["calibrations"]
    if set(calibrations) != set(map(str, SEEDS)):
        raise ValueError("Unexpected calibration fits")
    expenses = []
    for seed in SEEDS:
        rec = calibrations[str(seed)]
        key = f"cal-{seed}"
        check_calibration(rec, session, seed, batches[key], labels[key])
        expenses.append(
            dict(
                seed=seed,
                **rec["decision"],
                price_ns=rec["price_ns"],
                decision_ns=rec["decision_ns"],
                calls=[
                    {k: c[k] for k in ("arm", "wall_ns", "finish_ns")}
                    for c in rec["calls"]
                ],
            )
        )
    diagnostics = quality(samples, doc["blocks"])
    if diagnostics != meta["quality"]:
        raise ValueError("Changed interruption diagnostics")
    elapsed = 0
    calls = predictions = ticks = columns = 0
    drift = 0
    rows = []
    for b, (seed, name, order) in zip(doc["blocks"], schedule(session), strict=True):
        rec = calibrations[str(seed)]
        choice = rec["decision"]["choice"]
        cache = (name, choice)
        if cache not in selections:
            selections[cache] = assignments(batches[name][0][0], choice)
        groups, _, info, _ = selections[cache]
        if (b["seed"], b["batch"], b["order"], b["scores"], b["refs"]) != (
            seed,
            name,
            order,
            info,
            refs[name],
        ):
            raise ValueError("Changed schedule, reference or wall counts")
        if any(k in b for k in ("failure", "status")):
            raise ValueError("Failed checkpoint")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Invalid block load")
        trials = b["trials"]
        result = check_trials(trials, refs[name], groups, labels[name], rec["price_ns"])
        if result != b["result"]:
            raise ValueError("Changed timing or comparison")
        duration = sum(sum(t["wall_ns"]) for t in trials.values())
        if not len(rows) % len(MIXES):
            duration += rec["price_ns"]
        if (
            any(type(b[k]) is not int for k in ("elapsed_ns", "elapsed_wall_ns"))
            or b["elapsed_ns"] - elapsed < duration
        ):
            raise ValueError("Invalid block interval")
        elapsed = b["elapsed_ns"]
        for k, t in trials.items():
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
                session=session,
                load=b["load"],
                quota={k: len(v) for k, v in groups.items()},
                eligible=info["eligible"],
                broad=info["broad"],
                price_ns=rec["price_ns"],
                choice=choice,
                disputed=disputed(info["eligible"], info["broad"]),
                changed=not np.array_equal(groups["calibrated"], groups["direct256"]),
                calls_ns={k: v["wall_ns"] for k, v in trials.items()},
                finish_ns={
                    k: v["finish_ns"]
                    for k, v in trials.items()
                    if k in ("calibrated", "direct256", "fixed128", "fixedaxes")
                },
                matched={
                    k: bool(
                        np.array_equal(groups[k], groups[result["best"]])
                        and info["cpu_order"][k] == info["cpu_order"][result["best"]]
                    )
                    for k in CANDIDATES
                },
                **result,
            )
        )
    expected_calls = len(SEEDS) * len(MIXES) * len(POLICIES) ** 2
    if (calls, predictions) != (expected_calls, expected_calls * 2176):
        raise ValueError("Incomplete recording")
    loads = [r["load"] for r in rows]
    if median(loads) != meta["median_load"]:
        raise ValueError("Wrong median load")
    return dict(
        rows=rows,
        quality=diagnostics,
        calibrations=expenses,
        calibration_calls=sum(len(r["calls"]) for r in expenses),
        calibration_predictions=sum(
            side["timely"]
            for c in calibrations.values()
            for r in c["calls"]
            for side in r["sides"]
        ),
        load=median(loads),
        minimum=min(loads),
        maximum=max(loads),
        calls=calls,
        predictions=predictions,
        ticks=ticks,
        columns=columns,
        drift=drift,
    )


def regenerate(seen=None):
    """Rebuild in order so the second session excludes the entire first."""
    if seen is None:
        _, seen = exclusions()
    for session in SESSIONS:
        yield generate(session, seen)


def read_sessions(inputs):
    last = config = None
    for session, generated in zip(SESSIONS, inputs, strict=True):
        doc = json.loads((ROOT / f"{session}.json").read_bytes())
        meta = doc["metadata"]
        stamp = datetime.fromisoformat(meta["created"])
        machine = tuple(
            meta[k] for k in ("device", "cores", "python", "os", "numpy", "torch")
        )
        if last is not None and (stamp <= last or machine != config):
            raise ValueError("Changed session order or machine")
        last, config = stamp, machine
        yield session, validate(session, doc, generated)


def audit(inputs=None):
    if tuple(f[0] for f in models()) != SEEDS:
        raise ValueError("Unexpected fits")
    sessions = dict(read_sessions(regenerate() if inputs is None else inputs))
    return dict(
        sessions=sessions,
        policies=POLICIES,
        **COHORTS,
        mixes=MIXES,
        fits=SEEDS,
    )


SCALE = 2 * COUNT * 1e6
MODES = {
    "original": ("calibrated", "direct256", "fixed128", "fixedaxes", "flex8"),
    "repeat": (
        "calrepeat",
        "directrepeat",
        "fixed128repeat",
        "fixedrepeat",
        "flexrepeat",
    ),
}


def recover(rows, arm, control):
    """Smallest integer requests per fit covering cost on this workload."""
    gain = sum(r["twice_ns"][control] - r["twice_ns"][arm] for r in rows)
    charge = 2 * sum(r["price_ns"] for r in rows)
    return (charge + gain - 1) // gain if gain > 0 else None


def compare(rows, mode):
    arm, control, low, high, flex = MODES[mode]

    def delta(r):
        return r["units"][control] - r["units"][arm]

    winners = [
        128
        if r["units"][low] < r["units"][high]
        else 256
        if r["units"][high] < r["units"][low]
        else 0
        for r in rows
    ]
    picks = sum(r["choice"] == winner for r, winner in zip(rows, winners, strict=True))
    batches = {r["batch"] for r in rows}
    wins = sum(
        sum(delta(r) for r in rows if r["batch"] == name) > 0 for name in batches
    )
    gain = sum(map(delta, rows))
    baseline = sum(r["units"][control] for r in rows)
    raw = sum((r["twice_ns"][control] - r["twice_ns"][arm]) * COUNT for r in rows)
    return dict(
        n=len(rows),
        batches=len(batches),
        wins=wins,
        pair_wins=sum(delta(r) > 0 for r in rows),
        charged_pct=100 * gain / baseline if rows else None,
        raw_pct=100 * raw / baseline if rows else None,
        recover_requests=recover(rows, arm, control),
        picks=picks,
        always128=winners.count(128),
        always256=winners.count(256),
        ties=winners.count(0),
        predicted=picks > max(winners.count(128), winners.count(256)),
        paid=gain > 0 and 2 * wins > len(batches),
        within=sum(
            10 * r["units"][arm] <= 11 * min(r["units"][flex], r["units"][high])
            for r in rows
        ),
        direct_within=sum(
            10 * r["units"][control] <= 11 * min(r["units"][flex], r["units"][high])
            for r in rows
        ),
    )


def split(rows):
    modes = {mode: compare(rows, mode) for mode in MODES}
    if not rows:
        return modes
    times = {k: sum(r["units"][k] for r in rows) / len(rows) / SCALE for k in POLICIES}
    return dict(
        **modes,
        n=len(rows),
        changed=sum(r["changed"] for r in rows),
        choose256=sum(r["choice"] == 256 for r in rows),
        charged_ms=times,
        raw_ms={
            k: sum(r["twice_ns"][k] for r in rows) / (2e6 * len(rows)) for k in POLICIES
        },
        candidates={arm: verdict(rows, arm) for arm in CANDIDATES},
        savings_pct={
            arm: {k: 100 * (1 - times[arm] / times[k]) for k in BRANCHES}
            for arm in CANDIDATES
        },
    )


def describe(data):
    rows = data["rows"]
    groups = {
        k: [r for r in rows if r["batch"] in names] for k, names in COHORTS.items()
    }
    scopes = {
        "controlled": [
            r for r in groups["boundary"] if r["disputed"] and r["broad"] == 640
        ],
        "crossover": [r for r in groups["extra"] if r["disputed"]],
    }
    for name, part in groups.items():
        scopes[name + " unchanged"] = [r for r in part if not r["changed"]]
        scopes[name + " outside"] = [r for r in part if not r["disputed"]]
    fits = []
    for c in data["calibrations"]:
        subset = [r for r in rows if r["seed"] == c["seed"]]
        fits.append(
            dict(
                **{k: v for k, v in c.items() if k != "calls"},
                recover_requests=recover(subset, "calibrated", "direct256"),
                repeat_recover_requests=recover(subset, "calrepeat", "directrepeat"),
            )
        )
    return dict(
        **{k: v for k, v in data.items() if k not in ("rows", "calibrations")},
        fits=fits,
        choose256=sum(c["choice"] == 256 for c in fits),
        all_batches=split(rows),
        groups={k: split(part) for k, part in {**groups, **scopes}.items()},
        batches={
            name: split([r for r in rows if r["batch"] == name]) for name in MIXES
        },
    )


def summary(study):
    sessions = {k: describe(study["sessions"][k]) for k in SESSIONS}
    clean = all(s["quality"]["clean"] for s in sessions.values())
    arithmetic = {
        arm: all(
            s["groups"]["main"]["candidates"][arm]["passed"] for s in sessions.values()
        )
        for arm in CANDIDATES
    }
    for group in ("controlled", "crossover"):
        for decision in ("predicted", "paid"):
            arithmetic[f"{group}_{decision}"] = all(
                s["groups"][group][m][decision]
                for s in sessions.values()
                for m in MODES
            )
    decisions = dict(
        clean=clean,
        primary=clean and arithmetic["calibrated"],
        prediction=clean
        and all(arithmetic[k + "_predicted"] for k in ("controlled", "crossover")),
        payoff=clean
        and all(arithmetic[k + "_paid"] for k in ("controlled", "crossover")),
    )
    return dict(decisions=decisions, arithmetic=arithmetic, sessions=sessions)


def artifacts(study):
    from .tables import tables

    stats = summary(study)
    template = Path(__file__).with_name("results.template.html").read_text()
    html = template.replace(
        "/* DATA */",
        json.dumps(
            dict(study=study, decisions=stats["decisions"]),
            allow_nan=False,
            separators=(",", ":"),
        ),
    )
    return {
        "summary.json": json.dumps(stats, indent=2, allow_nan=False) + "\n",
        "results.html": html,
        "details.md": tables(study, stats),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--cache-root",
        type=Path,
        help="Inspect saved panels instead of regenerating from seeds",
    )
    args = parser.parse_args()
    args.out.mkdir()
    inputs = None
    if args.cache_root:
        from .cached import restore

        inputs = (restore(s, args.cache_root / f"d36-{s}") for s in SESSIONS)
    files = artifacts(audit(inputs))
    for name, body in files.items():
        with (args.out / name).open("x") as f:
            f.write(body)
    print(json.loads(files["summary.json"])["decisions"])


if __name__ == "__main__":
    main()
