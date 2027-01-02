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
    BOUNDARY,
    quality,
    COHORTS,
    MIXES,
    POLICIES,
    ROOT,
    SEEDS,
    SESSIONS,
    schedule,
)
from .measure import assignments, check_trials
from .run import source_hash
from .metrics import describe, decisions, MODES
from scripts.recordings import matches_source


def completion(trial):
    times = trial["finish_ns"]
    return dict(
        cpu=sum(sorted(v[0] for v in times)[5:7]),
        metal=sum(sorted(v[2] for v in times)[5:7]),
        last=sum(cpu > gpu for cpu, _, gpu in times),
    )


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
    if "calibrations" in doc:
        raise ValueError("Unexpected calibration")
    diagnostics = quality(samples, doc["blocks"])
    if diagnostics != meta["quality"]:
        raise ValueError("Changed interruption diagnostics")
    elapsed = 0
    calls = predictions = ticks = columns = 0
    drift = 0
    rows = []
    for b, (seed, name, order) in zip(doc["blocks"], schedule(session), strict=True):
        if name not in selections:
            selections[name] = assignments(batches[name][0][0])
        groups, _, info, _ = selections[name]
        if (
            name in BOUNDARY
            and (info["eligible"], info["broad"] - 128) != BOUNDARY[name]
        ):
            raise ValueError("Changed boundary counts")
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
        result = check_trials(trials, refs[name], groups, labels[name])
        if result != b["result"]:
            raise ValueError("Changed timing or comparison")
        duration = sum(sum(t["wall_ns"]) for t in trials.values())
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
                finish={k: completion(trials[k]) for k in POLICIES[2:]},
                changed=not np.array_equal(groups["floor128"], groups["direct256"]),
                calls_ns={k: v["wall_ns"] for k, v in trials.items()},
                matched={
                    k: bool(
                        np.array_equal(groups[k], groups[best])
                        and info["cpu_order"][k] == info["cpu_order"][best]
                    )
                    for arm, direct, small, flex, fixed in MODES.values()
                    for best in [min((flex, fixed), key=result["twice_ns"].get)]
                    for k in (arm, direct, small)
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


def session_summary(session, data):
    if any(r["session"] != session for r in data["rows"]):
        raise ValueError("Unexpected session")
    return dict(
        **describe(data["rows"]), **{k: v for k, v in data.items() if k != "rows"}
    )


def summary(study):
    parts = {s: session_summary(s, study["sessions"][s]) for s in SESSIONS}
    clean = all(p["quality"]["clean"] for p in parts.values())
    return dict(sessions=parts, decisions=decisions(parts, clean))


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

        inputs = (restore(s, args.cache_root / f"d38-{s}") for s in SESSIONS)
    files = artifacts(audit(inputs))
    for name, body in files.items():
        with (args.out / name).open("x") as f:
            f.write(body)
    print(json.loads(files["summary.json"])["decisions"])


if __name__ == "__main__":
    main()
