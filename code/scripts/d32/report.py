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
    COHORTS,
    MIXES,
    POLICIES,
    ROOT,
    SEEDS,
    SESSIONS,
    compare,
    schedule,
    verdict,
)
from .measure import assignments, check_trials
from .run import source_hash
from scripts.recordings import matches_source


def validate(session, doc, generated, *, confirmation=False):
    meta = doc["metadata"]
    if confirmation:
        from . import confirm

        if meta["confirmation_source"] != confirm.version():
            raise ValueError("Changed follow-up runner")
        sequence, mixes = confirm.schedule(session), confirm.MIXES
    else:
        sequence, mixes = schedule(session), MIXES
    panels, inputs, batches, labels = generated
    prefix = "confirm-" if confirmation else ""
    if (
        doc["panels"] != panels
        or doc["inputs"] != inputs
        or meta["session"] != session
        or meta["pins"] != PINS
        or not matches_source(ROOT / f"{prefix}{session}.json", doc, source_hash())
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
    for b, (seed, name, order) in zip(doc["blocks"], sequence, strict=True):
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
                session=session,
                load=b["load"],
                quota={k: len(v) for k, v in groups.items()},
                moved=info["moved"],
                eligible=info["eligible"],
                broad=info["broad"],
                device=device,
                calls_ns={k: v["wall_ns"] for k, v in trials.items()},
                selection=selection,
                **result,
            )
        )
    expected_calls = len(SEEDS) * len(mixes) * len(POLICIES) ** 2
    if (calls, predictions) != (expected_calls, expected_calls * 2176):
        raise ValueError("Incomplete recording")
    loads = [r["load"] for r in rows]
    if median(loads) != meta["median_load"]:
        raise ValueError("Wrong median load")
    batches_info = {}
    for name, (groups, _, info, _) in selections.items():
        batches_info[name] = dict(
            eligible=info["eligible"],
            moved=info["moved"],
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


def regenerate(seen=None):
    """Rebuild in order so the second session excludes the entire first."""
    if seen is None:
        _, seen = exclusions()
    for session in SESSIONS:
        yield generate(session, seen)


def read_sessions(inputs, *, confirmation=False):
    prefix = "confirm-" if confirmation else ""
    last = config = None
    for session, generated in zip(SESSIONS, inputs, strict=True):
        doc = json.loads((ROOT / f"{prefix}{session}.json").read_bytes())
        meta = doc["metadata"]
        stamp = datetime.fromisoformat(meta["created"])
        machine = tuple(
            meta[k] for k in ("device", "cores", "python", "os", "numpy", "torch")
        )
        if last is not None and (stamp <= last or machine != config):
            raise ValueError("Changed session order or machine")
        last, config = stamp, machine
        yield session, validate(session, doc, generated, confirmation=confirmation)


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


def paired(rows, arm, ref):
    if not rows:
        return {"count": 0, "batches": 0}
    return dict(
        count=len(rows),
        batches=len({(r["session"], r["batch"]) for r in rows}),
        device={k: mean(r["device"][k] for r in rows) for k in (arm, ref)},
        **summarize(rows, arm, ref),
    )


def diagnostics(rows):
    def winner(r, a, b):
        t = r["twice_ns"]
        return (t[a] > t[b]) - (t[a] < t[b])

    result = dict(
        count=len(rows),
        winner_changes=sum(winner(r, *BRANCHES) != winner(r, *REPEATS) for r in rows),
        repeats={k: variation(rows, k) for k in REPEATS},
        candidates={},
        ordering={},
    )
    for arm in CANDIDATES:
        result["candidates"][arm] = dict(
            verdict=verdict(rows, arm),
            comparisons={
                rival: summarize(rows, arm, rival)
                for rival in (
                    "best",
                    "repeat",
                    *BRANCHES,
                    "fixed256",
                    "cpu8",
                    "metal",
                    *CANDIDATES,
                )
                if rival != arm
            },
        )
    for arm, ref in (("stepaxes", "step8"), ("fixedaxes", "fixed256")):
        result["ordering"][arm] = {
            key: paired(group, arm, ref)
            for key, group in (
                ("all", rows),
                ("changed", [r for r in rows if r["moved"][arm]]),
                ("same", [r for r in rows if not r["moved"][arm]]),
            )
        }
    result["guard"] = {
        name: paired(group, "guard8", "stepaxes")
        for name, group in (
            ("half_forks", [r for r in rows if r["batch"] == "Half forks"]),
            (
                "other_changes",
                [
                    r
                    for r in rows
                    if r["batch"] != "Half forks"
                    and r["quota"]["guard8"] != r["quota"]["stepaxes"]
                ],
            ),
        )
    }
    return result


def load_summary(rows):
    """Observational split at the existing load limit. Retain every pair."""
    result = {}
    for key, high in (("at_most_32", False), ("above_32", True)):
        group = [r for r in rows if (r["load"] > LOAD_LIMIT) == high]
        result[key] = None
        if not group:
            continue

        def moved(r):
            times = r["twice_ns"]
            return any(
                10 * abs(times[k] - times[ref]) > times[ref]
                for k, ref in REPEATS.items()
            )

        result[key] = dict(
            count=len(group),
            batches=len({r["batch"] for r in group}),
            repeat_outliers=sum(moved(r) for r in group),
            policies={
                k: dict(
                    time=mean(r["twice_ns"][k] for r in group) / 2e6,
                    within=sum(r["within"][k] for r in group),
                )
                for k in ("stepaxes", "guard8")
            },
        )
    return result


def summary(study):
    result = {}
    for name, group in COHORTS.items():
        per_session = {
            key: [row for row in v["rows"] if row["batch"] in group]
            for key, v in study["sessions"].items()
        }
        combined = [r for rows in per_session.values() for r in rows]
        result[name] = {key: diagnostics(rows) for key, rows in per_session.items()}
        if name in ("main", "transfer"):
            for session, rows in per_session.items():
                selected = (
                    rows
                    if name == "main"
                    else [r for r in rows if r["batch"] == "Half forks"]
                )
                result[name][session]["exploratory_load"] = load_summary(selected)
        result[name]["combined"] = diagnostics(combined)
        for arm in CANDIDATES:
            candidate = result[name]["combined"]["candidates"][arm]
            candidate.pop("verdict")
            candidate["passed_both"] = all(
                result[name][session]["candidates"][arm]["verdict"]["passed"]
                for session in SESSIONS
            )
    return result


def replication(rows):
    """Keep the follow-up's Step8 comparison separate from the original gate."""
    arm = "stepaxes"
    control = verdict(rows, arm)
    faster = sum(r["twice_ns"][arm] - r["twice_ns"]["step8"] for r in rows) < 0
    return dict(
        beats_step8=faster,
        within=control["within"],
        narrow_pass=faster and control["within"] == len(rows),
        original_pass=control["passed"],
        comparisons={
            k: summarize(rows, arm, k) for k in ("step8", *BRANCHES, "best", "repeat")
        },
        ordering={
            k: paired([r for r in rows if bool(r["moved"][arm]) == moved], arm, "step8")
            for k, moved in (("same", False), ("changed", True))
        },
        misses=[
            dict(
                session=r["session"],
                batch=r["batch"],
                seed=r["seed"],
                control=r["best"],
                overhead=100 * (r["twice_ns"][arm] / r["twice_ns"][r["best"]] - 1),
            )
            for r in rows
            if not r["within"][arm]
        ],
    )


def confirmations(seen):
    from . import confirm

    sessions = {}
    rows = []
    inputs = (confirm.generate(s, seen) for s in SESSIONS)
    for session, report in read_sessions(inputs, confirmation=True):
        current = report["rows"]
        sessions[session] = replication(current)
        rows.extend(current)
    return dict(
        sessions=sessions,
        passed_both=all(s["narrow_pass"] for s in sessions.values()),
        original_passed_both=all(s["original_pass"] for s in sessions.values()),
        pooled=paired(rows, "stepaxes", "step8"),
    )


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    return template.replace(
        "/* DATA */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    parser.add_argument(
        "--confirmation",
        type=Path,
        help="Also replay the fresh S896 and S897 follow-up",
    )
    args = parser.parse_args()
    if args.out.exists() or (
        args.confirmation
        and (args.confirmation.exists() or args.confirmation == args.out)
    ):
        parser.error("Use a fresh destination")
    _, seen = exclusions()
    data = audit(regenerate(seen))
    if args.confirmation:
        check = confirmations(seen)
        with args.confirmation.open("x") as f:
            print(json.dumps(check, indent=2, allow_nan=False), file=f)
    print(json.dumps(summary(data), indent=2, allow_nan=False))
    with args.out.open("x") as f:
        f.write(render(data))


if __name__ == "__main__":
    main()
