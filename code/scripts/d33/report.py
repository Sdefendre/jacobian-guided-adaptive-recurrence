"""Offline audit of the saved sessions. Running it never starts a GPU job."""

import argparse
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from collections import defaultdict
from statistics import median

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
    schedule,
    verdict,
)
from .measure import assignments, check_trials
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
        if any(k in b for k in ("failure", "status")):
            raise ValueError("Failed checkpoint")
        if not isfinite(b["load"]) or b["load"] < 0:
            raise ValueError("Invalid block load")
        trials = b["trials"]
        result = check_trials(trials, refs[name], groups, labels[name])
        if result != b["result"]:
            raise ValueError("Changed timing or comparison")
        device, selection, device_twice_ns = {}, {}, {}
        for k, t in trials.items():
            device_twice_ns[k] = int(2 * median(t["device_ns"]))
            device[k] = device_twice_ns[k] / 2e6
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
                device_twice_ns=device_twice_ns,
                calls_ns={k: v["wall_ns"] for k, v in trials.items()},
                selection=selection,
                **result,
            )
        )
    expected_calls = len(SEEDS) * len(MIXES) * len(POLICIES) ** 2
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


def paired(rows, arm, ref, clock="twice_ns"):
    """Equal weight per fit, with a separate win count across small batches."""
    batches = defaultdict(int)
    pairs = []
    for row in rows:
        t = row[clock]
        a, b = t[arm], t[ref]
        pairs.append((a, b))
        batches[row["session"], row["batch"]] += a - b
    if not pairs:
        return None
    left = sum(a for a, b in pairs)
    right = sum(b for a, b in pairs)
    return dict(
        n=len(rows),
        batches=len(batches),
        time=left / len(rows) / 2e6,
        ref=right / len(rows) / 2e6,
        saving=100 * (1 - left / right),
        lower=left < right,
        ten_saved=10 * left <= 9 * right,
        wins=sum(a < b for a, b in pairs),
        batch_wins=sum(v < 0 for v in batches.values()),
        outliers=sum(10 * abs(a - b) > b for a, b in pairs),
    )


def assess(rows, arm):
    result = verdict(rows, arm)
    misses = []
    worst = None
    for r in rows:
        t = r["twice_ns"]
        a, b = t[arm], t[r["best"]]
        overhead = 100 * (a / b - 1)
        worst = overhead if worst is None else max(worst, overhead)
        if not r["within"][arm]:
            misses.append(
                dict(
                    session=r["session"],
                    batch=r["batch"],
                    seed=r["seed"],
                    best=r["best"],
                    arm_gpu=r["quota"][arm],
                    control_gpu=r["quota"][r["best"]],
                    arm_ms=a / 2e6,
                    best_ms=b / 2e6,
                    overhead=overhead,
                    also_repeat=10 * a > 11 * min(t["flexrepeat"], t["fixedrepeat"]),
                )
            )
    return dict(
        **result,
        worst=worst,
        misses=misses,
        vs={k: paired(rows, arm, k) for k in (*BRANCHES, "cpu8", "metal")},
    )


def allocation(rows):
    result = paired(rows, "earlyaxes", "stepaxes")
    if result is not None:
        for arm in CANDIDATES:
            result[arm + "_within"] = sum(r["within"][arm] for r in rows)
        result["passed"] = (
            result["lower"] and result["earlyaxes_within"] >= result["stepaxes_within"]
        )
    return result


def order_test(rows):
    if not rows:
        return None
    results = {}
    for name, a, b in (
        ("original", "fixedaxes", "fixed256"),
        ("repeat", "fixedrepeat", "stablerepeat"),
    ):
        wall = paired(rows, a, b)
        gpu = paired(rows, a, b, "device_twice_ns")
        results[name] = dict(
            wall=wall, gpu=gpu, passed=wall["lower"] and gpu["ten_saved"]
        )
    return dict(passed=all(x["passed"] for x in results.values()), **results)


def split(rows):
    changed = [r for r in rows if r["moved"]["fixedaxes"]]
    same = [r for r in rows if not r["moved"]["fixedaxes"]]
    moved = [r for r in rows if r["quota"]["earlyaxes"] != r["quota"]["stepaxes"]]
    return dict(
        count=len(rows),
        batches=len({(r["session"], r["batch"]) for r in rows}),
        candidates={k: assess(rows, k) for k in CANDIDATES},
        repeats={arm: paired(rows, arm, ref) for arm, ref in REPEATS.items()},
        allocation=dict(
            all=allocation(rows),
            changed=allocation(moved),
            same=allocation(
                [r for r in rows if r["quota"]["earlyaxes"] == r["quota"]["stepaxes"]]
            ),
        ),
        ordering=dict(
            all=order_test(rows), changed=order_test(changed), same=order_test(same)
        ),
    )


def quota_comparison(rows):
    """A separate prediction recorded after session one, before timing two."""
    changed = [r for r in rows if r["quota"]["earlyaxes"] != r["quota"]["stepaxes"]]
    if not changed:
        return None
    result = {}
    for k in ("fixedaxes", "fixedrepeat"):
        part = paired(changed, k, "earlyaxes")
        part["within"] = sum(
            10 * r["twice_ns"][k] <= 11 * r["twice_ns"]["earlyaxes"] for r in changed
        )
        part["per_batch"] = {
            name: paired([r for r in changed if r["batch"] == name], k, "earlyaxes")
            for name in COHORTS["extra"]
            if any(r["batch"] == name for r in changed)
        }
        result[k] = part
    return result


def prediction(study):
    by_session = {
        s: quota_comparison(
            [r for r in study["sessions"][s]["rows"] if r["batch"] in COHORTS["extra"]]
        )
        for s in SESSIONS
    }
    second = by_session["second"]
    return dict(
        sessions=by_session,
        confirmed=bool(second)
        and all(
            p["lower"] and 2 * p["batch_wins"] > p["batches"] for p in second.values()
        ),
        perfect=bool(second)
        and second["fixedaxes"]["within"] == second["fixedaxes"]["n"],
    )


def summary(study):
    stats = {}
    for name, group in COHORTS.items():
        by_session = {
            s: [r for r in study["sessions"][s]["rows"] if r["batch"] in group]
            for s in SESSIONS
        }
        stats[name] = {s: split(rows) for s, rows in by_session.items()}
        pooled = split([r for rows in by_session.values() for r in rows])
        # Pooled counts are descriptive. Only the session decisions can pass.
        for item in (
            *pooled["candidates"].values(),
            *pooled["allocation"].values(),
            *pooled["ordering"].values(),
        ):
            if item is not None:
                item.pop("passed", None)
                for key in ("original", "repeat"):
                    if key in item:
                        item[key].pop("passed")
        stats[name]["pooled"] = pooled
        stats[name]["passed_both"] = {
            k: all(stats[name][s]["candidates"][k]["passed"] for s in SESSIONS)
            for k in CANDIDATES
        }

    def passed(name, test):
        return all(
            (stats[name][s][test]["changed"] or {}).get("passed", False)
            for s in SESSIONS
        )

    stats["decisions"] = dict(
        primary=stats["main"]["passed_both"]["earlyaxes"],
        earlier_step=passed("extra", "allocation"),
        ordering=passed("main", "ordering"),
    )
    stats["supplemental_prediction"] = prediction(study)
    return stats


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    return template.replace(
        "/* DATA */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    args.out.mkdir()
    data = audit()
    stats = summary(data)
    from .tables import tables

    for name, body in (
        ("summary.json", json.dumps(stats, indent=2, allow_nan=False) + "\n"),
        ("results.html", render(data)),
        ("details.md", tables(data)),
    ):
        with (args.out / name).open("x") as f:
            f.write(body)
    print(stats["decisions"])


if __name__ == "__main__":
    main()
