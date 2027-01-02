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
from scripts.d33.report import paired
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
                finish_ns={
                    k: v["finish_ns"] for k, v in trials.items() if k in POLICIES[2:]
                },
                matched={
                    k: bool(
                        np.array_equal(groups[k], groups[result["best"]])
                        and info["cpu_order"][k] == info["cpu_order"][result["best"]]
                    )
                    for k in CANDIDATES
                },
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


def finish(row, key):
    """A worker finish and synchronous Metal return are both host timestamps."""
    timings = row["finish_ns"][key]
    wall = row["calls_ns"][key]
    return dict(
        cpu_ms=median(c for c, _, _ in timings) / 1e6,
        metal_ms=median(e for _, _, e in timings) / 1e6,
        host_ms=median(e - b for _, b, e in timings) / 1e6,
        cpu_last=sum(c > e for c, _, e in timings),
        metal_last=sum(c < e for c, _, e in timings),
        post_ms=median(
            w - max(c, e) for w, (c, _, e) in zip(wall, timings, strict=True)
        )
        / 1e6,
    )


def within(row, arm, *, repeat=False):
    t = row["twice_ns"]
    controls = ("flexrepeat", "fixedrepeat") if repeat else BRANCHES
    return 10 * t[arm] <= 11 * min(t[k] for k in controls)


def assess(rows, arm):
    repeat = next(k for k, original in REPEATS.items() if arm == original)
    misses = []
    for r in rows:
        if within(r, arm):
            continue
        t, ref = r["twice_ns"], r["best"]
        misses.append(
            dict(
                session=r["session"],
                batch=r["batch"],
                seed=r["seed"],
                best=ref,
                arm_gpu=r["quota"][arm],
                control_gpu=r["quota"][ref],
                arm_ms=t[arm] / 2e6,
                best_ms=t[ref] / 2e6,
                overhead=100 * (t[arm] / t[ref] - 1),
                matched=r["matched"][arm],
                also_repeat=not within(r, arm, repeat=True),
                repeat_missed=not within(r, repeat),
                both_miss_both=not any(
                    within(r, p, repeat=b) for p in (arm, repeat) for b in (False, True)
                ),
                candidate_finish=finish(r, arm),
                control_finish=finish(r, ref),
            )
        )
    return dict(
        **verdict(rows, arm),
        misses=misses,
        worst=max(
            100 * (r["twice_ns"][arm] / r["twice_ns"][r["best"]] - 1) for r in rows
        ),
        matched=sum(r["matched"][arm] for r in rows),
        repeat_inside=sum(within(r, repeat) for r in rows),
        vs={k: paired(rows, arm, k) for k in (*BRANCHES, "cpu8", "metal")},
    )


def compare(rows):
    """Score each pair of calls against its own registered reference."""
    output = {}
    for candidate, reference in (
        ("switch640", "direct256"),
        ("switchrepeat", "directrepeat"),
    ):
        p = paired(rows, candidate, reference)
        if p:
            p.update(
                inside=sum(within(r, candidate) for r in rows),
                ref_inside=sum(within(r, reference) for r in rows),
                passed=p["lower"] and 2 * p["batch_wins"] > p["batches"],
            )
        output[candidate] = p
    return output


def supported(part):
    return all(p is not None and p["passed"] for p in part.values())


def split(rows):
    def changed(r):
        return r["quota"]["switch640"] != r["quota"]["direct256"]

    return dict(
        n=len(rows),
        candidates={k: assess(rows, k) for k in CANDIDATES},
        repeats={k: paired(rows, k, ref) for k, ref in REPEATS.items()},
        changed=compare([r for r in rows if changed(r)]),
        same=compare([r for r in rows if not changed(r)]),
        all=compare(rows),
    )


def boundary(rows):
    return {
        str(q): compare(
            [
                r
                for r in rows
                if r["batch"] in COHORTS["boundary"]
                and r["eligible"] == q
                and r["broad"] == 640
            ]
        )
        for q in (127, 128)
    }


def predictions(rows):
    """Frozen after session one. Test only on the fresh second process."""
    later = ("S576-10", "S639-11")
    ordinary = ("S512", "S512-9")
    parts = {}
    for name in later + ordinary:
        group = [r for r in rows if r["batch"] == name]
        if len(group) != len(SEEDS):
            raise ValueError("Incomplete supplemental batch")
        parts[name] = dict(
            changed=all(
                r["quota"]["switch640"] != r["quota"]["direct256"] for r in group
            ),
            comparisons=compare(group),
        )
    subset = [r for r in rows if r["batch"] in later]
    clocks = {}
    for arm in ("direct256", "directrepeat", "switch640", "switchrepeat"):
        ends = [finish(r, arm) for r in subset]
        cpu = sum(v["cpu_last"] for v in ends)
        metal = sum(v["metal_last"] for v in ends)
        count = sum(len(r["finish_ns"][arm]) for r in subset)
        clocks[arm] = dict(
            cpu=cpu,
            metal=metal,
            n=count,
            predicted=2 * (cpu if arm.startswith("direct") else metal) > count,
        )
    return dict(
        batches=parts,
        clocks=clocks,
        later=all(
            parts[name]["changed"] and supported(parts[name]["comparisons"])
            for name in later
        ),
        ordinary=all(
            p["time"] > p["ref"]
            for name in ordinary
            for p in parts[name]["comparisons"].values()
        ),
        completion=all(c["predicted"] for c in clocks.values()),
    )


def load_diagnostic(study):
    """Post hoc matched fits, independent of the scoring path.

    The Mac slept during fit 110204 of the reversed session. Group the four
    preceding complete fits, include the same fits in session one for context,
    and retain all other observations in both the diagnostic and primary data.
    """
    diagnostics = {}
    for session, results in study["sessions"].items():
        rows = results["rows"]
        groups = {}
        for label, high in (("fits_205_208", True), ("fits_201_204", False)):
            subset = [r for r in rows if (r["seed"] >= 110205) == high]
            loads = [r["load"] for r in subset]
            groups[label] = dict(
                n=len(subset),
                load=[min(loads), median(loads), max(loads)],
                above_32=sum(x > 32 for x in loads),
                main=compare([r for r in subset if r["batch"] in COHORTS["main"]]),
                changed_extra=compare(
                    [
                        r
                        for r in subset
                        if r["batch"] in COHORTS["extra"]
                        and r["quota"]["switch640"] != r["quota"]["direct256"]
                    ]
                ),
                at_640=compare(
                    [
                        r
                        for r in subset
                        if r["batch"] in COHORTS["boundary"] and r["broad"] == 640
                    ]
                ),
            )
        diagnostics[session] = groups
    return diagnostics


def summary(study):
    stats = {}
    for name, group in COHORTS.items():
        parts = {
            s: [r for r in study["sessions"][s]["rows"] if r["batch"] in group]
            for s in SESSIONS
        }
        pooled = split([r for s in SESSIONS for r in parts[s]])
        for a in pooled["candidates"].values():
            a.pop("passed")
        stats[name] = {s: split(rows) for s, rows in parts.items()}
        stats[name]["pooled"] = pooled
        stats[name]["passed_both"] = {
            a: all(stats[name][s]["candidates"][a]["passed"] for s in SESSIONS)
            for a in CANDIDATES
        }
    edge = {s: boundary(study["sessions"][s]["rows"]) for s in SESSIONS}
    stats["at_640"] = edge
    stats["decisions"] = dict(
        primary=stats["main"]["passed_both"]["switch640"],
        crossover=all(supported(stats["extra"][s]["changed"]) for s in SESSIONS),
        boundary=all(supported(p) for s in SESSIONS for p in edge[s].values()),
    )
    stats["supplemental"] = predictions(study["sessions"]["second"]["rows"])
    stats["exploratory_by_fit"] = load_diagnostic(study)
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
