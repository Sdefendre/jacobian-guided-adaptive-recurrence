"""Regenerate panels, verify the timing ledger and build a portable report."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from .calibrate import read_plan
from .data import ARCHIVE, ROOT, BUDGETS, CELLS, read_record, request
from .direct import choice, rebuild, sequence
from .evaluate import (
    CONDITIONS,
    PANELS,
    N_CALLS,
    positions,
    schedules,
    summary,
)
from .measure import check_trials
from .router import FIXED, POLICIES


def check_block(row, cell, seed, order, refs, selection, *, archived=False):
    if (
        row["seed"] != seed
        or row["cell"] != cell
        or row["order"] != order
        or row["refs"] != refs
    ):
        raise ValueError("Broken pairing, order or reference")
    rows = row["trials"]
    ms = check_trials(rows, refs, order, selection, archived=archived)
    if ms != row["ms"]:
        raise ValueError("Stale latency")
    # The full-CPU and full-Metal arms provide independent, per-size work checks.
    for tag, sources in (("forward", ("metal", "cpu")), ("reverse", ("cpu", "metal"))):
        for j, source in enumerate(sources):
            if rows[tag]["sides"][j] != rows[source]["sides"][j]:
                raise ValueError("Device work changed")
    if rows["half"]["sides"][0] != rows["cpu"]["sides"][0]:
        raise ValueError("Small CPU batch changed")
    # The disjoint halves cannot exceed the full controls, which also did
    # at least one column of work for each maze in the omitted half.
    half = rows["half"]["sides"][1]
    gpu = half["gpu_columns"]
    cpu = half["columns"] - gpu
    if (
        gpu + half["n"] - half["gpu_cases"] > rows["metal"]["sides"][1]["columns"]
        or cpu + half["gpu_cases"] > rows["cpu"]["sides"][1]["columns"]
    ):
        raise ValueError("Split work exceeds full device controls")
    return ms


def replay_summary(blocks, cost_ns, *, archived):
    """Reproduce the Python 3.11 arithmetic of the two pinned recordings."""
    if not archived:
        return summary(blocks, cost_ns)

    if set(blocks) != set(CELLS):
        raise ValueError("Incomplete cycle")

    # Python 3.12 changed float sum(). Keep this compatibility calculation
    # here because later studies include evaluate.py in their source hashes.
    def ordered_sum(values):
        total = 0.0
        for value in values:
            total += value
        return total

    def subtotal(policy, cells):
        return ordered_sum(blocks[cell]["ms"][policy] for cell in cells)

    totals = {k: subtotal(k, CELLS) for k in POLICIES}
    fee = cost_ns / 1e6 / N_CALLS
    charged = totals["adaptive"] + len(CELLS) * fee
    best = min(FIXED, key=totals.get)
    budget_ms = 0.0
    for budget in BUDGETS:
        cells = [k for k, (_, w) in CELLS.items() if w == budget]
        budget_ms += min(subtotal(k, cells) for k in FIXED)
    eight = [k for k, (_, w) in CELLS.items() if w == 8]
    # The lower bound was accumulated in request order, unlike the policy totals.
    lower = ordered_sum(min(b["ms"][k] for k in FIXED) for b in blocks.values())
    return dict(
        ms=totals,
        fee_ms=fee,
        charged_ms=charged,
        best=best,
        budget_ms=budget_ms,
        lower_ms=lower,
        decisions=dict(
            mixed=charged <= 0.9 * totals[best],
            budget=charged <= 0.9 * budget_ms,
            eight=subtotal("adaptive", eight) + len(eight) * fee
            <= 0.9 * subtotal("cpu", eight),
        ),
    )


def validate(doc, plan, sha, refs, seeds, *, archived=False):
    if doc["calibration_sha256"] != sha or doc["metadata"]["pins"] != PINS:
        raise ValueError("Stale models or calibration")
    views = {c: {name: [] for name in PANELS} for c in CONDITIONS}
    calls = 0
    for row, (i, c) in zip(doc["runs"], schedules(), strict=True):
        jobs = row["background_calls"]
        if (
            row["condition"] != c
            or row["seed"] != seeds[i]
            or set(row["blocks"]) != set(PANELS)
            or set(row["totals"]) != set(PANELS)
            or len(jobs) != (4 if c == "competing" else 0)
            or any(type(n) is not int or n < 2 for n in jobs)
        ):
            raise ValueError("Session or background jobs changed")
        expected = list(positions(i, c, archived=archived))
        # Panel dictionaries are initialized A then B even when B runs first.
        for name in PANELS:
            if list(row["blocks"][name]) != [
                k for panel, k, _ in expected if panel == name
            ]:
                raise ValueError("Cell order changed")
        for name, cell, order in expected:
            b = row["blocks"][name][cell]
            check_block(
                b,
                cell,
                seeds[i],
                order,
                refs[name][cell],
                plan["table"][cell],
                archived=archived,
            )
            calls += len(b["trials"]["adaptive"]["wall_ns"])
        for name in PANELS:
            blocks = row["blocks"][name]
            total = replay_summary(blocks, plan["cost_ns"], archived=archived)
            if total != row["totals"][name]:
                raise ValueError("Inconsistent cost or decision")
            views[c][name].append(
                dict(
                    seed=seeds[i],
                    total=total,
                    cells={k: v["ms"] for k, v in blocks.items()},
                )
            )
    if calls != N_CALLS:
        raise ValueError("Wrong calibration divisor")
    return views


def validate_direct(doc, study_sha, manifest, batch, seeds, *, archived=False):
    if (
        doc["study_sha256"] != study_sha
        or doc["metadata"]["pins"] != PINS
        or doc["panels"] != manifest
    ):
        raise ValueError("Unpaired exploratory record")
    refs = {k: targets(request(batch, k)) for k in CELLS}
    rows = []
    for i, (seed, row) in enumerate(zip(seeds, doc["runs"], strict=True)):
        blocks = row["blocks"]
        rotations = dict(sequence(i))
        if row["seed"] != seed or list(blocks) != list(rotations):
            raise ValueError("Wrong exploratory fit or request order")
        for k, order in rotations.items():
            check_block(
                blocks[k], k, seed, order, refs[k], choice(*CELLS[k]), archived=archived
            )
        total = replay_summary(blocks, 0, archived=archived)
        if total != row["totals"]:
            raise ValueError("Changed exploratory cost or decision")
        rows.append(
            dict(seed=seed, total=total, cells={k: v["ms"] for k, v in blocks.items()})
        )
    return rows


def audit(folder=ROOT):
    plan, sha = read_plan(folder)
    doc, study_sha = read_record(folder, "results")
    direct, direct_sha = read_record(folder, "direct")
    calibration, data, manifest, batch_c = rebuild(plan, doc)
    for cell, block in plan["blocks"].items():
        check_block(
            block,
            cell,
            110201,
            block["order"],
            targets(request(calibration, cell)),
            None,
            archived=sha == ARCHIVE["calibration"],
        )
    refs = {
        name: {cell: targets(request(batch, cell)) for cell in CELLS}
        for name, batch in data.items()
    }
    seeds = [s for s, _, _ in models()]
    archived = study_sha == ARCHIVE["results"]
    views = validate(doc, plan, sha, refs, seeds, archived=archived)
    views["exploratory"] = {
        "C": validate_direct(
            direct,
            study_sha,
            manifest,
            batch_c,
            seeds,
            archived=direct_sha == ARCHIVE["direct"],
        )
    }
    return dict(
        archived=archived,
        conditions=views,
        table=plan["table"],
        directTable={k: choice(*v) for k, v in CELLS.items()},
        cost=plan["cost_ns"] / 1e6,
        generation=plan["generation_ns"] / 1e6,
        calls=N_CALLS,
    )


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    payload = data.copy()
    archived = payload.pop("archived")
    notice = (
        "Archived A/B run. Each workload started with the same policy across fits. "
        "The six rounds balanced positions within each block, but start-order effects "
        "may affect these timings. Set C rotated its starts."
        if archived
        else "Remeasurement. The starting policy rotates across fits for each workload."
    )
    template = template.replace("<!-- SCHEDULE -->", notice)
    return template.replace(
        "/* RECORDS */", json.dumps(payload, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    parser.add_argument(
        "--records",
        type=Path,
        default=ROOT,
        help="Directory of the three study records",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    data = audit(args.records)
    for c, panels in data["conditions"].items():
        for name, rows in panels.items():
            values = [r["total"] for r in rows]
            print(
                c,
                name,
                {
                    k: sum(t["decisions"][k] for t in values)
                    for k in values[0]["decisions"]
                },
            )
            for k in (*POLICIES, "best", "charged_ms", "budget_ms", "lower_ms"):
                if k in POLICIES:
                    v = [t["ms"][k] for t in values]
                elif k == "best":
                    v = [min(t["ms"][f] for f in FIXED) for t in values]
                else:
                    v = [t[k] for t in values]
                print(f"  {k:12} {mean(v):.2f} ± {stdev(v):.2f} ms")
    html = render(data)
    with args.out.open("x") as dest:
        dest.write(html)


if __name__ == "__main__":
    main()
