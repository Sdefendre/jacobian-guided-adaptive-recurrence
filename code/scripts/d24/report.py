"""Regenerate panels, verify the timing ledger and build a portable report."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from .calibrate import read_plan
from .data import ROOT, CELLS, request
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


def check_block(row, cell, seed, order, refs, selection):
    if (
        row["seed"] != seed
        or row["cell"] != cell
        or row["order"] != order
        or row["refs"] != refs
    ):
        raise ValueError("Broken pairing, order or reference")
    rows = row["trials"]
    ms = check_trials(rows, refs, order, selection)
    if ms != row["ms"]:
        raise ValueError("Stale latency")
    # The full-CPU and full-Metal arms provide independent, per-size work checks.
    for tag, sources in (("forward", ("metal", "cpu")), ("reverse", ("cpu", "metal"))):
        for j, source in enumerate(sources):
            if rows[tag]["sides"][j] != rows[source]["sides"][j]:
                raise ValueError("Device work changed")
    if rows["half"]["sides"][0] != rows["cpu"]["sides"][0]:
        raise ValueError("Small CPU batch changed")
    for trial in rows.values():
        for side in trial["sides"]:
            n, columns = side["gpu_cases"], side["gpu_columns"]
            if (n == 0) != (columns == 0) or (n == side["n"]) != (
                columns == side["columns"]
            ):
                raise ValueError("Wrong device column accounting")
    return ms


def validate(doc, plan, sha, refs, seeds):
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
            or any(n < 2 for n in jobs)
        ):
            raise ValueError("Session or background jobs changed")
        expected = list(positions(i, c))
        # Panel dictionaries are initialized A then B even when B runs first.
        for name in PANELS:
            if list(row["blocks"][name]) != [
                k for panel, k, _ in expected if panel == name
            ]:
                raise ValueError("Cell order changed")
        for name, cell, order in expected:
            b = row["blocks"][name][cell]
            check_block(b, cell, seeds[i], order, refs[name][cell], plan["table"][cell])
            calls += len(b["trials"]["adaptive"]["wall_ns"])
        for name in PANELS:
            blocks = row["blocks"][name]
            total = summary(blocks, plan["cost_ns"])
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


def validate_direct(doc, raw, manifest, batch, seeds):
    if (
        doc["study_sha256"] != sha256(raw).hexdigest()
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
            check_block(blocks[k], k, seed, order, refs[k], choice(*CELLS[k]))
        total = summary(blocks, 0)
        if total != row["totals"]:
            raise ValueError("Changed exploratory cost or decision")
        rows.append(
            dict(seed=seed, total=total, cells={k: v["ms"] for k, v in blocks.items()})
        )
    return rows


def audit():
    plan, sha = read_plan()
    raw = (ROOT / "results.json").read_bytes()
    doc = json.loads(raw)
    calibration, data, manifest, batch_c = rebuild(plan, doc)
    for cell, block in plan["blocks"].items():
        check_block(
            block,
            cell,
            110201,
            block["order"],
            targets(request(calibration, cell)),
            None,
        )
    refs = {
        name: {cell: targets(request(batch, cell)) for cell in CELLS}
        for name, batch in data.items()
    }
    seeds = [s for s, _, _ in models()]
    views = validate(doc, plan, sha, refs, seeds)
    direct = json.loads((ROOT / "direct.json").read_bytes())
    views["exploratory"] = {"C": validate_direct(direct, raw, manifest, batch_c, seeds)}
    return dict(
        conditions=views,
        table=plan["table"],
        directTable={k: choice(*v) for k, v in CELLS.items()},
        cost=plan["cost_ns"] / 1e6,
        generation=plan["generation_ns"] / 1e6,
        calls=N_CALLS,
    )


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    return template.replace(
        "/* RECORDS */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    data = audit()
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
