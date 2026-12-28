"""Regenerate panels, verify the timing ledger and build a portable report."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.d22.models import PINS, models
from scripts.d23.data import targets
from .calibrate import read_plan
from .data import ROOT, CELLS, request
from .evaluate import (
    CONDITIONS,
    PANELS,
    N_CALLS,
    positions,
    regenerate,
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


def audit():
    plan, sha = read_plan()
    doc = json.loads((ROOT / "results.json").read_bytes())
    manifest, data, _ = regenerate(plan)
    if manifest != doc["panels"]:
        raise ValueError("Held-out inputs changed")
    for cell, block in plan["blocks"].items():
        check_block(block, cell, 110201, block["order"], block["refs"], None)
    refs = {
        name: {cell: targets(request(batch, cell)) for cell in CELLS}
        for name, batch in data.items()
    }
    views = validate(doc, plan, sha, refs, [s for s, _, _ in models()])
    return dict(
        conditions=views,
        table=plan["table"],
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
