"""Prospective check of one workload rule on fresh cases after the main study."""

import argparse
from pathlib import Path
from time import monotonic

from scripts.d22.evaluate import save
from scripts.d22.models import models
from .calibrate import read_plan
from .data import ROOT, CELLS, build, generate, prior, read_record
from .evaluate import PANELS, summary
from .measure import checkpoints, environment, measure, order, warmup
from .router import POLICIES, runtime


def choice(counts, workers):
    if workers not in (1, 8):
        raise ValueError("Expected one or eight workers")
    if counts[0] >= counts[1]:
        return "forward"
    return "reverse" if workers == 1 else "half"


class Direct:
    """The live decision uses only the two observed counts and worker budget."""

    def __init__(self, router):
        self.router = router

    def __call__(self, policy, inputs, workers, route, opts):
        if policy == "adaptive":
            policy = choice((len(inputs[0]), len(inputs[1])), workers)
        return self.router(policy, inputs, workers, route, opts)


def rebuild(plan, study, cache=None):
    """Reuse exactly the calibration and main inputs as layout exclusions."""
    seen = prior()
    info, calibration = generate("calibration", seen)
    if info != plan["panels"]:
        raise ValueError("Calibration layouts changed")
    panels, batches = {}, {}
    for name in PANELS:
        info, batches[name] = generate(name, seen)
        panels.update(info)
    if study["panels"] != panels or len(seen) != 3968 + 3 * 2560:
        raise ValueError("Study layouts changed")
    manifest, batch = build("C", 124301, (2048, 512), seen, cache)
    if len(seen) != 3968 + 4 * 2560:
        raise ValueError("Repeated layout")
    return calibration, batches, manifest, batch


def sequence(i):
    cells = list(CELLS)
    shift = i % len(cells)
    for j, k in enumerate(cells[shift:] + cells[:shift]):
        yield k, order(j + 2 * i)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "direct.json")
    parser.add_argument(
        "--records", type=Path, default=ROOT, help="Calibration and A/B directory"
    )
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    folder = checkpoints(args.out, args.cache)
    start = monotonic()
    plan, pin = read_plan(args.records)
    study, study_sha = read_record(args.records, "results")
    if study["calibration_sha256"] != pin:
        raise ValueError("Unpaired study")
    calibration, _, panels, batch = rebuild(plan, study, args.cache)
    print("Fresh set C verified", len(panels), flush=True)
    fits = models()
    runs = []
    with runtime({}) as base:
        meta = environment(base)
        solve = Direct(base)
        warmup(solve, calibration, fits[0], POLICIES)
        for i, fit in enumerate(fits):
            blocks = {}
            for cell, rotations in sequence(i):
                blocks[cell] = measure(
                    solve,
                    batch,
                    fit,
                    cell,
                    rotations,
                    choice(*CELLS[cell]),
                    checkpoint=folder / f"{i}_C_{cell}.json",
                )
            totals = summary(blocks, 0)
            row = dict(seed=fit[0], blocks=blocks, totals=totals)
            if args.cache:
                save(args.cache / f"fit_{fit[0]}.json", row)
            runs.append(row)
            print(
                fit[0],
                totals["best"],
                round(totals["ms"][totals["best"]], 2),
                round(totals["charged_ms"], 2),
                totals["decisions"],
                flush=True,
            )
    meta["seconds"] = monotonic() - start
    save(
        args.out,
        dict(
            metadata=meta,
            study_sha256=study_sha,
            panels=panels,
            runs=runs,
        ),
    )
    print("Saved", args.out, meta["seconds"], flush=True)


if __name__ == "__main__":
    main()
