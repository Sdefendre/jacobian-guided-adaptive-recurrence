"""Hold the calibrated choices fixed across paired ordinary and contested runs."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier, Event
from time import monotonic

from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d23.data import targets
from .calibrate import read_plan
from .data import ROOT, BUDGETS, CELLS, generate, prior, request
from .measure import checkpoints, environment, measure, order, warmup
from .router import FIXED, POLICIES, runtime

CONDITIONS = ("ordinary", "competing")
PANELS = ("A", "B")
N_FITS = 8
N_CALLS = len(CONDITIONS) * len(PANELS) * N_FITS * len(CELLS) * len(POLICIES)


@contextmanager
def competitors(enabled, cpu, calibration, fit):
    """Bound added work to this context. On any exit stop and join all jobs."""
    if not enabled:
        yield []
        return
    stop = Event()
    ready = Barrier(5, timeout=30)
    counts = [0] * 4
    _, route, opts = fit
    deadline = monotonic() + 180

    def job(index):
        x = calibration[1][0][index * 128 : (index + 1) * 128]
        while not stop.is_set():
            if monotonic() > deadline:
                raise TimeoutError("Background jobs exceeded safety limit")
            cpu(x, route, **opts["square_stay"])
            counts[index] += 1
            if counts[index] == 1:
                ready.wait()

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(job, j) for j in range(4)]
        try:
            ready.wait()
            yield counts
        finally:
            stop.set()
            for future in futures:
                future.result()
        if min(counts) < 2:
            raise RuntimeError("No contention progress")


def schedules():
    for i in range(N_FITS):
        for condition in CONDITIONS[:: 1 if i % 2 == 0 else -1]:
            yield i, condition


def positions(i, condition, *, archived=False):
    c = CONDITIONS.index(condition)
    for panel in PANELS[:: 1 if (i + c) % 2 == 0 else -1]:
        shift = i + 2 * c + 3 * PANELS.index(panel)
        cells = list(CELLS)
        start = shift % len(cells)
        for pos, cell in enumerate(cells[start:] + cells[:start]):
            # shift + pos is the original cell index modulo six. The first
            # study stopped there, repeating one Latin square per cell.
            cell_index = shift + pos
            yield panel, cell, order(cell_index if archived else cell_index + shift)


def summary(blocks, cost_ns):
    if set(blocks) != set(CELLS):
        raise ValueError("Incomplete cycle")

    def subtotal(k, cells):
        return sum(blocks[cell]["ms"][k] for cell in cells)

    total = {k: subtotal(k, CELLS) for k in POLICIES}
    fee = cost_ns / 1e6 / N_CALLS
    charged = total["adaptive"] + len(CELLS) * fee
    best = min(FIXED, key=total.get)
    by_budget = 0.0
    for budget in BUDGETS:
        cells = [k for k, (_, w) in CELLS.items() if w == budget]
        by_budget += min(subtotal(k, cells) for k in FIXED)
    eight = [k for k, (_, w) in CELLS.items() if w == 8]
    lower = sum(min(v["ms"][k] for k in FIXED) for v in blocks.values())
    return dict(
        ms=total,
        fee_ms=fee,
        charged_ms=charged,
        best=best,
        budget_ms=by_budget,
        lower_ms=lower,
        decisions=dict(
            mixed=charged <= 0.9 * total[best],
            budget=charged <= 0.9 * by_budget,
            eight=subtotal("adaptive", eight) + len(eight) * fee
            <= 0.9 * subtotal("cpu", eight),
        ),
    )


def regenerate(plan, cache=None):
    seen = prior()
    info, calibration = generate("calibration", seen)
    if info != plan["panels"]:
        raise ValueError("Calibration panel changed")
    for cell, block in plan["blocks"].items():
        if block["refs"] != targets(request(calibration, cell)):
            raise ValueError("Stale calibration targets")
    manifest, batches = {}, {}
    for panel in PANELS:
        info, batches[panel] = generate(panel, seen, cache)
        manifest.update(info)
    return manifest, batches, calibration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.json")
    parser.add_argument(
        "--records", type=Path, default=ROOT, help="Calibration directory"
    )
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new destination")
    folder = checkpoints(args.out, args.cache)
    start = monotonic()
    plan, sha = read_plan(args.records)
    fits = models()
    if len(fits) != N_FITS:
        raise ValueError("Unexpected fit count")
    panels, batches, calibration = regenerate(plan, args.cache)
    print(
        "New panels verified",
        len(panels),
        max(max(p["lengths"]) for p in panels.values()),
        flush=True,
    )
    runs = []
    with runtime(plan["table"]) as solve:
        meta = environment(solve)
        warmup(solve, calibration, fits[0], POLICIES)
        print("Warmup complete", meta["device"], flush=True)
        for i, condition in schedules():
            scores = {name: {} for name in PANELS}
            with competitors(
                condition == "competing", solve.base.cpu, calibration, fits[0]
            ) as counts:
                for panel, cell, rotations in positions(i, condition):
                    block = measure(
                        solve,
                        batches[panel],
                        fits[i],
                        cell,
                        rotations,
                        plan["table"][cell],
                        checkpoint=folder / f"{i}_{condition}_{panel}_{cell}.json",
                    )
                    scores[panel][cell] = block
            totals = {
                name: summary(blocks, plan["cost_ns"])
                for name, blocks in scores.items()
            }
            runs.append(
                dict(
                    seed=fits[i][0],
                    condition=condition,
                    background_calls=counts,
                    blocks=scores,
                    totals=totals,
                )
            )
            print(
                len(runs),
                fits[i][0],
                condition,
                "elapsed",
                round(monotonic() - start, 1),
                [
                    (
                        k,
                        v["best"],
                        round(v["ms"][v["best"]], 1),
                        round(v["charged_ms"], 1),
                        v["decisions"]["mixed"],
                    )
                    for k, v in totals.items()
                ],
                flush=True,
            )
    meta.update(seconds=monotonic() - start, load_end=os.getloadavg())
    save(
        args.out, dict(metadata=meta, calibration_sha256=sha, panels=panels, runs=runs)
    )
    print("Saved", args.out, meta["seconds"], flush=True)


if __name__ == "__main__":
    main()
