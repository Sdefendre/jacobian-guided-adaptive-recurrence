"""One charged calibration. The test-set generators are never called here."""

import argparse
from pathlib import Path
from time import perf_counter_ns

from scripts.d22.evaluate import save
from scripts.d22.models import models, PINS
from .data import ARCHIVE, ROOT, CELLS, generate, prior, read_record
from .measure import checkpoints, environment, warmup, measure, order, check_trials
from .router import FIXED, runtime


def pick(blocks):
    return {cell: min(FIXED, key=blocks[cell]["ms"].__getitem__) for cell in CELLS}


def read_plan(folder=ROOT):
    doc, sha = read_record(folder, "calibration")
    if doc["metadata"]["pins"] != PINS or set(doc["blocks"]) != set(CELLS):
        raise ValueError("Calibration drift")
    for i, cell in enumerate(CELLS):
        block = doc["blocks"][cell]
        if (
            block["cell"] != cell
            or block["seed"] != 110201
            or block["order"] != order(i, True)
            or check_trials(
                block["trials"],
                block["refs"],
                block["order"],
                archived=sha == ARCHIVE["calibration"],
            )
            != block["ms"]
        ):
            raise ValueError("Invalid calibration block")
    spent = sum(
        sum(v["wall_ns"]) for b in doc["blocks"].values() for v in b["trials"].values()
    )
    if (
        doc["table"] != pick(doc["blocks"])
        or type(doc["cost_ns"]) is not int
        or doc["cost_ns"] < spent
        or type(doc["generation_ns"]) is not int
        or doc["generation_ns"] <= 0
    ):
        raise ValueError("Inconsistent calibration cost or table")
    return doc, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "calibration.json")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    folder = checkpoints(args.out, args.cache)
    fit = models()[0]
    seen = prior()
    start = perf_counter_ns()
    panels, batch = generate("calibration", seen, args.cache)
    generation = perf_counter_ns() - start
    with runtime({}) as solve:
        metadata = environment(solve)
        start = perf_counter_ns()
        warmup(solve, batch, fit, FIXED)
        blocks = {
            cell: measure(
                solve,
                batch,
                fit,
                cell,
                order(i, True),
                checkpoint=folder / (cell + ".json"),
            )
            for i, cell in enumerate(CELLS)
        }
        table = pick(blocks)
        cost = perf_counter_ns() - start
    save(
        args.out,
        dict(
            metadata=metadata,
            panels=panels,
            generation_ns=generation,
            cost_ns=cost,
            table=table,
            blocks=blocks,
        ),
    )
    print("Calibration seconds", cost / 1e9, "generation", generation / 1e9)
    for cell, b in blocks.items():
        print(cell, table[cell], {k: round(t, 2) for k, t in b["ms"].items()})


if __name__ == "__main__":
    main()
