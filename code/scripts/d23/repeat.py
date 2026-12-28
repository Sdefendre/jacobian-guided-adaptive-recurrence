"""Retest the two primary workloads once in reverse block order, with fresh pools."""

import argparse
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from scripts.d22.evaluate import save
from scripts.d22.models import PINS, models
from .data import ROOT, SETS, generate, request, targets
from .dispatch import POLICIES, runtime
from .evaluate import correct, grade, measure, schedule
from .validation import verify_block


def original():
    doc = json.loads((ROOT / "results.json").read_bytes())
    if doc["metadata"]["pins"] != PINS:
        raise ValueError("Unpaired weights")
    return doc


def blocks():
    return [(i, n, s) for i, n, s in schedule() if s == "primary"][::-1]


def verify_repeat(doc, base):
    if (
        doc["metadata"]["pins"] != base["metadata"]["pins"]
        or doc["panels"] != base["panels"]
    ):
        raise ValueError("Unpaired retest inputs")
    paired = {name: [] for name in SETS}
    prior = [r for r in base["results"] if r["shape"] == "primary"][::-1]
    for new, old, (i, name, shape) in zip(doc["results"], prior, blocks(), strict=True):
        paired[name].append(verify_block(new, old["seed"], i, name, shape, old["refs"]))
        if any(
            new["trials"][k]["sides"] != old["trials"][k]["sides"] for k in POLICIES
        ):
            raise ValueError("Predictions or work differ across sessions")
    return paired


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "repeat.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output")
    start = time.perf_counter()
    base = original()
    fits = models()
    panels, batches = generate()
    if panels != base["panels"]:
        raise ValueError("Regenerated cases differ")
    cases = {n: request(batches[n], "primary") for n in SETS}
    rows = []
    with runtime() as solve:
        metadata = dict(
            device=solve.gpu[33].name,
            os=platform.mac_ver()[0],
            cores=os.cpu_count(),
            python=platform.python_version(),
            numpy=np.__version__,
            torch=str(torch.__version__),
            pins=PINS,
            load_start=os.getloadavg(),
        )
        _, route, opts = fits[0]
        batch = cases["A"]
        x = tuple(g[0] for g in batch)
        refs = targets(batch)
        for policy in POLICIES:
            answer = solve(policy, x, route, opts["square_stay"])
            if not correct(grade(answer, batch), refs):
                raise ArithmeticError(f"Warmup failed for {policy}")
            del answer
        for i, name, shape in blocks():
            row = measure(solve, cases[name], fits[i], i, name, shape)
            rows.append(row)
            print(row["seed"], name, row["decision"], flush=True)
    metadata.update(load_end=os.getloadavg(), seconds=time.perf_counter() - start)
    doc = dict(metadata=metadata, panels=panels, results=rows)
    save(args.out, doc)
    verify_repeat(doc, base)
    print("Verified retest", args.out, flush=True)


if __name__ == "__main__":
    main()
