"""Time a complete two-batch call, then verify both outputs outside the clock."""

import argparse
import math
import os
from pathlib import Path
import platform
from statistics import median
import time

import numpy as np
import torch

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d22.models import PINS, models
from .data import ROOT, SETS, SHAPES, generate, request, targets
from .dispatch import POLICIES, runtime


def orders(i, name, shape):
    # Each ordered pair is adjacent exactly once over a complete cycle.
    row = (0, 1, 7, 2, 6, 3, 5, 4)
    offset = i + tuple(SETS).index(name) + tuple(SHAPES).index(shape)
    count = 8 if shape in ("primary", "grouped") else 4
    return [[POLICIES[(v + offset + rep) % 8] for v in row] for rep in range(count)]


def schedule():
    for i in range(8):
        sets = list(SETS)
        for name in sets if i % 2 == 0 else sets[::-1]:
            shapes = list(SHAPES)
            start = (i + sets.index(name) * 2) % len(shapes)
            for shape in shapes[start:] + shapes[:start]:
                yield i, name, shape


def decisions(ms, exact):
    def beats(policy, *others):
        return exact and ms[policy] <= 0.9 * min(ms[k] for k in others)

    return dict(
        exact=exact,
        split=beats("split", "cpu", "gpu"),
        overlap=beats("overlap", "cpu", "gpu", "split"),
        vs_two=beats("overlap", "pair", "cpu2"),
        gpu_contribution=beats("overlap8", "cpu", "pair", "cpu2", "cpu8", "gpu"),
        cpu_scaling=beats("cpu8", "cpu", "gpu", "split", "overlap"),
    )


def grade(output, batch):
    records = []
    for result, (_, y, d) in zip(output, batch, strict=True):
        m, t, stats, device = result
        if m.shape != y.shape or t.shape != d.shape or stats.shape != (len(d), 4):
            raise ValueError("Output shape mismatch")
        mask = (m > 0).astype(np.uint8)
        valid = (mask == y).all((1, 2))
        on_time = t == 2 * d + 1
        if stats[:, 1].any() or not np.isfinite(stats).all():
            raise ArithmeticError("Unexpected probe or nonfinite statistics")
        records.append(
            dict(
                mask=digest(mask),
                ticks=digest(t.astype("<i4")),
                n=len(t),
                exact=int((valid & (t > 0)).sum()),
                timely=int((valid & on_time).sum()),
                timeouts=int((t == 0).sum()),
                rounds=int(np.where(t > 0, t, 2 * y.shape[1] ** 2 + 1).sum()),
                columns=int(stats[:, 0].sum()),
                extra_columns=0,
                max_drift=float(stats[:, 3].max()),
                metal=device > 0,
            )
        )
    return records


def correct(scores, refs):
    return all(
        score["exact"] == score["timely"] == ref["n"]
        and score["timeouts"] == 0
        and all(score[k] == v for k, v in ref.items())
        for score, ref in zip(scores, refs, strict=True)
    )


def summarize(rows, refs, order):
    if set(rows) != set(POLICIES):
        raise ValueError("Missing policy")
    ms = {}
    exact = True
    for k in POLICIES:
        row = rows[k]
        sides = row["sides"]
        expected = [k in ("gpu", "split", "overlap", "overlap8"), k == "gpu"]
        if (
            [r["metal"] for r in sides] != expected
            or len(row["wall_ns"]) != len(order)
            or len(row["device_ns"]) != len(order)
            or any(not math.isfinite(t) or t <= 0 for t in row["wall_ns"])
            or any(
                not math.isfinite(t) or (t <= 0 if any(expected) else t != 0)
                for t in row["device_ns"]
            )
            or any(
                r["extra_columns"] != 0
                or r["columns"] <= 0
                or not 0 <= r["max_drift"] <= 0.01
                for r in sides
            )
        ):
            raise ValueError("Invalid trial record")
        ms[k] = median(row["wall_ns"]) / 1e6
        exact = exact and correct(sides, refs)
    return ms, decisions(ms, exact)


def measure(solve, batch, fit, i, name, shape):
    seed, route, opts = fit
    x = tuple(b[0] for b in batch)
    refs = targets(batch)
    order = orders(i, name, shape)
    rows = {k: dict(wall_ns=[], device_ns=[]) for k in POLICIES}
    load = os.getloadavg()[0]
    for rotation in order:
        for policy in rotation:
            row = rows[policy]
            start = time.perf_counter_ns()
            output = solve(policy, x, route, opts["square_stay"])
            elapsed = time.perf_counter_ns() - start
            row["wall_ns"].append(elapsed)
            row["device_ns"].append(round(sum(side.device for side in output) * 1e9))
            observed = grade(output, batch)
            del output
            if row.setdefault("sides", observed) != observed:
                raise ArithmeticError(
                    f"Unstable output for {seed} {name} {shape} {policy}"
                )
    ms, decision = summarize(rows, refs, order)
    return dict(
        seed=seed,
        panel=name,
        shape=shape,
        load=load,
        order=order,
        refs=refs,
        trials=rows,
        ms=ms,
        decision=decision,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results.json")
    p.add_argument(
        "--cache", type=Path, help="Fresh directory for NPZ files and block records"
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh destination")
    if args.cache:
        args.cache.mkdir()
    start = time.perf_counter()
    fits = models()
    metadata = dict(
        os=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        pins=PINS,
        cores=os.cpu_count(),
        load_start=os.getloadavg(),
    )
    panels, batches = generate(args.cache)
    print(
        "Generated two sets",
        max(max(m["lengths"]) for m in panels.values()),
        flush=True,
    )
    results = []
    with runtime() as solve:
        metadata["device"] = solve.gpu[33].name
        _, route, opts = fits[0]
        for shape in SHAPES:
            batch = request(batches["A"], shape)
            x = tuple(b[0] for b in batch)
            refs = targets(batch)
            for policy in POLICIES:
                output = solve(policy, x, route, opts["square_stay"])
                if not correct(grade(output, batch), refs):
                    raise ArithmeticError(f"Warmup failed for {policy} {shape}")
                del output
        print("Warmed", metadata["device"], *POLICIES, flush=True)
        for i, name, shape in schedule():
            result = measure(
                solve, request(batches[name], shape), fits[i], i, name, shape
            )
            results.append(result)
            if args.cache:
                save(args.cache / f"{name}_{i}_{shape}.json", result)
            print(
                len(results),
                result["seed"],
                name,
                shape,
                *[round(result["ms"][k], 2) for k in POLICIES],
                result["decision"]["exact"],
                flush=True,
            )
    metadata.update(load_end=os.getloadavg(), seconds=time.perf_counter() - start)
    save(args.out, dict(metadata=metadata, panels=panels, results=results))
    print("Saved", args.out, metadata["seconds"], flush=True)


if __name__ == "__main__":
    main()
