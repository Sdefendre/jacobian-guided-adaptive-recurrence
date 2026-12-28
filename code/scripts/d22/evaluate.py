"""Paired three-pass timing. All predictions are made before grading."""

import argparse
import json
from pathlib import Path
import platform
from statistics import median
import tempfile
import time

import numpy as np

from scripts.d16.data import digest
from scripts.d19.evaluate import metrics
from scripts.d20.engine import Engine as Cold
from scripts.d21.engine import Engine as CPU
from .data import FAMILIES, SIZES, TOTAL, samples
from .models import ROOT, METHODS, PINS, models
from .metal import Metal

TRIALS = 3
BACKENDS = ("cpu", "metal")
STAY = ("square_stay", "cool_stay", "linear_stay")


def compare(a, b):
    ma, ta = a[:2]
    mb, tb = b[:2]
    return dict(
        mask=int(((ma > 0) != (mb > 0)).any((1, 2)).sum()), ticks=int((ta != tb).sum())
    )


def trial(engines, x, r, opts, name, seed, backend):
    cpu, cold, gpu = engines
    if backend == "metal":
        start = time.perf_counter()
        marks, ticks, raw, device, _ = gpu(x, r, seed=seed, **opts)
        elapsed = time.perf_counter() - start
        if not device > 0:
            raise ArithmeticError("Missing Metal device timing")
        stats = np.stack([raw[k] for k in ("columns", "extra", "spread", "drift")], 1)
    else:
        model = dict(opts)
        solver = cpu
        if name == "cool_stay":
            solver = cold
            del model["mix"]
            model["window"] = True
        start = time.perf_counter()
        marks, ticks, stats, _ = solver(x, r, seed=seed, **model)
        elapsed = time.perf_counter() - start
        device = None
    return marks, ticks, stats, elapsed, device


def grade(pred, y, d, arm):
    marks, ticks, stats = pred[:3]
    part = len(y) // len(FAMILIES)
    families = {}
    for j, kind in enumerate(FAMILIES):
        sl = slice(j * part, (j + 1) * part)
        families[kind] = metrics(y[sl], d[sl], marks[sl] > 0, ticks[sl])
    row = metrics(y, d, marks > 0, ticks)
    extra = row["rounds"] - len(d) if arm in ("jgar", "lookahead") else 0
    return dict(
        **row,
        extra_calls=extra,
        columns=int(stats[:, 0].sum()),
        extra_columns=int(stats[:, 1].sum()),
        max_spread=float(stats[:, 2].max()),
        max_drift=float(stats[:, 3].max()),
        mask_digest=digest((marks > 0).astype(np.uint8)),
        tick_digest=digest(ticks.astype("<i4")),
        families=families,
    )


def bench(engines, batch, route, all_opts, i, j):
    x, y, d = batch
    seed = 122801 + 10 * i + j
    names = list(all_opts)
    scores = {k: {} for k in names}
    for rep in range(TRIALS):
        shift = (rep + i + j) % len(names)
        for idx, name in enumerate(names[shift:] + names[:shift]):
            options = all_opts[name]
            item = scores[name]
            outputs = {}
            order = BACKENDS if (idx + i + j) % 2 == 0 else BACKENDS[::-1]
            for backend in order:
                pred = trial(engines, x, route, options, name, seed, backend)
                outputs[backend] = pred
                if rep == 0:
                    row = grade(pred, y, d, options["arm"])
                    row.update(wall=[], device=[])
                    item[backend] = row
                row = item[backend]
                if rep and (
                    digest(pred[1].astype("<i4")) != row["tick_digest"]
                    or digest((pred[0] > 0).astype(np.uint8)) != row["mask_digest"]
                ):
                    raise ArithmeticError(f"Unstable predictions {backend} {name}")
                row["wall"].append(pred[3])
                if backend == "metal":
                    row["device"].append(pred[4])
            if rep == 0:
                item["disagree"] = compare(outputs["cpu"], outputs["metal"])
    return scores


def totals(sizes, methods=METHODS):
    if set(sizes) != {str(k) for k in SIZES}:
        raise ValueError("Missing size")
    out = {}
    for name in methods:
        rows = [v[name] for v in sizes.values()]
        out[name] = dict(
            disagree={k: sum(r["disagree"][k] for r in rows) for k in ("mask", "ticks")}
        )
        for backend in BACKENDS:
            a = [v[name][backend] for v in sizes.values()]
            for n, count in SIZES.items():
                row = sizes[str(n)][name][backend]
                if (
                    row["n"] != len(FAMILIES) * count
                    or len(row["wall"]) != TRIALS
                    or len(row["device"]) != (TRIALS if backend == "metal" else 0)
                    or set(row["families"]) != set(FAMILIES)
                    or any(v["n"] != count for v in row["families"].values())
                ):
                    raise ValueError("Incomplete trial")
                for k in (
                    "n",
                    "exact",
                    "earliest",
                    "timeouts",
                    "rounds",
                    "early",
                    "late",
                    "mask",
                ):
                    if row[k] != sum(v[k] for v in row["families"].values()):
                        raise ValueError("Inconsistent family totals")
            summary = {
                k: sum(v[k] for v in a)
                for k in (
                    "n",
                    "exact",
                    "earliest",
                    "late",
                    "early",
                    "timeouts",
                    "rounds",
                    "columns",
                    "extra_columns",
                    "extra_calls",
                )
            }
            summary["seconds"] = sum(median(v["wall"]) for v in a)
            if backend == "metal":
                summary["gpu_seconds"] = sum(median(v["device"]) for v in a)
            summary["max_drift"] = max(v["max_drift"] for v in a)
            out[name][backend] = summary
    return out


def decisions(summary):
    m = {name: v["metal"] for name, v in summary.items()}
    treatment = m["square_stay"]
    transfer = treatment["earliest"] == TOTAL

    def faster(baseline):
        return (
            transfer
            and treatment["earliest"] >= baseline["earliest"]
            and treatment["seconds"] <= 0.9 * baseline["seconds"]
        )

    base = dict(
        transfer=transfer,
        sharpening=faster(m["cool_stay"]),
        acceleration=faster(summary["square_stay"]["cpu"]),
    )
    if set(summary) == set(STAY[:2]):
        return base
    base["same_temperature"] = faster(m["linear_stay"])
    if set(summary) == set(STAY):
        return base
    j = m["skip_jgar"]

    def wins(name):
        return 10 * (j["earliest"] - m[name]["earliest"]) >= TOTAL

    close = ("skip_lookahead", "skip_stay")
    ties = [m[a] for a in close if m[a]["earliest"] == TOTAL]
    timing = j["earliest"] == TOTAL and wins("skip_residual") and wins("skip_noise")
    distinct = timing and (
        all(wins(a) for a in close)
        or (bool(ties) and all(j["seconds"] <= 0.9 * r["seconds"] for r in ties))
    )
    return dict(**base, distinct=distinct)


def save(path, data):
    with path.open("x") as dest:
        json.dump(data, dest, indent=2, allow_nan=False)
        dest.write("\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--local", action="store_true", help="Stay-only local-memory follow-up"
    )
    p.add_argument(
        "--cache", type=Path, help="New directory for panels and per-fit records"
    )
    args = p.parse_args()
    args.out = args.out or ROOT / ("local.json" if args.local else "transfer.json")
    if args.out.exists():
        p.error("Use a new output")
    if args.cache:
        args.cache.mkdir()
    start = time.perf_counter()
    fits = models()
    info, batches = samples(args.cache)
    if args.local:
        original = json.loads((ROOT / "transfer.json").read_bytes())
        if original["panels"] != info or original["pins"] != PINS:
            raise ValueError("Unpaired study")
        fits = [(s, r, {name: o[name] for name in STAY}) for s, r, o in fits]
    print(
        "Panel max path lengths",
        {k: max(v["lengths"]) for k, v in info.items()},
        flush=True,
    )
    cells = max(v[0].size for v in batches.values())
    count = max(len(v[0]) for v in batches.values())
    runs = []
    with (
        tempfile.TemporaryDirectory() as folder,
        Metal(folder, cells, count, compact=args.local) as gpu,
    ):
        engines = CPU(folder), Cold(folder), gpu
        print("Warming", gpu.name, flush=True)
        _, route, options = fits[0]
        for n, (x, _, _) in batches.items():
            for name, opts in options.items():
                for backend in BACKENDS:
                    trial(engines, x, route, opts, name, 122800, backend)
            print("Ready", n, flush=True)
        for i, (seed, route, opts) in enumerate(fits):
            scores = {}
            for j, (n, batch) in enumerate(batches.items()):
                scores[str(n)] = bench(engines, batch, route, opts, i, j)
                print(
                    seed,
                    n,
                    "elapsed",
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
            summary = totals(scores, opts)
            run = dict(
                seed=seed, sizes=scores, totals=summary, decision=decisions(summary)
            )
            if args.local:
                base = original["runs"][i]
                if base["seed"] != seed:
                    raise ValueError("Model mismatch")
                run["identical"] = all(
                    scores[n][a][backend][key] == base["sizes"][n][a][backend][key]
                    for n in scores
                    for a in STAY
                    for backend in BACKENDS
                    for key in ("mask_digest", "tick_digest")
                )
            print(
                seed,
                run["decision"],
                {k: round(v["metal"]["seconds"] * 1000, 2) for k, v in summary.items()},
                flush=True,
            )
            runs.append(run)
            if args.cache:
                save(args.cache / f"fit_{seed}.json", run)
        save(
            args.out,
            dict(
                device=gpu.name,
                os=platform.mac_ver()[0],
                python=platform.python_version(),
                numpy=np.__version__,
                pins=PINS,
                panels=info,
                runs=runs,
                seconds=time.perf_counter() - start,
            ),
        )


if __name__ == "__main__":
    main()
