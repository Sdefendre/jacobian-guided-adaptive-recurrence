"""Independent layout replication with packed and one-owner local kernels."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import platform
import tempfile
import time
import numpy as np

from scripts.d20.engine import Engine as Cold
from scripts.d21.engine import Engine as CPU
from .evaluate import STAY, BACKENDS, bench, decisions, save, totals, trial
from .data import samples
from .metal import Metal, CapacityError
from .models import ROOT, PINS, models


def second(cache=None):
    original = json.loads((ROOT / "transfer.json").read_bytes())
    info, first = samples()
    if info != original["panels"] or original["pins"] != PINS:
        raise ValueError("Earlier panels changed")
    return samples(cache, seed_base=122301, previous=first)


def identical(a, b):
    return all(
        a[n][name][backend][metric] == b[n][name][backend][metric]
        for n in a
        for name in STAY
        for backend in BACKENDS
        for metric in ("mask_digest", "tick_digest")
    )


class Recover:
    """Reject the whole launch on overflow. Time it and the complete retry."""

    def __init__(self, fast, single, events):
        self.fast, self.single, self.events = fast, single, events

    def __call__(self, x, route, **opts):
        try:
            return self.fast(x, route, **opts)
        except CapacityError as exc:
            self.events.append(
                dict(
                    side=x.shape[1],
                    temperature=opts["temp"],
                    mix=opts["mix"],
                    failures=exc.failures,
                    rejected_seconds=exc.seconds,
                )
            )
            marks, ticks, stats, seconds, trace = self.single(x, route, **opts)
            return marks, ticks, stats, seconds + exc.seconds, trace


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--strict", action="store_true", help="Reproduce the original capacity failure"
    )
    p.add_argument("--out", type=Path, default=ROOT / "packed.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output")
    if args.cache:
        args.cache.mkdir()
    start = time.perf_counter()
    fits = models()
    info, batches = second(args.cache)
    runs = []
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        cpu, cold = CPU(folder), Cold(folder)
        cells = max(v[0].size for v in batches.values())
        count = max(len(v[0]) for v in batches.values())
        single = stack.enter_context(Metal(folder, cells, count, compact=True))
        packed = {
            n: stack.enter_context(Metal(folder, x.size, len(x), packed_side=n))
            for n, (x, _, _) in batches.items()
        }
        events = []
        if not args.strict:
            packed = {
                n: Recover(engine, single, events) for n, engine in packed.items()
            }

        def engines(label, n):
            return cpu, cold, single if label == "single" else packed[n]

        labels = ("single", "packed")
        _, route, opts = fits[0]
        for label in labels:
            for n, (x, _, _) in batches.items():
                for name in STAY:
                    for backend in BACKENDS:
                        trial(
                            engines(label, n),
                            x,
                            route,
                            opts[name],
                            name,
                            122800,
                            backend,
                        )
        print("Warmup complete", flush=True)
        warmup = events.copy()
        for i, (seed, route, opts) in enumerate(fits):
            events.clear()
            selected = {k: opts[k] for k in STAY}
            run = dict(seed=seed)
            for label in labels if i % 2 == 0 else labels[::-1]:
                scores = {
                    str(n): bench(engines(label, n), batch, route, selected, i, j)
                    for j, (n, batch) in enumerate(batches.items())
                }
                summary = totals(scores, STAY)
                run[label] = dict(
                    sizes=scores, totals=summary, decision=decisions(summary)
                )
                print(
                    seed,
                    label,
                    run[label]["decision"],
                    [round(summary[k]["metal"]["seconds"] * 1000, 2) for k in STAY],
                    flush=True,
                )
            run["identical"] = identical(run["single"]["sizes"], run["packed"]["sizes"])
            run["fallbacks"] = events.copy()
            runs.append(run)
            if args.cache:
                save(args.cache / f"fit_{seed}.json", run)
        save(
            args.out,
            dict(
                device=single.name,
                os=platform.mac_ver()[0],
                python=platform.python_version(),
                numpy=np.__version__,
                pins=PINS,
                warmup_fallbacks=warmup,
                panels=info,
                runs=runs,
                seconds=time.perf_counter() - start,
            ),
        )


if __name__ == "__main__":
    main()
