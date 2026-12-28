"""Score frozen models on new panels. Measure each gate online, including probes."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from scripts.d16.data import digest
from scripts.d18.data import KINDS, panel
from scripts.d19.evaluate import metrics
from .engine import ARMS, TEMP, Engine
from .fit import PARENT, ROOT, SEEDS, parents

SIZES = {21: 64, 31: 64, 101: 128, 201: 32}
EXPECTED = {f"{n}_{kind}": size for n, size in SIZES.items() for kind in KINDS}
MODES = ("main", "warm")
PROBES = {"jgar", "residual_jvp", "lookahead"}


def verify(raw, *, window=False):
    f = json.loads(raw)
    # The original and support-change files predate the window flag.
    if f.get("window", False) is not window:
        raise ValueError(
            "Gate feature mismatch. Use scripts.d20.adjacent evaluate --window "
            "for the two-tick motion gates."
        )
    runs = f["runs"]
    if f["parent"] != PARENT or tuple(r["seed"] for r in runs) != SEEDS:
        raise ValueError("Expected all eight frozen models")
    for r, route in zip(runs, parents(), strict=True):
        if set(r["arms"]) != set(ARMS) or r["parent_seed"] != route["seed"]:
            raise ValueError("Wrong gate or route")
    return runs


def fresh():
    seen = set()
    for i, (k, n) in enumerate(EXPECTED.items()):
        side, kind = k.split("_")
        yield k, panel(111201 + i, seen, kind, n, int(side))


def score(engine, grids, route, r, arm, temp, noise_seed, *, window=False):
    x, y, ds = grids
    start = time.perf_counter()
    marks, ticks, stats, _ = engine(
        x,
        route,
        arm=arm,
        weights=r["arms"][arm]["weights"],
        noise=r["noise"],
        seed=noise_seed,
        temp=temp,
        window=window,
    )
    seconds = time.perf_counter() - start
    row = metrics(y, ds, marks > 0, ticks)
    steps = row["rounds"] - len(x)
    # Track sparse column products as well as full applications. The JVP
    # skips an identically zero tangent, but still incurs a probe call.
    return dict(
        **row,
        steps=steps,
        extra_calls=steps if arm in PROBES else 0,
        forward_columns=int(stats[:, 0].sum()),
        extra_columns=int(stats[:, 1].sum()),
        max_mass_error=float(stats[:, 3].max()),
        max_off_peak=float(stats[:, 2].max()),
        split_cases=int((stats[:, 2] > 1e-6).sum()),
        seconds=seconds,
        tick_digest=digest(ticks.astype("<i4")),
    )


def totals(panels, mode):
    keys = (
        EXPECTED
        if mode == "main"
        else {k: v for k, v in EXPECTED.items() if k.startswith(("21_", "31_"))}
    )
    if panels.keys() != keys.keys() or any(
        set(panels[k]) != set(ARMS) or any(a["n"] != n for a in panels[k].values())
        for k, n in keys.items()
    ):
        raise ValueError("Missing or incomplete panel")
    fields = (
        "n",
        "exact",
        "earliest",
        "early",
        "late",
        "mask",
        "timeouts",
        "rounds",
        "steps",
        "extra_calls",
        "forward_columns",
        "extra_columns",
        "seconds",
        "split_cases",
    )
    return {
        a: {name: sum(v[a][name] for v in panels.values()) for name in fields}
        for a in ARMS
    }


def decision(fit, summary):
    main = summary["jgar"]
    n = sum(EXPECTED.values())
    train = fit["arms"]["jgar"]
    passed = bool(train["earliest"] == 4000 and main["earliest"] == n)
    timing = passed and all(
        10 * (main["earliest"] - summary[a]["earliest"]) >= n
        for a in ("residual_only", "random_probe")
    )
    comparators = [a for a, v in summary.items() if a != "jgar" and v["earliest"] == n]
    faster = (
        passed
        and bool(comparators)
        and all(main["seconds"] <= 0.9 * summary[a]["seconds"] for a in comparators)
    )
    return dict(transfer=passed, timing=timing, efficiency=faster)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "fits.json")
    parser.add_argument("--out", type=Path, default=ROOT / "transfer.json")
    parser.add_argument("--cache", type=Path, help="New directory for panel arrays")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output")
    start = time.perf_counter()
    raw = args.fits.read_bytes()
    fits = verify(raw)
    routes = parents()
    if args.cache:
        args.cache.mkdir()
    panels = dict(fresh())
    info = {}
    for k, (x, y, ds) in panels.items():
        info[k] = dict(digest=digest(np.stack([x, y], 1)), lengths=ds.tolist())
        if args.cache:
            with (args.cache / f"{k}.npz").open("xb") as f:
                np.savez_compressed(f, x=x, y=y, d=ds)
    print("Panels generated", flush=True)
    results = []
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine(folder)
        for i, (fit, parent) in enumerate(zip(fits, routes, strict=True)):
            result = dict(seed=fit["seed"])
            for mode in MODES:
                scores = {}
                for j, (k, data) in enumerate(panels.items()):
                    if mode == "warm" and not k.startswith(("21_", "31_")):
                        continue
                    offset = (i + j) % len(ARMS)
                    order = ARMS[offset:] + ARMS[:offset]
                    seed = 112201 + 100 * i + j
                    scores[k] = {
                        a: score(
                            engine,
                            data,
                            parent["route"],
                            fit,
                            a,
                            TEMP if mode == "main" else 0.2,
                            seed,
                        )
                        for a in order
                    }
                    if mode == "main" and k.endswith("tied"):
                        print(
                            fit["seed"],
                            k,
                            round(time.perf_counter() - start, 2),
                            flush=True,
                        )
                result[mode] = scores
                result[mode + "_totals"] = totals(scores, mode)
            result["decision"] = decision(fit, result["main_totals"])
            results.append(result)
            print(
                result["seed"],
                result["decision"],
                [
                    (
                        result["main_totals"][a]["exact"],
                        result["main_totals"][a]["earliest"],
                    )
                    for a in ARMS
                ],
                flush=True,
            )
    with args.out.open("x") as f:
        json.dump(
            dict(
                fits_sha256=hashlib.sha256(raw).hexdigest(),
                panels=info,
                runs=results,
                seconds=time.perf_counter() - start,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
