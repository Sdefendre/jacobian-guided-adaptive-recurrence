"""Paired follow-ups. Change either training support or the motion feature."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest, key
from scripts.d17.data import training
from scripts.d18.data import panel
from .engine import ARMS, TEMP, Engine
from .fit import ROOT, PARENT, parents, fit, exclude
from .evaluate import EXPECTED, verify, fresh, score, totals, decision


def adjacent(grid, rng):
    """Change only the goal on a bordered grid. Return the two-cell target."""
    x = grid.copy()
    i, j = map(int, np.argwhere(x == 2)[0])
    x[x == 3] = 1
    options = [v for v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if x[v]]
    x[options[rng.integers(len(options))]] = 3
    return x, (x >= 2).astype(np.uint8)


def intervention(rows, seed):
    result = rows.copy()
    rng = np.random.default_rng(seed + 2800)
    for i in rng.choice(2000, 250, replace=False):
        x, y = adjacent(rows[i, 0].reshape(11, 11), rng)
        result[i] = np.stack([x.ravel(), y.ravel()])
    return result


def refit(args, old, engine):
    seen = set() if args.inputs else exclude()
    runs = []
    for prev, parent in zip(old, parents(), strict=True):
        s = prev["seed"]
        before = (
            np.load(args.inputs / f"train_{s}.npy")
            if args.inputs
            else training(s, seen)
        )
        if digest(before) != prev["sha256"]:
            raise ValueError("Original training split changed")
        rows = before if args.window else intervention(before, s)
        if args.cache:
            np.save(args.cache / f"train_{s}", rows)
        run = fit(engine, rows, parent, s, window=args.window)
        print(
            s,
            [(k, a["exact"], a["earliest"]) for k, a in run["arms"].items()],
            flush=True,
        )
        runs.append(run)
    return dict(
        parent=PARENT,
        torch=torch.__version__,
        numpy=np.__version__,
        runs=runs,
        window=args.window,
    )


def read_panels(inputs):
    if not inputs:
        yield from fresh()
        return
    for k in EXPECTED:
        with np.load(inputs / f"{k}.npz") as f:
            yield k, (f["x"], f["y"], f["d"])


def samples(args):
    seen = set()
    first = json.loads((ROOT / "transfer.json").read_bytes())
    for k, (x, y, d) in read_panels(args.inputs):
        if digest(np.stack([x, y], 1)) != first["panels"][k]["digest"]:
            raise ValueError("D2.0 panel drift")
        seen.update(key(g) for g in x)
    if args.window:
        # Exclude the full second test set as well as the first.
        second = json.loads((ROOT / "adjacent-transfer.json").read_bytes())
        for j, (k, n) in enumerate(EXPECTED.items()):
            side, kind = k.split("_")
            if args.previous:
                with np.load(args.previous / f"{k}.npz") as f:
                    x, y = f["x"], f["y"]
                seen.update(key(g) for g in x)
            else:
                x, y, _ = panel(113201 + j, seen, kind, n, int(side))
            if digest(np.stack([x, y], 1)) != second["panels"][k]["digest"]:
                raise ValueError("Second panel drift")
    base = 116201 if args.window else 113201
    info, panels, challenge = {}, {}, {}
    for j, (k, n) in enumerate(EXPECTED.items()):
        side, kind = k.split("_")
        x, y, d = panel(base + j, seen, kind, n, int(side))
        rng = np.random.default_rng(base + 1000 + j)
        pairs = np.stack([np.stack(adjacent(g, rng)) for g in x])
        panels[k] = x, y, d
        challenge[k] = pairs[:, 0], pairs[:, 1], np.ones(n, dtype=np.int32)
        info[k] = dict(
            digest=digest(np.stack([x, y], 1)),
            lengths=d.tolist(),
            adjacent_digest=digest(pairs),
        )
        if args.cache:
            with (args.cache / f"{k}.npz").open("xb") as dest:
                np.savez_compressed(dest, x=x, y=y, d=d, pairs=pairs)
    return info, panels, challenge


def delay_reproduced(panels):
    """The original gate must solve every adjacent case exactly one tick late."""
    reproduced = True
    for name, scores in panels.items():
        row = scores["jgar"]
        n = EXPECTED[name]
        # A late stop takes at least four ticks. If every stop is late,
        # exactly 4n rounds is possible only when all stops are at tick 4.
        all_four = row["late"] == n and row["rounds"] == 4 * n
        expected = digest(np.full(n, 4, dtype="<i4"))
        if (row.get("tick_digest") == expected) != all_four:
            raise ValueError(
                f"Original adjacent tick digest disagrees with scores for {name}"
            )
        if not all_four or row["exact"] != n:
            reproduced = False
    return reproduced


def evaluate(args, old, engine):
    raw = args.fits.read_bytes()
    fits = verify(raw, window=args.window)
    if (
        json.loads(raw).get("original_sha256")
        != hashlib.sha256((ROOT / "fits.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Expected intervention fits from this study")
    info, panels, challenge = samples(args)
    print("Paired panels generated", flush=True)
    results = []
    for i, (original, new, parent) in enumerate(zip(old, fits, parents(), strict=True)):
        r = dict(seed=new["seed"])
        for name, models, grids, temp, window in [
            ("original", original, panels, TEMP, False),
            ("main", new, panels, TEMP, args.window),
            ("original_adjacent", original, challenge, TEMP, False),
            ("adjacent", new, challenge, TEMP, args.window),
            ("warm", new, panels, 0.20, args.window),
        ]:
            rows = {}
            for j, (k, data) in enumerate(grids.items()):
                offset = (i + j) % len(ARMS)
                rows[k] = {
                    a: score(
                        engine,
                        data,
                        parent["route"],
                        models,
                        a,
                        temp,
                        (118201 if args.window else 115201) + 100 * i + j,
                        window=window,
                    )
                    for a in ARMS[offset:] + ARMS[:offset]
                }
            r[name] = rows
            r[name + "_totals"] = totals(rows, "main")
        n = sum(EXPECTED.values())
        reliable = r["adjacent_totals"]["jgar"]["earliest"] == n
        r["decision"] = {
            k: v and reliable for k, v in decision(new, r["main_totals"]).items()
        }
        r["delay_reproduced"] = delay_reproduced(r["original_adjacent"])
        results.append(r)
        print(
            r["seed"],
            r["decision"],
            r["delay_reproduced"],
            r["warm_totals"]["jgar"]["earliest"],
            flush=True,
        )
    return dict(fits_sha256=hashlib.sha256(raw).hexdigest(), panels=info, runs=results)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("fit", "evaluate"))
    p.add_argument(
        "--inputs",
        type=Path,
        help="Optional cache of original D2.0 training or evaluation arrays",
    )
    p.add_argument(
        "--cache", type=Path, help="New directory to store intervention data"
    )
    p.add_argument(
        "--window",
        action="store_true",
        help="Use original training rows and the causal two-tick maximum",
    )
    p.add_argument(
        "--previous", type=Path, help="Optional second test cache for the window study"
    )
    p.add_argument("--fits", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    stem = "window" if args.window else "adjacent"
    args.fits = args.fits or ROOT / f"{stem}-fits.json"
    out = args.out or ROOT / (
        f"{stem}-fits.json" if args.action == "fit" else f"{stem}-transfer.json"
    )
    if out.exists():
        p.error("Use a fresh destination")
    original = (ROOT / "fits.json").read_bytes()
    old = verify(original)
    if args.cache:
        args.cache.mkdir()
    torch.set_num_threads(1)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        engine = Engine(d)
        result = (refit if args.action == "fit" else evaluate)(args, old, engine)
    result.update(
        original_sha256=hashlib.sha256(original).hexdigest(),
        seconds=time.perf_counter() - start,
    )
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
