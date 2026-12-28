"""Frozen gate evaluation. The deadline diagnostic never feeds a gate."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.d16.data import digest, key
from scripts.d18.data import panel
from scripts.d19.evaluate import metrics
from scripts.d20.adjacent import adjacent
from scripts.d20.evaluate import EXPECTED, PROBES
from scripts.d20.engine import ARMS
from scripts.d20.fit import parents, SEEDS, PARENT
from .engine import Engine, MIX, METHODS, TEMP
from .fit import PREVIOUS, ROOT, SPLITS

PRIOR = [
    ("", 111201, "d20-data"),
    ("adjacent-", 113201, "d20-adj-data"),
    ("window-", 116201, "d20-window-data"),
]
ORDINARY = sum(EXPECTED.values())
GROUPS = ("main", "adjacent", "warm", "strip")
# Zero-based indices in the frozen panel. Sampling includes the previous goal
# when it is already a neighbor. Redrawing would change subsequent RNG draws.
UNCHANGED_GOALS = {"21_dfs": [2, 42], "101_prim": [55]}


def verify(raw):
    f = json.loads(raw)
    if (f["parent"], f["splits"], f["temp"]) != (PARENT, SPLITS, TEMP):
        raise ValueError("Incompatible route or protocol")
    original = (PREVIOUS / "fits.json").read_bytes()
    if hashlib.sha256(original).hexdigest() != SPLITS:
        raise ValueError("Original training digests changed")
    for s, r, base in zip(SEEDS, f["runs"], json.loads(original)["runs"], strict=True):
        if (
            r["seed"] != s
            or r["parent_seed"] != base["parent_seed"]
            or r["sha256"] != base["sha256"]
            or set(r["models"]) != set(MIX)
        ):
            raise ValueError("Unpaired split")
        for name, b in MIX.items():
            m = r["models"][name]
            if m["mix"] != b or set(m["arms"]) != set(ARMS):
                raise ValueError("Wrong dynamics or gates")
    return f["runs"]


def excluded(prior):
    seen = set()
    for prefix, seed, folder in PRIOR:
        old = json.loads((PREVIOUS / (prefix + "transfer.json")).read_bytes())
        for j, (k, count) in enumerate(EXPECTED.items()):
            side, kind = k.split("_")
            if prior:
                with np.load(prior / folder / (k + ".npz")) as a:
                    x, y = a["x"], a["y"]
                seen.update(key(g) for g in x)
            else:
                x, y, _ = panel(seed + j, seen, kind, count, int(side))
            if digest(np.stack([x, y], 1)) != old["panels"][k]["digest"]:
                raise ValueError("Changed prior layouts")
    if len(seen) != len(PRIOR) * ORDINARY:
        raise ValueError("Repeated prior layout")
    return seen


def strip():
    x = np.zeros((1, 2051, 4), np.uint8)
    x[:, 1:-1, 1:3] = 1
    x[0, 1, 2] = 2
    x[0, -2, 1] = 3
    y = np.zeros_like(x)
    y[0, 1:-1, 2] = 1
    y[0, -2, 1] = 1
    return x, y, np.array([2049], np.int32)


def adjacent_pairs(x, rng):
    pairs = np.array([adjacent(g, rng) for g in x])
    unchanged = np.flatnonzero((pairs[:, 0] == x).all(axis=(1, 2)))
    return pairs, unchanged.tolist()


def panels(prior, cache):
    seen = excluded(prior)
    info, normal, challenge, warm = {}, {}, {}, {}
    for j, (k, n) in enumerate(EXPECTED.items()):
        side, kind = k.split("_")
        x, y, d = panel(121201 + j, seen, kind, n, int(side))
        rng = np.random.default_rng(122201 + j)
        pairs, unchanged = adjacent_pairs(x, rng)
        if unchanged != UNCHANGED_GOALS.get(k, []):
            raise ValueError(f"Changed adjacent-goal overlap for {k}")
        info[k] = dict(
            digest=digest(np.stack([x, y], 1)),
            lengths=d.tolist(),
            adjacent_digest=digest(pairs),
        )
        if cache:
            with (cache / (k + ".npz")).open("xb") as out:
                np.savez_compressed(out, x=x, y=y, d=d, pairs=pairs)
        normal[k] = x, y, d
        challenge[k] = pairs[:, 0], pairs[:, 1], np.ones(n, np.int32)
        if int(side) <= 31:
            warm[k] = normal[k]
    return info, dict(
        main=normal, adjacent=challenge, warm=warm, strip={"strip": strip()}
    )


def distances(d, shape):
    """Validate before casting, then widen before computing 2*d + 1."""
    n, rows, cols = shape
    d = np.asarray(d)
    if (
        d.shape != (n,)
        or not np.issubdtype(d.dtype, np.integer)
        or (d < 1).any()
        or (d >= (rows - 2) * (cols - 2)).any()
    ):
        raise ValueError("Invalid path distances")
    return d.astype(np.int64, copy=False)


def score(engine, grid, route, model, arm, temp, seed):
    x, y, d = grid
    d = distances(d, x.shape)
    options = {}
    if arm == "deadline":
        options["deadlines"] = 2 * d + 1
    if arm in ARMS:
        options.update(weights=model["arms"][arm]["weights"], noise=model["noise"])
    begin = time.perf_counter()
    marks, ticks, stats, _ = engine(
        x, route, model["mix"], arm=arm, temp=temp, seed=seed, **options
    )
    seconds = time.perf_counter() - begin
    row = metrics(y, d, marks > 0, ticks)
    # The prior metrics helper assumes square grids for timeouts.
    row["rounds"] = int(
        np.where(ticks > 0, ticks, 2 * x.shape[1] * x.shape[2] + 1).sum()
    )
    steps = row["rounds"] - len(x)
    return dict(
        **row,
        extra_calls=steps if arm in PROBES else 0,
        forward_columns=int(stats[:, 0].sum()),
        extra_columns=int(stats[:, 1].sum()),
        max_mass_error=float(stats[:, 3].max()),
        max_off_peak=float(stats[:, 2].max()),
        seconds=seconds,
        tick_digest=digest(ticks.astype("<i4")),
    )


def totals(group, rows):
    if group not in GROUPS:
        raise ValueError("Unknown test group")
    expected = EXPECTED
    if group == "warm":
        expected = {k: n for k, n in EXPECTED.items() if k.startswith(("21_", "31_"))}
    if group == "strip":
        expected = {"strip": 1}
    if rows.keys() != expected.keys() or any(
        v.keys() != set(METHODS) or any(item["n"] != expected[k] for item in v.values())
        for k, v in rows.items()
    ):
        raise ValueError("Incomplete evaluation")
    return {
        a: {
            k: (max if k.startswith("max_") else sum)(
                row[a][k] for row in rows.values()
            )
            for k in next(iter(rows.values()))[a]
            if k != "tick_digest"
        }
        for a in METHODS
    }


def decision(fit, sums):
    skip = sums["skip"]
    stable = all(
        skip[g]["deadline"]["exact"] == n for g, n in (("main", ORDINARY), ("strip", 1))
    )
    stable &= sums["linear"]["strip"]["deadline"]["exact"] == 0
    main = skip["main"]
    gate = main["jgar"]
    timely = fit["models"]["skip"]["arms"]["jgar"]["earliest"] == 4000 and all(
        skip[g]["jgar"]["earliest"] == n
        for g, n in (("main", ORDINARY), ("adjacent", ORDINARY), ("strip", 1))
    )

    def beats(a):
        return 10 * (gate["earliest"] - main[a]["earliest"]) >= ORDINARY

    timing = timely and all(beats(a) for a in ("residual_only", "random_probe"))
    accuracy = all(
        beats(a)
        for a in ("residual_only", "random_probe", "lookahead", "stay", "fixed")
    )
    ties = [
        v
        for a, v in main.items()
        if a not in ("jgar", "deadline") and v["earliest"] == ORDINARY
    ]
    faster = bool(ties) and all(gate["seconds"] <= 0.9 * v["seconds"] for v in ties)
    return dict(
        stability=stable, timing=timing, distinct=timing and (accuracy or faster)
    )


def evaluate(engine, fit, parent, groups, i):
    raw, summary = {}, {}
    for name, model in fit["models"].items():
        raw[name], summary[name] = {}, {}
        for group, grids in groups.items():
            rows = {}
            for j, (k, grid) in enumerate(grids.items()):
                offset = (i + j) % len(METHODS)
                rows[k] = {
                    a: score(
                        engine,
                        grid,
                        parent["route"],
                        model,
                        a,
                        0.4 if group == "warm" else TEMP,
                        123201 + 100 * i + j,
                    )
                    for a in METHODS[offset:] + METHODS[:offset]
                }
            raw[name][group] = rows
            summary[name][group] = totals(group, rows)
        print(
            fit["seed"],
            name,
            [summary[name]["main"][a]["earliest"] for a in METHODS],
            [summary[name]["strip"][a]["earliest"] for a in METHODS],
            flush=True,
        )
    return dict(
        seed=fit["seed"], scores=raw, totals=summary, decision=decision(fit, summary)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--prior", type=Path, help="Root containing all three D2.0 layout caches"
    )
    p.add_argument(
        "--cache", type=Path, help="New directory to save the generated panels"
    )
    p.add_argument("--fits", type=Path, default=ROOT / "fits.json")
    p.add_argument("--out", type=Path, default=ROOT / "transfer.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh output")
    raw = args.fits.read_bytes()
    fits = verify(raw)
    start = time.perf_counter()
    if args.cache:
        args.cache.mkdir()
    info, groups = panels(args.prior, args.cache)
    print("Generated new panels", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine(folder)
        runs = [
            evaluate(engine, f, r, groups, i)
            for i, (f, r) in enumerate(zip(fits, parents(), strict=True))
        ]
    with args.out.open("x") as out:
        json.dump(
            dict(
                fits_sha256=hashlib.sha256(raw).hexdigest(),
                panels=info,
                runs=runs,
                seconds=time.perf_counter() - start,
            ),
            out,
            indent=2,
            allow_nan=False,
        )
        out.write("\n")


if __name__ == "__main__":
    main()
