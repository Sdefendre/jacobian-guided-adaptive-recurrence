"""Locked cross-scale transfer and exhaustive tiny-grid challenges."""

import argparse
import ctypes
import hashlib
import itertools
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from .data import BASE, SEEDS, dataset, digest, distances
from .stop import random_times

NAMES = ("state", "residual_only", "random_probe", "convergence", "fixed404")
CAP = 3 * 101**2 + 4


class Simulator:
    def __init__(self, d):
        lib = Path(d) / "rollout.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("rollout.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.fn = ctypes.CDLL(str(lib)).rollout
        p, i = ctypes.c_void_p, ctypes.c_int
        self.fn.argtypes = [p, i, p, p, i, i, i, i, p, p]
        self.fn.restype = i

    def __call__(self, x, rule, tests, random_tick, cap=CAP, fixed=404, reset=0):
        x = np.ascontiguousarray(x, np.uint8)
        rule = np.ascontiguousarray(rule, np.uint8)
        tests = np.ascontiguousarray(tests, np.int8)
        n = len(x)
        if (
            x.shape != (n, n)
            or n > 128
            or rule.shape != (4, 4)
            or tests.shape != (2, 4)
        ):
            raise ValueError("Bad dimensions")
        times = np.zeros(5, np.int32)
        masks = np.zeros((5, n, n), np.uint8)
        if self.fn(
            x.ctypes.data,
            n,
            rule.ctypes.data,
            tests.ctypes.data,
            int(random_tick),
            cap,
            fixed,
            reset,
            times.ctypes.data,
            masks.ctypes.data,
        ):
            raise ValueError("Bad grid, gates or steps")
        return times, masks


def settings(run):
    return run["rule"], [run["stop"][m]["condition"] for m in NAMES[:2]]


def transfer(sim, rows, run, seed):
    x, y = rows.reshape(-1, 2, 101, 101).transpose(1, 0, 2, 3)
    rule, tests = settings(run)
    null = run["stop"]["random_probe"]
    draws = random_times(
        np.random.default_rng(seed),
        null["condition"],
        null["rates"],
        (x != 0).sum((1, 2)),
        CAP,
    )
    ticks = []
    hits = []
    interventions = {}
    for g, target, draw in zip(x, y, draws):
        t, m = sim(g, rule, tests, draw)
        ticks.append(t)
        hits.append((m == target).all((1, 2)) & (t > 0))
        if run["arm"] == "adaptive":
            for key, reset in (
                ("clear_cell1", 2),
                ("clear_link0", 4),
                ("clear_link1", 8),
                ("clear_both_links", 12),
            ):
                _, pred = sim(g, rule, tests, 0, 404, 404, reset)
                interventions[key] = interventions.get(key, 0) + int(
                    np.array_equal(pred[4], target)
                )
    ticks = np.array(ticks)
    hits = np.array(hits)
    cost = np.where(ticks > 0, ticks, CAP)
    d = y.sum((1, 2)).astype(int) - 1
    return dict(
        metrics={
            name: dict(
                hits=int(h.sum()), missing=int((t == 0).sum()), steps=int(c.sum())
            )
            for name, h, t, c in zip(NAMES, hits.T, ticks.T, cost.T)
        },
        resets404=interventions,
        matches_3d_plus_1=int((ticks[:, 0] == 3 * d + 1).sum()),
        earlier=int((cost[:, 0] < cost[:, 3]).sum()),
        state_ticks=ticks[:, 0].tolist(),
        convergence_ticks=ticks[:, 3].tolist(),
    )


def tiny_examples():
    for layout in range(512):
        g = np.array([(layout >> i) & 1 for i in range(9)], np.uint8).reshape(3, 3)
        points = list(zip(*np.nonzero(g)))
        ds = {p: distances(g, p) for p in points}
        for s, t in itertools.permutations(points, 2):
            x = g.copy()
            x[s], x[t] = 2, 3
            if t not in ds[s]:
                yield x, None, None
                continue
            d = ds[s][t]
            union = np.zeros_like(g)
            for u, v in ds[s].items():
                if v + ds[t][u] == d:
                    union[u] = 1
            yield x, union, d


def challenge(sim, examples, run):
    rule, tests = settings(run)
    scores = dict(
        disconnected=0,
        false_signal=0,
        unique=0,
        unique_exact=0,
        tied=0,
        union_exact=0,
        single_on_ties=0,
        clock_exact=0,
    )
    for g, y, d in examples:
        t, m = sim(g, rule, tests, 0, 31, 31)
        if y is None:
            scores["disconnected"] += 1
            scores["false_signal"] += int(t[0] > 0)
            continue
        exact = int(t[0] > 0 and np.array_equal(y, m[0]))
        scores["clock_exact"] += int(t[0] == 3 * d + 1)
        if y.sum() == d + 1:
            scores["unique"] += 1
            scores["unique_exact"] += exact
        else:
            scores["tied"] += 1
            scores["union_exact"] += exact
            src = tuple(np.argwhere(g == 2)[0])
            dst = tuple(np.argwhere(g == 3)[0])
            single = (
                m[0].sum() == d + 1 and m[0][src] and distances(m[0], src).get(dst) == d
            )
            scores["single_on_ties"] += int(single)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=BASE / "fits.json")
    parser.add_argument("--out", type=Path, default=BASE / "transfer.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out.")
    frozen = args.fits.read_bytes()
    runs = json.loads(frozen)["runs"]
    if [(r["seed"], r["arm"]) for r in runs] != list(
        itertools.product(SEEDS, ("adaptive", "frozen"))
    ):
        parser.error("Incomplete study")
    start = time.perf_counter()
    seen = set()
    examples = list(tiny_examples())
    panels = {
        kind: dataset(91901 + i, seen, kind, 128)
        for i, kind in enumerate(("dfs", "prim"))
    }
    result = dict(
        fits_sha256=hashlib.sha256(frozen).hexdigest(),
        panels={
            k: dict(sha256=digest(v), distances=(v[:, 1].sum(1) - 1).tolist())
            for k, v in panels.items()
        },
        runs=[],
    )
    with tempfile.TemporaryDirectory() as d:
        sim = Simulator(d)
        for r in runs:
            t = time.perf_counter()
            item = dict(seed=r["seed"], arm=r["arm"])
            for i, (kind, rows) in enumerate(panels.items()):
                item[kind] = transfer(sim, rows, r, r["seed"] + 300 + i * 100)
            item["tiny"] = challenge(sim, examples, r)
            item["seconds"] = round(time.perf_counter() - t, 4)
            result["runs"].append(item)
            print(
                r["seed"],
                r["arm"],
                item["seconds"],
                item["dfs"]["metrics"],
                item["prim"]["metrics"],
                item["tiny"],
                flush=True,
            )
    result["seconds"] = round(time.perf_counter() - start, 4)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
