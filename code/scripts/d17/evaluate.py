"""Evaluate the frozen rules on held-out inputs. Labels stay outside the simulator."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from jgar.maze import _bfs_shortest_path

from scripts.d16.data import BASE as OLD
from scripts.d16.data import digest, distances
from scripts.d16.evaluate import Simulator, settings, tiny_examples
from scripts.d16.stop import random_times

from .data import BASE, KINDS, SEEDS, sample, valid
from .engine import Engine
from .rules import CAP, ORDERS, decode

NAMES = ("state", "residual_only", "random_probe", "convergence", "fixed404")


def variants(code):
    k, a, b, f, table, order = code
    rev = ORDERS.index(ORDERS[order][::-1]) if order else 0
    # Replace each positive write by 1, leaving the learned routing table intact.
    one = sum((k + 1) ** i for i, v in enumerate(decode(code)["write"]) if v)
    return dict(
        broadcast=[k, a, b, f, table, 0],
        reverse=[k, a, b, f, table, rev],
        collapse=[k, a, b, one, table, order],
    )


def setup(run):
    return run["code"], [run["stop"][k]["condition"] for k in NAMES[:2]]


def single(x, y, mask, d):
    # Each reference was independently checked once at panel construction.
    return np.array_equal(y, mask) or valid(x, mask, d)


def transfer(sim, rows, run, seed, previous=False):
    rule, tests = settings(run) if previous else setup(run)
    x, y = rows.reshape(-1, 2, 101, 101).transpose(1, 0, 2, 3)
    null = run["stop"]["random_probe"]
    draws = random_times(
        np.random.default_rng(seed),
        null["condition"],
        null["rates"],
        (x != 0).sum((1, 2)),
        CAP,
    )
    policies = NAMES[:1] if previous else NAMES
    interventions = {} if previous else variants(rule)
    metrics = {
        key: dict(exact=0, single=0, missing=0, steps=0)
        for key in (*policies, *interventions)
    }

    def score(name, t, mask):
        row = metrics[name]
        row["steps"] += int(t) or CAP
        if not t:
            row["missing"] += 1
            return
        row["exact"] += int(np.array_equal(label, mask))
        row["single"] += int(single(grid, label, mask, d))

    log = []
    for grid, label, draw in zip(x, y, draws):
        d = int(label.sum()) - 1
        ticks, masks = sim(grid, rule, tests, draw)
        for i, name in enumerate(policies):
            score(name, ticks[i], masks[i])
        log.append([int(ticks[0]), int(ticks[3])])
        for name, alt in interventions.items():
            times, output = sim(grid, alt, tests, 0)
            score(name, times[3], output[3])
    return dict(metrics=metrics, state_and_stable=log)


def extra_examples():
    for x, union, d in tiny_examples():
        if union is None:
            yield x, None, None, "disconnected"
        else:
            a, b = (tuple(np.argwhere(x == v)[0]) for v in (2, 3))
            y = np.zeros_like(x)
            for u in _bfs_shortest_path(x, a, b):
                y[u] = 1
            yield x, y, d, "unique" if union.sum() == d + 1 else "tied"
    snake = np.zeros((101, 101), np.uint8)
    snake[1:100:2, 1:100] = 1
    snake[2:100:4, 99] = 1
    snake[4:100:4, 1] = 1
    snake[1, 1], snake[99, 1] = 2, 3
    square = np.ones_like(snake)
    square[0, 0], square[-1, -1] = 2, 3
    for name, x in (("corridor", snake), ("square", square)):
        a, b = (tuple(np.argwhere(x == v)[0]) for v in (2, 3))
        y = np.zeros_like(x)
        for u in _bfs_shortest_path(x, a, b):
            y[u] = 1
        yield x, y, distances(x, a)[b], name


def challenge(sim, examples, run):
    code, tests = setup(run)
    result = {}
    for x, y, d, name in examples:
        item = result.setdefault(name, dict(cases=0, signals=0, single=0, exact=0))
        item["cases"] += 1
        cap = 3 * len(x) ** 2 + 4
        t, m = sim(x, code, tests, 0, cap, min(404, cap))
        item["signals"] += int(t[0] > 0)
        if y is None:
            continue
        item["single"] += int(t[0] > 0 and valid(x, m[0], d))
        item["exact"] += int(t[0] > 0 and np.array_equal(m[0], y))
        if len(x) > 3:
            item.update(distance=d, tick=int(t[0]), cells=int(m[0].sum()))
    return result


def panels(cache):
    data = {}
    summary = {}
    seen = set()
    for i, kind in enumerate(KINDS):
        rows = sample(93701 + i, seen, kind, 128)
        lengths = []
        for x, y in rows.reshape(-1, 2, 101, 101):
            a, b = (tuple(np.argwhere(x == v)[0]) for v in (2, 3))
            dx = distances(x.tolist(), a)
            dy = distances(x.tolist(), b)
            d = dx[b]
            tie = sum(t + dy[u] == d for u, t in dx.items()) > d + 1
            if tie != (kind == "tied") or not valid(x, y, d):
                raise ValueError("Invalid panel label or multiplicity")
            lengths.append(d)
        if cache:
            with (cache / f"{kind}.npy").open("xb") as f:
                np.save(f, rows)
        data[kind] = rows
        summary[kind] = dict(sha256=digest(rows), lengths=lengths)
    return data, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=BASE / "fits.json")
    parser.add_argument("--out", type=Path, default=BASE / "transfer.json")
    parser.add_argument(
        "--cache", type=Path, help="Existing directory to receive new panel arrays"
    )
    args = parser.parse_args()
    raw = args.fits.read_bytes()
    fits = json.loads(raw)["runs"]
    if args.out.exists() or tuple(r["seed"] for r in fits) != SEEDS:
        parser.error("Require a complete study and a fresh output path")
    start = time.perf_counter()
    data, summary = panels(args.cache)
    examples = list(extra_examples())
    old = json.loads((OLD / "fits.json").read_bytes())["runs"][0]
    results = []
    with tempfile.TemporaryDirectory() as d:
        oldsim = Simulator(d)
        engine = Engine(d)
        for r in [old, *fits]:
            previous = r is old
            row = dict(seed=r["seed"], arm="D1.6" if previous else "D1.7")
            if r.get("failed"):
                results.append(dict(**row, passed=False))
                continue
            t = time.perf_counter()
            for i, kind in enumerate(KINDS):
                row[kind] = transfer(
                    oldsim if previous else engine,
                    data[kind],
                    r,
                    r["seed"] + 300 + 100 * i,
                    previous,
                )
                print(r["seed"], kind, row[kind]["metrics"], flush=True)
            if not previous:
                row["challenge"] = challenge(engine, examples, r)
                ms = [row[k]["metrics"] for k in KINDS]
                row["passed"] = bool(
                    all(
                        m["state"]["exact"] > 128 * 0.9
                        and m["state"]["exact"] >= m["convergence"]["exact"]
                        for m in ms
                    )
                    and sum(m["state"]["steps"] - m["convergence"]["steps"] for m in ms)
                    < 0
                )
                print(row["challenge"], flush=True)
            row["seconds"] = round(time.perf_counter() - t, 4)
            results.append(row)
    with args.out.open("x") as f:
        json.dump(
            dict(
                fits_sha256=hashlib.sha256(raw).hexdigest(),
                panels=summary,
                runs=results,
                passed=all(r["passed"] for r in results[1:]),
                seconds=round(time.perf_counter() - start, 4),
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
