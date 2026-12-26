"""Post hoc counterfactuals for direction ordering, effective memory and timing."""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.d16.data import digest, distances

from .data import BASE, KINDS, SEEDS, sample, training
from .engine import Engine
from .evaluate import setup
from .rules import ORDERS, decode

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))


def target(grid, d, start, order):
    """Choose via decreasing distances, independently of queue insertion order."""
    mask = np.zeros_like(grid)
    r, c = start
    mask[r, c] = 1
    while d[r, c]:
        for k in order:
            dr, dc = MOVES[k]
            if d.get((r + dr, c + dc)) == d[r, c] - 1:
                r, c = r + dr, c + dc
                mask[r, c] = 1
                break
        else:
            raise ValueError("No descending edge")
    return mask


def graph(x):
    start, goal = (tuple(map(int, np.argwhere(x == v)[0])) for v in (2, 3))
    d = distances(x.tolist(), goal)
    return start, d


def check_family(run):
    # For a three-cycle, the inverse transition points one layer closer.
    for code in run["survivors"]:
        r = decode(code)
        f = r["write"]
        if (r["k"], r["symbol_seed"], r["mask_seed"], code[-1]) != (
            3,
            3,
            2,
            1,
        ) or f not in ([2, 3, 1], [3, 1, 2]):
            raise ValueError("Unexpected gate or ordering")
        for i, row in enumerate(r["permit"], 1):
            for j, v in enumerate(row, 1):
                if i != j and v != int(f[j - 1] == i):
                    raise ValueError("Wrong symbol relation")
    if len(set(map(tuple, run["survivors"]))) != 16:
        raise ValueError("Expected both cycles and every diagonal choice")
    expected = {30: [1, 1, 0, -1, -1, 0], 39: [1, 1, -1, -1, 0, 1]}
    if run["stop"]["state"]["condition"] != expected[run["code"][3]]:
        raise ValueError("Unknown stopping condition")


def verify_times(panels, transfer):
    summary = {}
    for name, rows in panels.items():
        expected = []
        for x, y in rows.reshape(-1, 2, 101, 101):
            start, d = graph(x)
            if not np.array_equal(target(x, d, start, ORDERS[1]), y):
                raise ValueError("Reference disagreement")
            tick = 2 * d[start] + 1
            expected.append([tick, max(tick, max(d.values()) + 1) + 1])
        expected = np.array(expected)
        old, *current = transfer["runs"]
        np.testing.assert_array_equal(
            np.array(old[name]["state_and_stable"])[:, 0],
            (expected[:, 0] - 1) * 3 // 2 + 1,
        )
        for row in current:
            np.testing.assert_array_equal(row[name]["state_and_stable"], expected)
        gaps = expected[:, 1] - expected[:, 0]
        summary[name] = dict(
            verified=len(rows) * len(current),
            one_tick=int((gaps == 1).sum()),
            max_saved=int(gaps.max()),
        )
    return summary


def orders(sim, run, train, panel):
    code, tests = setup(run)
    train = train.copy()
    examples = [(x, y, *graph(x)) for x, y in train.reshape(-1, 2, 11, 11)]
    large = [(x, *graph(x)) for x, _ in panel.reshape(-1, 2, 101, 101)]
    for j, order in enumerate(ORDERS[1:], 1):
        for x, y, start, d in examples:
            label = target(x, d, start, order)
            if j == 1 and not np.array_equal(y, label):
                raise ValueError("Short reference disagreement")
            y[:] = label
        if j == 1:
            fits = run["survivors"]
            newcode = code
        else:
            fits, _ = sim.search(train)
            fits = fits.tolist()
            if not fits:
                yield dict(order=j, survivors=0, exact=0, failed=True)
                continue
            scores = [(v[0], v[4].bit_count()) for v in fits]
            cheapest = min(scores)
            idx = np.random.default_rng(run["seed"]).choice(
                [i for i, v in enumerate(scores) if v == cheapest]
            )
            newcode = fits[idx]
        same = newcode[:-1] == code[:-1]
        hits = 0
        if same:
            for x, start, d in large:
                t, m = sim(x, newcode, tests)
                hits += int(
                    t[0] > 0 and np.array_equal(m[0], target(x, d, start, order))
                )
        ids = sorted(set(v[-1] for v in fits))
        yield dict(
            order=j,
            directions="".join("NSWE"[i] for i in order),
            survivors=len(fits),
            order_ids=ids,
            code=newcode,
            same_tables=same,
            exact=hits,
            failed=not same or ids != [j] or hits != len(large),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "audit.json")
    parser.add_argument("--cache", type=Path, help="Optional checked .npy arrays")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out.")
    start = time.perf_counter()
    raw = (BASE / "fits.json").read_bytes()
    fits = json.loads(raw)["runs"]
    transfer = json.loads((BASE / "transfer.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != transfer["fits_sha256"]:
        raise ValueError("Wrong fits")
    for run in fits:
        check_family(run)
    seen = set()
    data = {}
    for i, k in enumerate(KINDS):
        rows = (
            np.load(args.cache / f"{k}.npy")
            if args.cache
            else sample(93701 + i, seen, k, 128)
        )
        if digest(rows) != transfer["panels"][k]["sha256"]:
            raise ValueError("Panel digest mismatch")
        data[k] = rows
    train = (
        np.load(args.cache / f"train_{SEEDS[0]}.npy")
        if args.cache
        else training(SEEDS[0], set())
    )
    if digest(train) != fits[0]["sha256"]:
        raise ValueError("Training digest mismatch")
    audit = verify_times(data, transfer)
    print(audit, flush=True)
    results = []
    with tempfile.TemporaryDirectory() as d:
        sim = Engine(d)
        for item in orders(sim, fits[0], train, data["tied"]):
            print(item, flush=True)
            results.append(item)
    with args.out.open("x") as f:
        json.dump(
            dict(
                timing=audit,
                orders=results,
                seconds=round(time.perf_counter() - start, 4),
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
