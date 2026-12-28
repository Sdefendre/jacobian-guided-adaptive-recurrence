"""Exploratory GPU order diagnostic on identical D3.1 Fixed256 members."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
from scripts.d16.data import digest
from scripts.d22.data import FAMILIES
from scripts.d22.models import models
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d26.dispatch import metal_small, runtime
from .design import MAIN, MIXES, ROOT, SESSIONS
from .measure import assignments

ORDERS = ("stable", "axes", "swap")
ROUNDS = list(permutations(ORDERS))


def orders(x):
    """Return permutations of the selected 256 cases, without access to labels."""
    if x.shape != (256, 33, 33):
        raise ValueError("Expected 256 small grids")
    taps = [4, 12, 20, 28]
    rows = (~x[:, 4:29, taps].any(axis=2)).sum(axis=1)
    cols = (~x[:, taps, 4:29].any(axis=1)).sum(axis=1)
    stable = np.arange(256)
    tied = stable[rows + cols == 6]
    mixed = (rows[tied] != 0) & (cols[tied] != 0)
    axes = stable.copy()
    axes[tied] = np.r_[tied[mixed], tied[~mixed]]
    swap = axes.copy()
    swap[[127, 128]] = swap[[128, 127]]
    return dict(stable=stable, axes=axes, swap=swap)


def small_batches(folder, start):
    for i, name in enumerate(MAIN, 1):
        parts = []
        seed = start + 10 * i
        for j, family in enumerate(FAMILIES):
            with np.load(folder / f"{seed + j}_33_{family}.npz") as f:
                if len(f["x"]) != MIXES[name][j]:
                    raise ValueError("Wrong family count")
                parts.append(tuple(f[k] for k in ("x", "y", "d")))
        order = np.random.default_rng(seed + 4).permutation(2048)
        yield name, tuple(np.concatenate(v)[order] for v in zip(*parts, strict=True))


def prepare(session, small):
    """Bind members, work and targets to the previously recorded live run."""
    doc = json.loads((ROOT / f"{session}.json").read_bytes())
    cases = {}
    for name, batch in small:
        x, y, d = batch
        if digest(x) != doc["inputs"][name]:
            raise ValueError("Wrong tokens")
        idx = assignments(x)[0]["fixed256"]
        selected = x[idx], y[idx], d[idx]
        cases[name] = (idx, selected, orders(selected[0]), targets([batch])[0])
    for b in doc["blocks"]:
        if b["batch"] not in MAIN:
            continue
        idx, batch, perms, ref = cases[b["batch"]]
        tr = b["trials"]
        if (
            ref != b["refs"][0]
            or digest(idx.astype("<i8")) != tr["fixed256"]["gpu_small"]["order"]
        ):
            raise ValueError("Wrong reference or GPU members")
        work = np.asarray(tr["metal"]["work"][0], dtype="<i8")[idx]
        info = dict(
            session=session,
            batch=b["batch"],
            seed=b["seed"],
            eligible=b["scores"]["eligible"],
            changed=int(np.count_nonzero(perms["axes"] != perms["stable"])),
            order={k: digest(idx[v].astype("<i8")) for k, v in perms.items()},
            work=digest(work),
            refs=targets([batch])[0],
        )
        yield info, batch, perms


def measure(base, fit, batch, perms, info, order):
    _, route, opts = fit
    x, _, _ = batch
    times = {k: [] for k in ORDERS}
    samples = {k: x[p] for k, p in perms.items()}
    inverse = {k: np.argsort(p) for k, p in perms.items()}
    for k in order:
        answer = metal_small(base, samples[k], route, opts["square_stay"])
        times[k].append(round(answer.device * 1e9))
        inv = inverse[k]
        canonical = tuple(v[inv] for v in answer[:3]) + (answer.device,)
        observed = grade([canonical], [batch])
        if (
            not correct(observed, [info["refs"]])
            or digest(canonical[2][:, 0].astype("<i8")) != info["work"]
        ):
            raise ArithmeticError("Changed path, tick or per-maze work")
    return times


def rotation(i):
    n = i % len(ROUNDS)
    return [k for r in ROUNDS[n:] + ROUNDS[:n] for k in r]


def check(info, record, i):
    if record["info"] != info or record["sequence"] != rotation(i):
        raise ValueError("Changed order, inputs or work")
    t = record["device_ns"]
    if set(t) != set(ORDERS) or any(
        len(v) != 6 or any(type(n) is not int or n <= 0 for n in v) for v in t.values()
    ):
        raise ValueError("Incomplete device times")


def summary(records):
    if len(records) != 192:
        raise ValueError("Expected 24 batches and eight fits")
    metrics = {}
    for label, group in [
        ("changed", [r for r in records if r["info"]["changed"]]),
        ("same", [r for r in records if not r["info"]["changed"]]),
        ("all", records),
    ]:
        if not group:
            continue
        times = {k: [median(r["device_ns"][k]) for r in group] for k in ORDERS}

        def compare(a, b):
            return dict(
                wins=sum(x < y for x, y in zip(times[a], times[b], strict=True)),
                saving=100 * (1 - sum(times[a]) / sum(times[b])),
            )

        metrics[label] = dict(
            count=len(group),
            ms={k: mean(v) / 1e6 for k, v in times.items()},
            axes_vs_stable=compare("axes", "stable"),
            axes_vs_swap=compare("axes", "swap"),
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    blocks = []
    for session, folder, seed in zip(
        SESSIONS, (args.first, args.second), (160000, 161000), strict=True
    ):
        blocks.extend(prepare(session, small_batches(folder, seed)))
    fits = {f[0]: f for f in models()}
    records = []
    with args.out.open("x") as f, runtime() as router:
        info, batch, perms = blocks[0]
        measure(router.base, fits[info["seed"]], batch, perms, info, ORDERS)
        for i, (info, batch, perms) in enumerate(blocks):
            sequence = rotation(i)
            times = measure(
                router.base, fits[info["seed"]], batch, perms, info, sequence
            )
            record = dict(info=info, sequence=sequence, device_ns=times)
            check(info, record, i)
            records.append(record)
            print(json.dumps(record, separators=(",", ":")), file=f, flush=True)
    print(json.dumps(summary(records), indent=2))


if __name__ == "__main__":
    main()
