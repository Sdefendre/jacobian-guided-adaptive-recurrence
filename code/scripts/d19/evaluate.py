"""Run frozen models and baselines. No fitted quantities or transfer selection."""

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
from scripts.d18.data import KINDS, panel
from scripts.d18.flow import restore
from scripts.d18.flow_eval import Router, fresh as replay, unpack
from scripts.d18.inspect_flow import margins

from .engine import Engine
from .fit import ARMS, PARENT, ROOT, SEEDS, exclusions, parents
from .gate import clock_stop, local, table

SIZES = {21: 64, 31: 64, 101: 128, 201: 32}
EXPECTED = {f"{n}_{kind}": size for n, size in SIZES.items() for kind in KINDS}


def panels():
    old = replay()
    recorded = json.loads((ROOT.parent / "d18/flow-transfer.json").read_text())[
        "panels"
    ]
    seen = set()
    for k, (x, y, ds) in old.items():
        if (
            digest(np.stack([x, y], 1)) != recorded[k]["digest"]
            or ds.tolist() != recorded[k]["lengths"]
        ):
            raise ValueError("D1.8 replay drift")
        seen.update(key(g) for g in x)
    new = {}
    for i, (k, count) in enumerate(EXPECTED.items()):
        side, kind = k.split("_")
        new[k] = panel(102901 + i, seen, kind, count, int(side))
    return new, old


def certificate(run):
    r = run["route"]
    w = r["write"]
    routes = margins(r)
    if routes is None:
        return None
    logits = (
        local() @ torch.tensor(run["local"]["weights"], dtype=torch.float64)
    ).tolist()
    # Blank cells can have no labeled neighbor or only a single residue.
    expected = {idx: False for idx in (0, 1, 2, 4)}
    for i in range(3):
        pred = 1 << w[w[i]]
        for bits in (pred, pred | (1 << w[i])):
            expected[(i + 1) * 8 + bits] = False
    # The goal is reached after all its neighbors have the next residue.
    expected[8 + (1 << w[0])] = True
    gaps = [logits[k] if flag else -logits[k] for k, flag in expected.items()]
    return dict(
        route=routes,
        contexts=len(expected),
        strict=sum(g > 0 for g in gaps),
        min_gap=min(gaps),
        positive=[k for k in expected if logits[k] > 0],
    )


def metrics(y, ds, pred, ticks):
    correct = (y == pred).all((1, 2))
    halted = ticks > 0
    first = 2 * ds + 1
    charged = np.where(halted, ticks, 2 * y.shape[1] ** 2 + 1)
    return dict(
        n=len(ds),
        mask=int(correct.sum()),
        exact=int((correct & halted).sum()),
        earliest=int((correct & (ticks == first)).sum()),
        early=int((halted & (ticks < first)).sum()),
        late=int((ticks > first).sum()),
        timeouts=int((~halted).sum()),
        rounds=int(charged.sum()),
    )


def compare(engine, baseline, run, data, modes):
    x, y, ds = data
    route = run["route"]
    out = {}
    for mode in modes:
        # Both tables and the time-only trigger can be compiled once per size.
        if mode == "local":
            args = dict(gate=table(run["local"]["weights"]))
        elif mode == "clock":
            args = dict(
                stop_at=clock_stop(run["clock"]["weights"], 2 * x.shape[1] ** 2 + 1)
            )
        elif mode != "d18":
            args = dict(stop_at={"fixed": 20, "stay": -1, "disabled": 0}[mode])
        start = time.perf_counter()
        if mode == "d18":
            pred, phases = baseline(x, route)
            ticks = phases.sum(1)
        else:
            pred, ticks = engine(x, route, **args)
        seconds = time.perf_counter() - start
        out[mode] = dict(**metrics(y, ds, pred, ticks), seconds=seconds)
        if mode == "clock":
            out[mode]["trigger"] = args["stop_at"]
    return out


def decision(train, fresh):
    if fresh.keys() != EXPECTED.keys():
        raise ValueError("Incomplete transfer")
    a = b = 0
    correct = train["local"]["exact"] == 4000
    for k, m in fresh.items():
        if m["local"]["n"] != EXPECTED[k]:
            raise ValueError("Wrong panel size")
        correct &= m["local"]["earliest"] == EXPECTED[k]
        if k.startswith("101_"):
            a += m["local"]["rounds"]
            b += m["d18"]["rounds"]
    return dict(saved_101=1 - a / b, passed=bool(correct and 5 * a <= 4 * b))


def verify(raw):
    study = json.loads(raw)
    runs = study["runs"]
    if study["parent"] != PARENT or [(r["seed"], r["arm"]) for r in runs] != [
        (s, a) for s in SEEDS for a in ARMS
    ]:
        raise ValueError("Expected all frozen pairs")
    sources = parents()
    for j, r in enumerate(runs):
        parent = sources[j // 2]
        if not j % 2 and r["parent_seed"] != parent["seed"]:
            raise ValueError("Changed pair")
        model = restore(r["refit"] if j % 2 else parent)
        for k, value in model.readout().items():
            np.testing.assert_allclose(r["route"][k], value, atol=1e-5)
        for mode in ("local", "clock"):
            w = np.array(r[mode]["weights"])
            if w.shape != (8,) or not np.isfinite(w).all():
                raise ValueError("Invalid policy")
    return runs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "fits.json")
    parser.add_argument("--out", type=Path, default=ROOT / "transfer.json")
    parser.add_argument(
        "--cache",
        type=Path,
        help="Directory with D1.9 training rows, also saves fresh panels",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    torch.set_num_threads(1)
    start = time.perf_counter()
    raw = args.fits.read_bytes()
    fits = verify(raw)
    seen = set() if args.cache else exclusions()
    train = {}
    for r in fits:
        seed = r["seed"]
        if seed not in train:
            rows = (
                np.load(args.cache / f"train_{seed}.npy")
                if args.cache
                else training(seed, seen)
            )
            train[seed] = rows
        if digest(train[seed]) != r["sha256"]:
            raise ValueError("Training rows changed")
    fresh, old = panels()
    summary = {}
    for k, (x, y, ds) in fresh.items():
        summary[k] = dict(digest=digest(np.stack([x, y], 1)), lengths=ds.tolist())
        if args.cache:
            with (args.cache / f"fresh_{k}.npz").open("xb") as f:
                np.savez_compressed(f, x=x, y=y, d=ds)
    print("Panels generated", flush=True)
    results = []
    with tempfile.TemporaryDirectory() as folder:
        engine, baseline = Engine(folder), Router(folder)
        for r in fits:

            def score(data, modes):
                return compare(engine, baseline, r, data, modes)

            short = score(unpack(train[r["seed"]], 11), ("local", "clock"))
            new = {
                k: score(g, ("local", "d18", "clock", "fixed", "stay", "disabled"))
                for k, g in fresh.items()
            }
            previous = {k: score(g, ("local", "d18")) for k, g in old.items()}
            row = dict(
                seed=r["seed"],
                arm=r["arm"],
                train=short,
                fresh=new,
                previous=previous,
                certificate=certificate(r),
                **decision(short, new),
            )
            print(
                r["seed"],
                r["arm"],
                short["local"]["earliest"],
                sum(v["local"]["earliest"] for v in new.values()),
                round(row["saved_101"], 5),
                row["passed"],
                flush=True,
            )
            results.append(row)
    with args.out.open("x") as f:
        json.dump(
            dict(
                fits_sha256=hashlib.sha256(raw).hexdigest(),
                panels=summary,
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
