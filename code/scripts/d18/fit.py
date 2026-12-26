"""Fit every locked D1.8 arm. Refuse to overwrite an existing study file."""

import argparse
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.d16.data import digest

from .data import BASE, BUDGET, ORACLE, SEEDS, training
from .engine import Engine
from .search import climb, random_search, reinforce

try:
    import torch
except ImportError:
    torch = None
else:
    from .neural import LatticeCA
    from .neural import train as train_neural
    from .ste import StraightThroughRule
    from .ste import decode as decode_ste
    from .ste import train as train_ste


def accelerator():
    if torch is None:
        raise RuntimeError("PyTorch is required for ste and neural arms")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def split(engine, seed, seen):
    rows = training(seed, seen)
    item = dict(seed=seed, sha256=digest(rows), n=len(rows))
    oracle = int(engine.score(rows, np.array(ORACLE, np.int32))[0])
    item["oracle_hits"] = oracle
    if oracle != len(rows):
        raise ValueError("Oracle D1.7 program failed a fresh D1.8 split")
    return rows, item


def discrete(engine, rows, seed, arms, budget):
    runs = {}
    for name, fn in (
        ("random", random_search),
        ("climb", climb),
        ("reinforce", reinforce),
    ):
        if name not in arms:
            continue
        t = time.perf_counter()
        runs[name] = dict(**fn(engine, rows, seed, budget=budget), seconds=round(time.perf_counter() - t, 4))
        print(seed, name, {k: runs[name][k] for k in ("hits", "evaluations", "first_perfect", "seconds")}, flush=True)
    return runs


def ste_arm(engine, rows, seed):
    x = rows[:, 0].reshape(-1, 11, 11)
    y = rows[:, 1].reshape(-1, 11, 11)
    t = time.perf_counter()
    model, log = train_ste(StraightThroughRule(), x, y, seed, device=accelerator())
    code = decode_ste(model)
    hits = int(engine.score(rows, code)[0])
    return dict(
        arm="ste",
        seed=seed,
        code=[int(v) for v in code],
        hits=hits,
        n=len(rows),
        perfect=hits == len(rows),
        log=log,
        seconds=round(time.perf_counter() - t, 4),
    )


def neural_arm(rows, seed, folder):
    x = rows[:, 0].reshape(-1, 11, 11)
    y = rows[:, 1].reshape(-1, 11, 11)
    t = time.perf_counter()
    model, log = train_neural(LatticeCA(), x, y, seed, device=accelerator())
    path = folder / f"neural_{seed}.pt"
    torch.save(model.state_dict(), path)
    return dict(
        arm="neural",
        seed=seed,
        params=sum(p.numel() for p in model.parameters()),
        log=log,
        weights=str(path),
        seconds=round(time.perf_counter() - t, 4),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "fits.json")
    parser.add_argument("--arm", default="random,climb,reinforce")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--budget", type=int, default=BUDGET)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    arms = tuple(a.strip() for a in args.arm.split(",") if a.strip())
    if {"ste", "neural"} & set(arms) and torch is None:
        parser.error("ste and neural arms need PyTorch")
    start = time.perf_counter()
    runs = []
    seen = set()
    with tempfile.TemporaryDirectory() as d:
        engine = Engine(d)
        for seed in SEEDS:
            rows, item = split(engine, seed, seen)
            if args.cache:
                np.save(args.cache / f"train_{seed}", rows)
            print(seed, "data", item["sha256"][:12], "n", item["n"], flush=True)
            item["discrete"] = discrete(engine, rows, seed, arms, args.budget)
            if "ste" in arms:
                item["ste"] = ste_arm(engine, rows, seed)
                print(seed, "ste", item["ste"]["hits"], item["ste"]["seconds"], flush=True)
            if "neural" in arms:
                item["neural"] = neural_arm(rows, seed, args.out.parent)
                print(seed, "neural", item["neural"]["seconds"], flush=True)
            runs.append(item)
    payload = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        arch=platform.machine(),
        budget=args.budget,
        arms=list(arms),
        seconds=round(time.perf_counter() - start, 4),
        runs=runs,
    )
    with args.out.open("x") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
