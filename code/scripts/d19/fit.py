"""Train both stages on short mazes, with no transfer imports or selection."""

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
from scripts.d18 import flow
from .engine import Engine
from .gate import histories, train

ROOT = Path(__file__).resolve().parents[3] / "experiments/d19"
SEEDS = tuple(range(101901, 101909))
ARMS = ("frozen", "refit")
PARENT = "c829b330d4645ace3300036d40be2944fd668ba3d099306560b1a5a69462c4fc"


def parents():
    raw = (flow.ROOT / "flow.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError("Expected frozen D1.8 study")
    runs = [r for r in json.loads(raw)["runs"] if r["arm"] == "sampled"]
    if tuple(r["seed"] for r in runs) != flow.SEEDS:
        raise ValueError("Unexpected parent order")
    return runs


def exclusions(cache=None):
    seen = flow.excluded()
    for run in parents():
        if cache is None:
            rows = training(run["seed"], seen)
        else:
            rows = np.load(cache / f"train_{run['seed']}.npy")
            seen.update(key(x.reshape(11, 11)) for x in rows[:, 0])
        if digest(rows) != run["sha256"]:
            raise ValueError("Changed D1.8 layout cache")
    return seen


def fit(engine, seed, rows, parent, arm):
    t = time.perf_counter()
    model = parent if arm == "frozen" else flow.fit(rows, seed, "sampled")
    route = flow.restore(model).readout()
    routing_s = time.perf_counter() - t
    x = rows[:, 0].reshape(-1, 11, 11)
    t = time.perf_counter()
    history = histories(engine(x, route, trace=True), rows[:, 1])
    trace_s = time.perf_counter() - t
    result = dict(
        seed=seed,
        arm=arm,
        sha256=digest(rows),
        route=route,
        parent_seed=parent["seed"] if arm == "frozen" else None,
        refit=model if arm == "refit" else None,
        routing_s=routing_s,
        trace_s=trace_s,
        histories=len(history[0]),
        reachable=int(history[2][history[1].any(1)].sum()),
    )
    for mode in ("local", "clock"):
        t = time.perf_counter()
        result[mode] = train(history, seed, mode)
        result[mode]["seconds"] = time.perf_counter() - t
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-cache", type=Path)
    parser.add_argument("--cache", type=Path, help="New directory for training rows")
    parser.add_argument("--out", type=Path, default=ROOT / "fits.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output")
    if args.cache:
        args.cache.mkdir()
    torch.set_num_threads(1)
    start = time.perf_counter()
    seen = exclusions(args.parent_cache)
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine(folder)
        for seed, parent in zip(SEEDS, parents(), strict=True):
            rows = training(seed, seen)
            if args.cache:
                np.save(args.cache / f"train_{seed}", rows)
            for arm in ARMS:
                r = fit(engine, seed, rows, parent, arm)
                runs.append(r)
                print(
                    seed,
                    arm,
                    r["reachable"],
                    r["histories"],
                    round(r["local"]["loss"], 5),
                    flush=True,
                )
    with args.out.open("x") as f:
        json.dump(
            dict(
                parent=PARENT,
                torch=torch.__version__,
                numpy=np.__version__,
                seconds=time.perf_counter() - start,
                runs=runs,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
