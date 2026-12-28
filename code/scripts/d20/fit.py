"""Paired fits from short final masks. No evaluation panels are loaded."""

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
from scripts.d19 import fit as d19
from scripts.d19.gate import objective
from .engine import Engine, ARMS, TRAIN_LIMIT

ROOT = Path(__file__).resolve().parents[3] / "experiments/d20"
PARENT = "0efe9ca62a23dc4a835579b2f388b5d9e990c1ffa4d1702f65f3b58fe066dc5b"
SEEDS = tuple(range(110201, 110209))


def parents():
    raw = (d19.ROOT / "fits.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT:
        raise ValueError("Expected frozen D1.9 study")
    routes = [r for r in json.loads(raw)["runs"] if r["arm"] == "refit"]
    if tuple(r["seed"] for r in routes) != d19.SEEDS:
        raise ValueError("Missing refit")
    return routes


def exclude(cache18=None, cache19=None):
    seen = d19.exclusions(cache18)
    for r in parents():
        if cache19:
            rows = np.load(cache19 / f"train_{r['seed']}.npy")
            seen.update(key(x.reshape(11, 11)) for x in rows[:, 0])
        else:
            rows = training(r["seed"], seen)
        if digest(rows) != r["sha256"]:
            raise ValueError("D1.9 data drift")
    return seen


def rewards(marks, y):
    """First inclusion of each cell suffices to recover every peak threshold mask."""
    t = marks.reshape(y.shape)
    return torch.from_numpy(
        np.stack(
            [(((t > 0) & (t <= i)) == y).all(1) for i in range(2, TRAIN_LIMIT + 1)], 1
        )
    ).double()


def optimize(x, target, seed, batches, *, deadline):
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(5, generator=gen, dtype=torch.float64) * 0.02).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.12)
    counts = torch.ones(batches.shape[1], dtype=torch.float64)
    for idx in batches:
        opt.zero_grad()
        loss = objective(x[idx] @ w, target[idx], counts)
        loss.backward()
        opt.step()
    if not torch.isfinite(w).all():
        raise ArithmeticError("Nonfinite gate")
    with torch.no_grad():
        z = x @ w
        final = objective(z, target, torch.ones(len(z), dtype=z.dtype))
        first = (z > 0).long().argmax(1)
        ok = target[torch.arange(len(z)), first].bool() & (z > 0).any(1)
        # The first logit is for tick 2. Soft transport can cross the mask
        # threshold later than the physical deadline, even for an exact path.
        timely = ok & (first + 2 == deadline)
    return dict(
        weights=w.tolist(),
        loss=float(final),
        exact=int(ok.sum()),
        earliest=int(timely.sum()),
    )


def fit(engine, rows, parent, seed, *, window=False):
    t = time.perf_counter()
    marks, _, stats, trace = engine(
        rows[:, 0].reshape(-1, 11, 11), parent["route"], window=window
    )
    targets = rewards(marks, rows[:, 1])
    # A shortest-path mask has d + 1 cells. Only use 2d + 1 for scoring.
    cells = rows[:, 1].sum(axis=1, dtype=np.int64)
    deadline = torch.from_numpy(2 * cells - 1)
    features = torch.from_numpy(trace)
    rng = torch.Generator().manual_seed(seed + 800)
    batches = torch.randint(len(rows), (600, 128), generator=rng)
    jf = features[:, :, 3]
    sigma, mu = torch.std_mean(jf, unbiased=False)
    noise = (
        torch.randn(
            jf.shape,
            dtype=jf.dtype,
            generator=torch.Generator().manual_seed(seed + 1800),
        )
        * sigma
        + mu
    )
    columns = [
        jf,
        features[:, :, 1].square(),
        noise,
        features[:, :, 4],
        features[:, :, 5],
        features[:, :, 6],
    ]
    out = dict(
        seed=seed,
        parent_seed=parent["seed"],
        sha256=digest(rows),
        noise=[float(mu), float(sigma)],
        reachable=int(targets.any(1).sum()),
        max_mass_error=float(stats[:, 3].max()),
        max_feature_gap=float((jf - features[:, :, 5]).abs().max()),
        trace_seconds=time.perf_counter() - t,
        arms={},
    )
    for name, probe in zip(ARMS, columns, strict=True):
        t = time.perf_counter()
        x = torch.cat(
            [features[:, :, :3], probe[:, :, None], torch.ones_like(probe[:, :, None])],
            2,
        )
        out["arms"][name] = dict(
            **optimize(x, targets, seed, batches, deadline=deadline),
            seconds=time.perf_counter() - t,
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache18", type=Path)
    parser.add_argument("--cache19", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "fits.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output")
    if args.cache:
        args.cache.mkdir()
    torch.set_num_threads(1)
    start = time.perf_counter()
    seen = exclude(args.cache18, args.cache19)
    runs = []
    with tempfile.TemporaryDirectory() as d:
        engine = Engine(d)
        for seed, parent in zip(SEEDS, parents(), strict=True):
            rows = training(seed, seen)
            if args.cache:
                np.save(args.cache / f"train_{seed}", rows)
            run = fit(engine, rows, parent, seed)
            runs.append(run)
            print(
                seed,
                run["reachable"],
                [(a["exact"], a["earliest"]) for a in run["arms"].values()],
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
