"""Fit six stopping rules to identical short masks for each fixed dynamic."""

import argparse
import json
import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest
from scripts.d17.data import training
from scripts.d19.gate import objective
from scripts.d20.engine import ARMS
from scripts.d20.fit import (
    ROOT as PREVIOUS,
    PARENT,
    SEEDS,
    exclude,
    parents,
    rewards,
)
from .engine import MIX, TEMP, Engine

ROOT = PREVIOUS.parent / "d21"
SPLITS = "bb34b3de65e3384dc5492fd423af46e0869f89b577c69fe324975933d65581ba"


def rows_by_split(cache):
    raw = (PREVIOUS / "fits.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SPLITS:
        raise ValueError("D2.0 fits changed")
    seen = set() if cache else exclude()
    for seed, r in zip(SEEDS, json.loads(raw)["runs"], strict=True):
        rows = np.load(cache / f"train_{seed}.npy") if cache else training(seed, seen)
        if (
            r["seed"] != seed
            or rows.shape != (4000, 2, 121)
            or rows.dtype != np.uint8
            or digest(rows) != r["sha256"]
        ):
            raise ValueError("D2.0 training split drift")
        yield seed, rows


def fit_gate(x, target, seed, batches):
    """Same masked likelihood as D2.0. Return logits before undoing scaling."""
    gen = torch.Generator().manual_seed(seed)
    w = (torch.randn(5, generator=gen, dtype=x.dtype) * 0.02).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.12)
    counts = torch.ones(batches.shape[1], dtype=x.dtype)
    for idx in batches:
        opt.zero_grad()
        loss = objective(x[idx] @ w, target[idx], counts)
        loss.backward()
        opt.step()
    with torch.no_grad():
        scores = x @ w
        final = objective(scores, target, torch.ones(len(x), dtype=x.dtype))
        if not torch.isfinite(scores).all() or not torch.isfinite(final):
            raise ArithmeticError("Nonfinite gate")
    return w.tolist(), final.item(), scores


def training_scores(logits, target, deadline):
    """Judge timing at 2d+1, even if the mask only becomes correct later."""
    hit = logits > 0
    first = hit.long().argmax(1)
    exact = target[torch.arange(len(target)), first].bool() & hit.any(1)
    return int(exact.sum()), int((exact & (first + 2 == deadline)).sum())


def train(engine, rows, route, seed, mix):
    start = time.perf_counter()
    marks, _, stats, trace = engine(rows[:, 0].reshape(-1, 11, 11), route, mix)
    target = rewards(marks, rows[:, 1])
    deadline = torch.from_numpy(2 * rows[:, 1].sum(axis=1, dtype=np.int64) - 1)
    f = torch.from_numpy(trace)
    gen = torch.Generator().manual_seed(seed + 800)
    batches = torch.randint(len(rows), (600, 128), generator=gen)
    jf = f[:, :, 3]
    sigma, mu = torch.std_mean(jf, unbiased=False)
    noise = mu + sigma * torch.randn(
        jf.shape, dtype=jf.dtype, generator=torch.Generator().manual_seed(seed + 1800)
    )
    gap = (jf - f[:, :, 5]).abs()
    record = dict(
        mix=mix,
        noise=[mu.item(), sigma.item()],
        reachable=int(target.any(1).sum()),
        max_mass_error=float(stats[:, 3].max()),
        max_feature_gap=gap.max().item(),
        different_ticks=int((gap > 1e-6).sum()),
        trace_seconds=time.perf_counter() - start,
        arms={},
    )
    columns = (jf, f[:, :, 1].square(), noise, f[:, :, 4], f[:, :, 5], f[:, :, 6])
    for name, g in zip(ARMS, columns, strict=True):
        start = time.perf_counter()
        std, center = torch.std_mean(g, unbiased=False)
        scale = std.clamp_min(1e-6)
        x = torch.cat(
            [
                f[:, :, :3],
                ((g - center) / scale)[:, :, None],
                torch.ones_like(g[:, :, None]),
            ],
            2,
        )
        w, loss, normalized = fit_gate(x, target, seed, batches)
        # Fold the fourth channel's training normalization into its coefficient
        # and intercept so evaluation works on the raw statistic.
        w[3] /= scale.item()
        w[4] -= w[3] * center.item()
        x[:, :, 3] = g
        logits = x @ torch.tensor(w, dtype=x.dtype)
        if not torch.equal(logits > 0, normalized > 0):
            raise ArithmeticError("Scaling changed a gate decision")
        exact, earliest = training_scores(logits, target, deadline)
        model = dict(
            weights=w,
            loss=loss,
            exact=exact,
            earliest=earliest,
            center=center.item(),
            scale=scale.item(),
            seconds=time.perf_counter() - start,
        )
        record["arms"][name] = model
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, help="D2.0 train_<seed>.npy cache")
    p.add_argument("--out", type=Path, default=ROOT / "fits.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    torch.set_num_threads(1)
    start = time.perf_counter()
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        engine = Engine(folder)
        for (seed, rows), parent in zip(
            rows_by_split(args.inputs), parents(), strict=True
        ):
            item = dict(
                seed=seed, parent_seed=parent["seed"], sha256=digest(rows), models={}
            )
            for name, mix in MIX.items():
                result = train(engine, rows, parent["route"], seed, mix)
                item["models"][name] = result
                print(
                    seed,
                    name,
                    result["reachable"],
                    [v["earliest"] for v in result["arms"].values()],
                    flush=True,
                )
            runs.append(item)
    with args.out.open("x") as out:
        json.dump(
            dict(
                parent=PARENT,
                splits=SPLITS,
                temp=TEMP,
                numpy=np.__version__,
                torch=torch.__version__,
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
