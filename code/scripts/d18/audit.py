"""Check the original D1.8 records and distinguish cold and warm-start gradients."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest

from .data import BASE, SEEDS, training
from .engine import Engine
from .neural import LatticeCA
from .ste import StraightThroughRule, load_oracle


def gradient(rows, warm=False):
    """One diagnostic minibatch, using the original epoch-one unroll and loss."""
    x, y = torch.from_numpy(rows[:64].reshape(-1, 2, 11, 11)).unbind(1)
    model = StraightThroughRule()
    if warm:
        load_oracle(model, scale=1.5)
    q, p = model.init_state(len(x), 11, 11, "cpu")
    walk = x != 0
    loss = 0
    for _ in range(23):
        q, p = model.step(q, p, x, temp=1.0)
        pred = p[:, 0] * (1 - 2e-6) + 1e-6
        loss = (
            loss
            - ((y * pred.log() + (1.0 - y) * (1 - pred).log()) * walk).sum()
            / walk.sum()
            / 23
        )
    loss.backward()
    return {k: float(param.grad.abs().max()) for k, param in model.named_parameters()}


def check(engine, rows, record, ste):
    for arm, item in {**record["discrete"], "ste": ste["ste"]}.items():
        if int(engine.score(rows, item["code"])[0]) != item["hits"]:
            raise ValueError(f"Could not verify {arm} hits")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "audit.json")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output file")
    torch.set_num_threads(1)
    fits = {}
    for k, stem in (
        ("fits", "transfer"),
        ("ste", "ste-transfer"),
        ("neural", "neural-transfer"),
    ):
        raw = (BASE / f"{k}.json").read_bytes()
        score = json.loads((BASE / f"{stem}.json").read_bytes())
        if hashlib.sha256(raw).hexdigest() != score["fits_sha256"]:
            raise ValueError("Original transfer digest mismatch")
        fits[k] = json.loads(raw)["runs"]
        if tuple(r["seed"] for r in fits[k]) != SEEDS:
            raise ValueError("Missing original seed")
        if k == "neural":
            length = score["runs"]
    with tempfile.TemporaryDirectory() as d:
        engine = Engine(d)
        seen = set()
        results = []
        for i, seed in enumerate(SEEDS):
            rows = (
                np.load(args.cache / f"train_{seed}.npy")
                if args.cache
                else training(seed, seen)
            )
            if any(r[i]["sha256"] != digest(rows) for r in fits.values()):
                raise ValueError("Original training data mismatch")
            check(engine, rows, fits["fits"][i], fits["ste"][i])
            path = BASE / f"neural_{seed}.pt"
            model = LatticeCA()
            model.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            panels = [v for v in length[i].values() if isinstance(v, dict)]

            def total(keys):
                return np.sum(
                    [v[key] for v in panels for key in keys if v[key]], axis=0
                ).tolist()

            results.append(
                dict(
                    seed=seed,
                    original_gt8=total(["mid", "gt16"]),
                    original_gt16=total(["gt16"]),
                    cold=gradient(rows),
                    warm=gradient(rows, True),
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
    with args.out.open("x") as f:
        json.dump(dict(runs=results), f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
