"""Backpropagate through a stochastic matrix and a moving mass, never a discrete draw."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.d16.data import digest, key
from scripts.d17.data import training

ROOT = Path(__file__).resolve().parents[3] / "experiments/d18/soft-writer"
SEEDS = range(97201, 97209)
ARMS = ("noisy", "quiet")
WRITE_TEMP = 0.18
ROUTE_TEMP = 0.1


class SoftWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = nn.Parameter(torch.randn(3, 3) * 0.3)
        self.pairs = nn.Parameter(torch.randn(3, 3) * 0.3)
        self.compass = nn.Parameter(torch.randn(4) * 0.02)

    def forward(self, x, steps=10, noise=0.0, temperature=ROUTE_TEMP, hard=False):
        """x is a batch of flattened square mazes with an outer wall."""
        side = int(x.size(1) ** 0.5)
        grid = x.reshape(len(x), side, side)
        if grid[:, [0, -1]].any() or grid[:, :, [0, -1]].any():
            raise ValueError("A wall border is required for flattened shifts")
        offsets = (side, -side, 1, -1)

        def adjacent(t):
            return torch.stack([t.roll(k, 1) for k in offsets], 2)

        # Consume identical RNG draws in the matched control, even with zero noise.
        logits = self.writer
        if self.training:
            gumbel = -torch.empty(len(x), 3, 3).exponential_().log()
            logits = logits + noise * gumbel
        transition = (logits / WRITE_TEMP).softmax(-1)
        if hard:
            transition = nn.functional.one_hot(logits.argmax(-1), 3).float()
        floor, active = x > 0, x == 3
        q = active[:, :, None] * torch.tensor([1.0, 0.0, 0.0])
        for _ in range(steps):
            incoming = sum(q.roll(k, 1) for k in offsets)
            # Each reached cell carries unit symbol mass. This is a count of
            # reached neighbors, independent of any trainable parameter.
            count = incoming.detach().sum(-1, keepdim=True)
            new = (count[:, :, 0] > 0.5) & floor & ~active
            q = q + (incoming / count.clamp_min(1.0) @ transition) * new[:, :, None]
            active = active | new
            if not new.any():
                break

        skew = self.pairs - self.pairs.T
        scores = ((q @ skew)[:, :, None, :] * adjacent(q)).sum(-1) + self.compass
        scores = scores.masked_fill(~adjacent(active), -1e4)
        policy = (scores / temperature).softmax(2)
        if hard:
            policy = nn.functional.one_hot(scores.argmax(2), 4).float()
        policy = policy * ((x != 3) & active)[:, :, None]
        mass = peak = (x == 2).float()
        for _ in range(steps):
            moves = mass[:, :, None] * policy
            mass = sum(moves[:, :, i].roll(-k, 1) for i, k in enumerate(offsets))
            peak = torch.maximum(peak, mass)
        return peak

    def objective(self, x, y, scale, temperature):
        peak = self(x, noise=scale, temperature=temperature)
        correct = 1 - (peak - y.float()).abs()
        bce = -(correct.clamp_min(1e-6).log() * (1 + 4 * y)).mean()
        balance = (self.writer.softmax(1).sum(0) - 1).square().mean()
        return bce + 0.05 * balance


def fit(rows, seed, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    torch.manual_seed(seed)
    model = SoftWriter()
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    examples = torch.from_numpy(rows)
    log = []
    for i in range(240):
        x, y = examples[torch.randint(len(rows), (48,))].unbind(1)
        t = max(0.2, 1 - i / 240)
        scale = max(0.1, min(1.0, 2 * t - 0.4)) if arm == "noisy" else 0.0
        opt.zero_grad()
        loss = model.objective(x, y, scale, max(0.3, t))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        if i in (0, 59, 119, 179, 239):
            log.append([i + 1, loss.item()])
    return dict(
        arm=arm,
        seed=seed,
        sha256=digest(rows),
        loss=log,
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )


def splits():
    seen = set()
    for size in (256, 2000):
        pilot = training(77221, set(), size)
        seen.update(key(x.reshape(11, 11)) for x in pilot[:, 0])
    for seed in SEEDS:
        yield seed, training(seed, seen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "fits.json")
    parser.add_argument("--cache", type=Path, help="Fresh training array directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir()
    torch.set_num_threads(1)
    runs = []
    start = time.perf_counter()
    for seed, rows in splits():
        if args.cache:
            np.save(args.cache / f"train_{seed}", rows)
        for arm in ARMS:
            t = time.perf_counter()
            run = fit(rows, seed, arm)
            run["seconds"] = round(time.perf_counter() - t, 4)
            runs.append(run)
            print(seed, arm, run["loss"][-1], run["seconds"], flush=True)
    study = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        seconds=round(time.perf_counter() - start, 4),
        runs=runs,
    )
    with args.out.open("x") as f:
        json.dump(study, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
