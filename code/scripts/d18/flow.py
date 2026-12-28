"""Structured neural follow-up. Training consumes only tokens and terminal masks."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.d16.data import digest, key
from scripts.d17.data import training

ROOT = Path(__file__).resolve().parents[3] / "experiments/d18"
SEEDS = tuple(range(96101, 96109))
ARMS = ("sampled", "continuous")


def neighbors(x, n):
    # Only for bordered grids. Sending and receiving cells outside the floor
    # have zero mass, so the wrapped positions cannot contribute.
    return torch.stack([x.roll(d, 1) for d in (n, -n, 1, -1)], 2)


def validate(x):
    n = int(x.shape[1] ** 0.5)
    if n * n != x.shape[1]:
        raise ValueError("Expected flattened square grids")
    g = x.view(-1, n, n)
    if g[:, [0, -1]].any() or g[:, :, [0, -1]].any():
        raise ValueError("The batched training kernel needs a wall border")
    return n


def weighted_loss(out, labels):
    correct = 1 - (out - labels).abs()
    return -(correct.clamp_min(1e-6).log() * (1 + 4 * labels)).mean(1)


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.writer = nn.Linear(3, 3, bias=False)
        self.pairs = nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 3))
        self.bearing = nn.Parameter(0.02 * torch.randn(2, 4))
        self.orientation = nn.Parameter(torch.zeros(()))

    def matrices(self):
        basis = torch.eye(3)
        s = self.pairs(basis)
        return self.writer(basis), s - s.T

    def heads(self, x, steps, temp, sample=False):
        n = validate(x)
        logits, pairs = self.matrices()
        logp = None
        if sample:
            # Independent draws per input, shared across its two orientations.
            noise = -torch.empty(len(x), 3, 3).exponential_().log()
            choices = (logits + noise).argmax(-1)
            write = F.one_hot(choices, 3).float().repeat(2, 1, 1)
            logp = logits.log_softmax(1)[torch.arange(3), choices].sum(1)
        else:
            write = (logits / temp).softmax(1)
        active = torch.cat([x == 2, x == 3])
        mass = torch.cat([x == 3, x == 2]).float()
        floor = (x > 0).repeat(2, 1)
        q = active[:, :, None] * torch.tensor([1.0, 0.0, 0.0])
        for _ in range(steps):
            nearby = sum(q.roll(d, 1) for d in (n, -n, 1, -1))
            count = nearby.detach().sum(-1, keepdim=True)
            new = (count[:, :, 0] > 0.5) & floor & ~active
            q = q + (nearby / count.clamp_min(1.0) @ write) * new[:, :, None]
            active = active | new
            if not new.any():
                break
        scores = ((q @ pairs)[:, :, None, :] * neighbors(q, n)).sum(-1)
        scores = scores + self.bearing.repeat_interleave(len(x), dim=0)[:, None, :]
        scores = scores.masked_fill(~(active[:, :, None] & neighbors(active, n)), -1e4)
        # Last channel is the local stay action.
        policy = (F.pad(scores, (0, 1)) / temp).softmax(2)
        empty = 1 - mass
        for _ in range(steps):
            moved = mass[:, :, None] * policy
            mass = moved[:, :, 4] + sum(
                moved[:, :, i].roll(d, 1) for i, d in enumerate((-n, n, -1, 1))
            )
            empty = empty * (1 - mass)
        return (1 - empty).reshape(2, len(x), -1), logp

    def mix(self, heads):
        return torch.lerp(heads[0], heads[1], self.orientation.sigmoid())

    def objective(self, x, y, temp, sampled):
        heads, logp = self.heads(x, 10, temp, sampled)
        losses = weighted_loss(heads.flatten(0, 1), y.repeat(2, 1))
        bce = losses.mean()
        if logp is None:
            return bce, bce.detach()
        avg = losses.detach().view(2, -1).mean(0)
        return bce + ((avg - avg.mean()) * logp).mean(), bce.detach()

    @torch.no_grad()
    def readout(self):
        logits, pairs = self.matrices()
        head = int(self.orientation > 0)
        return dict(
            source=2 + head,
            write=logits.argmax(1).tolist(),
            scores=pairs.tolist(),
            bearing=self.bearing[head].tolist(),
            orientation=float(self.orientation.sigmoid()),
        )

    @torch.no_grad()
    def soft(self, x, steps, batch=64):
        return torch.cat(
            [self.mix(self.heads(b, steps, 0.1)[0]) for b in x.split(batch)]
        )


def fit(rows, seed, arm):
    torch.manual_seed(seed)
    model = Flow()
    x, y = torch.from_numpy(rows).unbind(1)
    y = y.float()
    opt = torch.optim.Adam(
        [*model.writer.parameters(), *model.pairs.parameters(), model.bearing], lr=0.09
    )
    batches = torch.Generator().manual_seed(seed + 800)
    log = []
    for i in range(300):
        idx = torch.randint(len(x), (48,), generator=batches)
        loss, bce = model.objective(
            x[idx], y[idx], max(0.4, 1 - i / 300), arm == "sampled"
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            opt.param_groups[0]["params"], 2, error_if_nonfinite=True
        )
        opt.step()
        if i in (0, 49, 149, 299):
            log.append(dict(update=i + 1, mask_loss=float(bce)))
    # The only fitted quantity in this stage is a scalar mixing weight.
    with torch.no_grad():
        heads = torch.cat([model.heads(b, 10, 0.1)[0] for b in x.split(128)], 1)
    opt = torch.optim.Adam([model.orientation], lr=0.12)
    for _ in range(80):
        opt.zero_grad()
        loss = weighted_loss(model.mix(heads), y).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        hits = int(((model.mix(heads) > 0.5) == y).all(1).sum())
    return dict(
        arm=arm,
        mask_log=log,
        soft_hits=hits,
        readout=model.readout(),
        parameters=sum(v.numel() for v in model.parameters()),
        weights={k: v.tolist() for k, v in model.state_dict().items()},
    )


def restore(run):
    model = Flow()
    model.load_state_dict({k: torch.tensor(v) for k, v in run["weights"].items()})
    return model.eval()


def excluded():
    seen = set()
    for size in (256, 2000):
        rows = training(77221, set(), size)
        seen.update(key(x.reshape(11, 11)) for x in rows[:, 0])
    return seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "flow.json")
    parser.add_argument("--cache", type=Path, help="New directory for training arrays")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh destination")
    torch.set_num_threads(1)
    start = time.perf_counter()
    if args.cache:
        args.cache.mkdir()
    seen = excluded()
    runs = []
    for seed in SEEDS:
        rows = training(seed, seen)
        if args.cache:
            np.save(args.cache / f"train_{seed}", rows)
        for arm in ARMS:
            t = time.perf_counter()
            model = fit(rows, seed, arm)
            result = dict(
                seed=seed,
                sha256=digest(rows),
                seconds=round(time.perf_counter() - t, 4),
                **model,
            )
            runs.append(result)
            print(
                seed,
                arm,
                result["seconds"],
                model["soft_hits"],
                model["readout"],
                flush=True,
            )
    with args.out.open("x") as f:
        json.dump(
            dict(
                torch=torch.__version__,
                numpy=np.__version__,
                seconds=round(time.perf_counter() - start, 4),
                runs=runs,
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
