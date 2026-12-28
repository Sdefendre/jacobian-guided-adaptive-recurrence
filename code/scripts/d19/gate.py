"""A learned distribution over stopping times. Only the final mask is provided."""

import numpy as np
import torch
from torch.nn import functional as F


def local():
    obs = torch.arange(32)
    symbol = F.one_hot(obs // 8, 4)
    flags = (obs[:, None] >> torch.arange(3)) & 1
    return torch.cat([symbol, flags, torch.ones(32, 1, dtype=torch.long)], 1).double()


def clock(steps):
    t = torch.arange(1, steps + 1, dtype=torch.float64)
    x = torch.exp(-0.5 * ((t[:, None] - torch.arange(2, 21, 3)) / 3) ** 2)
    return torch.cat([x, torch.ones_like(t[:, None])], 1)


def table(weights):
    return (local() @ torch.tensor(weights, dtype=torch.float64) > 0).numpy()


def clock_stop(weights, limit):
    z = clock(limit) @ torch.tensor(weights, dtype=torch.float64)
    hits = torch.where(z > 0)[0]
    return int(hits[0]) + 1 if len(hits) else 0


def histories(trace, y):
    """Reconstruct marked cells from the ungated trajectory to compute rewards."""
    batch, ticks, _ = trace.shape
    mask = np.zeros_like(y, dtype=bool)
    exact = np.empty((batch, ticks), dtype=np.int64)
    for t in range(ticks):
        mask[np.arange(batch), trace[:, t, 1]] = True
        exact[:, t] = (mask == y).all(1)
    paths, n = np.unique(
        np.column_stack([trace[:, :, 0], exact]), axis=0, return_counts=True
    )
    return (
        torch.from_numpy(paths[:, :ticks]),
        torch.from_numpy(paths[:, ticks:]).double(),
        torch.from_numpy(n).double(),
    )


def objective(z, exact, counts):
    # Probability of reaching tick t, then halting. No forced last tick.
    cont = F.logsigmoid(-z)
    reach = F.pad(cont[:, :-1].cumsum(1), (1, 0))
    discount = 0.25 * torch.arange(z.shape[1], dtype=z.dtype)
    reward = (exact * (reach + F.logsigmoid(z) - discount).exp()).sum(1)
    return -(reward.clamp_min(1e-30).log() * counts).sum() / counts.sum()


def train(history, seed, mode):
    obs, exact, n = history
    x = local()[obs] if mode == "local" else clock(obs.shape[1])[None, :, :]
    gen = torch.Generator().manual_seed(seed)
    w = (0.02 * torch.randn(8, generator=gen, dtype=torch.float64)).requires_grad_()
    opt = torch.optim.Adam([w], lr=0.12)
    for step in range(400):
        opt.zero_grad()
        loss = objective(x @ w, exact, n)
        if not step:
            initial = loss.detach().item()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = objective(x @ w, exact, n).item()
    return dict(weights=w.tolist(), initial_loss=initial, loss=final)
