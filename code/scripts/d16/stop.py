"""Reference simulator and terminal-answer selection of first-event policies."""

from itertools import product

import numpy as np

# -1 ignores a feature. Row zero of the Cartesian product ignores all four.
CONDITIONS = np.array(list(product((-1, 0, 1), repeat=4))[1:], dtype=np.int8)
BITS = (np.arange(16)[:, None] >> np.arange(4)) & 1
MATCH = ((CONDITIONS[:, None] == -1) | (CONDITIONS[:, None] == BITS)).all(-1)


def neighbors(x):
    """At each cell, read from north, south, west and east without wrapping."""
    out = np.zeros((4, *x.shape), dtype=bool)
    out[0, :, 1:] = x[:, :-1]
    out[1, :, :-1] = x[:, 1:]
    out[2, :, :, 1:] = x[:, :, :-1]
    out[3, :, :, :-1] = x[:, :, 1:]
    return out


def apply(gate, local, other, old, floor):
    i, j, op, keep = gate
    x, y = local[i], other[j]
    new = x & y if op == 0 else x | y if op == 1 else x & ~y if op == 2 else ~x & y
    return floor & (old | new if keep else new)


def trace(tokens, rule, cap):
    """Yield output, state and residual features. No targets are passed in."""
    floor = tokens != 0
    cell = [np.zeros_like(floor)] * 2
    links = [np.zeros((4, *tokens.shape), bool)] * 2
    for _ in range(cap):
        local = [tokens == 2, tokens == 3, *cell]
        remote = [neighbors(x) for x in cell]
        summary = [v.any(0) for v in remote]
        for v in links:
            incoming = np.zeros_like(floor)
            incoming[:, 1:] |= v[1, :, :-1]
            incoming[:, :-1] |= v[0, :, 1:]
            incoming[:, :, 1:] |= v[3, :, :, :-1]
            incoming[:, :, :-1] |= v[2, :, :, 1:]
            summary.append(incoming)
        c = [apply(rule[h], local, summary, cell[h], floor) for h in range(2)]
        updated_links = [
            apply(rule[h + 2], local, [*remote, *links], links[h], floor)
            for h in range(2)
        ]
        changes = [a ^ b for a, b in zip(cell, c)] + [
            (a ^ b).any(0) for a, b in zip(links, updated_links)
        ]
        cell, links = c, updated_links
        yield c[0], [*c, *(v.any(0) for v in updated_links)], changes


def random_times(rng, condition, rates, counts, cap):
    """First success among independent draws per cell per tick, censored at cap+1."""
    p = np.prod([r if v == 1 else 1 - r for v, r in zip(condition, rates) if v != -1])
    if p == 0:
        return np.full(len(counts), cap + 1)
    if p == 1:
        return np.ones(len(counts), int)
    any_hit = -np.expm1(counts * np.log1p(-p))
    return np.clip(rng.geometric(any_hit), 1, cap + 1)


def select(times, exact):
    cap = exact.shape[1] - 1
    hits = exact[np.arange(len(exact)), times - 1].sum(1)
    steps = np.minimum(times, cap).sum(1)
    size = (CONDITIONS != -1).sum(1)
    best = np.lexsort((np.arange(len(times)), size, steps, -hits))[0]
    return dict(
        condition=CONDITIONS[best].tolist(),
        hits=int(hits[best]),
        steps=int(steps[best]),
        missing=int((times[best] > cap).sum()),
        tied_before_complexity=int(
            ((hits == hits[best]) & (steps == steps[best])).sum()
        ),
    )


def fit_stop(rows, rule, seed, cap=32):
    x, y = rows.reshape(-1, 2, 11, 11).transpose(1, 0, 2, 3)
    floor = x != 0
    counts = floor.sum((1, 2))
    totals = np.zeros(4)
    first = np.full((2, len(x), 16), cap + 1, np.int32)
    offset = np.arange(len(x))[:, None, None] * 16
    exact = np.zeros((len(x), cap + 1), bool)  # missing events always score zero
    for t, (mask, features, changes) in enumerate(trace(x, rule, cap), 1):
        exact[:, t - 1] = (mask == y).all((1, 2))
        totals += [v.sum() for v in features]
        for f, fields in zip(first, (features, changes)):
            codes = sum(v.astype(np.uint8) << i for i, v in enumerate(fields))
            present = (
                np.bincount((offset + codes)[floor], minlength=f.size).reshape(f.shape)
                > 0
            )
            f[present & (f > t)] = t
    result = {}
    for label, f in zip(("state", "residual_only"), first):
        times = np.stack([f[:, which].min(1) for which in MATCH])
        result[label] = select(times, exact)
    rates = totals / (counts.sum() * cap)
    rng = np.random.default_rng(seed)
    times = np.stack([random_times(rng, c, rates, counts, cap) for c in CONDITIONS])
    result["random_probe"] = dict(**select(times, exact), rates=rates.tolist())
    return result
