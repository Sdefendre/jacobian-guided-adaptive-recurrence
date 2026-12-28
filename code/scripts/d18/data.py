"""D1.8 training and neural transfer panels. Labels stay outside the learner."""

import random
from pathlib import Path

import numpy as np
from jgar.maze import _bfs_shortest_path, _carve_spanning_maze

from scripts.d16.data import digest, distances, key, prim
from scripts.d17.data import sample as d17_sample
from scripts.d17.data import training as d17_training
from scripts.d17.data import valid

BASE = Path(__file__).resolve().parents[3] / "experiments/d18"
SEEDS = tuple(range(91801, 91809))
BUDGET = 100_000
ORACLE = [3, 3, 2, 30, 140, 1]
KINDS = ("dfs", "prim", "tied")
NEURAL_SEEDS = {
    (21, "dfs"): 93811,
    (21, "prim"): 93812,
    (21, "tied"): 93813,
    (31, "dfs"): 93814,
    (31, "prim"): 93815,
    (31, "tied"): 93816,
}
D17_PANEL_SEEDS = (93701, 93702, 93703)
D17_PANEL_HASH = {
    "dfs": "ba00436df3d4daede23ebba936fd8020adc35205192b8b51f9d13be47ca05748",
    "prim": "4ef34e8495fa7abb8c7994240fdd88c1c3839c92865b28b4b31c7a4a70fcb1f6",
    "tied": "f904ff0a815cc1fef360707ebd28b5b917f933b338b6f475484acd99784ff38d",
}


def training(seed, seen, size=2000):
    return d17_training(seed, seen, size)


def panel(seed, seen, kind, count, n):
    """Random-endpoint mazes of side n. Tied grids keep extra openings."""
    if kind not in KINDS:
        raise ValueError(kind)
    rng = random.Random(seed)
    rows = []
    for _ in range(count * 400):
        if kind == "prim":
            g = prim(n, rng)
        else:
            g = _carve_spanning_maze(n, n, rng, 0.0 if kind == "dfs" else 0.12)
        floor = [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v]
        start, goal = rng.sample(floor, 2)
        dist = distances(g, start)
        if goal not in dist:
            continue
        if kind == "tied":
            ways = {start: 1}
            for cell, d in dist.items():
                if d:
                    r, c = cell
                    ways[cell] = min(
                        2,
                        sum(
                            ways[q]
                            for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                            if dist.get(q) == d - 1
                        ),
                    )
            if ways[goal] < 2:
                continue
        x = np.array(g, np.uint8)
        layout = key(x)
        if layout in seen:
            continue
        path = _bfs_shortest_path(g, start, goal)
        d = dist[goal]
        if not path or len(path) != d + 1:
            raise ValueError("Invalid reference route")
        y = np.zeros_like(x)
        for u in path:
            y[u] = 1
        x[start], x[goal] = 2, 3
        if kind != "tied" and not valid(x, y, d):
            raise ValueError("Tree label is not a single shortest route")
        seen.add(layout)
        rows.append((x, y, np.int32(d)))
        if len(rows) == count:
            xs = np.stack([r[0] for r in rows])
            ys = np.stack([r[1] for r in rows])
            ds = np.stack([r[2] for r in rows])
            return xs, ys, ds
    raise RuntimeError("Sample limit exceeded")


def neural_panels(count=64):
    seen = set()
    out = {}
    for (n, kind), seed in NEURAL_SEEDS.items():
        out[f"{n}_{kind}"] = panel(seed, seen, kind, count, n)
    return out


def d17_panels():
    """Rebuild the published D1.7 101x101 panels and check their digests."""
    seen = set()
    data = {}
    summary = {}
    for seed, kind in zip(D17_PANEL_SEEDS, KINDS):
        rows = d17_sample(seed, seen, kind, 128)
        hashed = digest(rows)
        if hashed != D17_PANEL_HASH[kind]:
            raise ValueError(f"D1.7 {kind} panel digest drifted")
        lengths = [int(y.sum()) - 1 for _, y in rows.reshape(-1, 2, 101, 101)]
        data[kind] = rows
        summary[kind] = dict(sha256=hashed, lengths=lengths)
    return data, summary
