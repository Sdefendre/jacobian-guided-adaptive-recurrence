"""Training and transfer examples. Neither distances nor traces enter search."""

import random
from pathlib import Path

import numpy as np
from jgar.maze import _bfs_shortest_path, _carve_spanning_maze

from scripts.d16.data import dataset, distances, key

BASE = Path(__file__).resolve().parents[3] / "experiments/d17"
SEEDS = tuple(range(91701, 91709))
KINDS = ("dfs", "prim", "tied")
N = 2000


def sample(seed, seen, kind, count):
    if kind in ("dfs", "prim"):
        return dataset(seed, seen, kind, count)
    if kind not in ("unique", "train_tied", "tied"):
        raise ValueError(kind)
    train = kind != "tied"
    n = 11 if train else 101
    rng = random.Random(seed)
    lengths = [2 + i % 7 for i in range(count)]
    rng.shuffle(lengths)
    result = []
    for _ in range(count * 250):
        # Random interior openings also allow tied paths of length two.
        g = _carve_spanning_maze(n, n, rng, 0 if train else 0.12)
        if train:
            rate = rng.uniform(0.12, 0.53)
            for row in g[1:-1]:
                for j in range(1, n - 1):
                    if not row[j] and rng.random() < rate:
                        row[j] = 1
        floor = [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v]
        start, goal = rng.sample(floor, 2)
        dist = distances(g, start)
        ways = {start: 1}
        for (r, c), d in dist.items():
            if d:
                ways[r, c] = min(
                    2,
                    sum(
                        ways[q]
                        for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                        if dist.get(q) == d - 1
                    ),
                )
        if train:
            choices = [
                u
                for u, d in dist.items()
                if d == lengths[len(result)]
                and ways[u] == (1 if kind == "unique" else 2)
            ]
            if not choices:
                continue
            goal = rng.choice(choices)
        elif ways[goal] != 2:
            continue
        x = np.array(g, np.uint8)
        layout = key(x)
        if layout in seen:
            continue
        path = _bfs_shortest_path(g, start, goal)
        if not path or len(path) != dist[goal] + 1:
            raise ValueError("Invalid reference route")
        y = np.zeros_like(x)
        for u in path:
            y[u] = 1
        x[start], x[goal] = 2, 3
        seen.add(layout)
        result.append((x.ravel(), y.ravel()))
        if len(result) == count:
            return np.array(result, np.uint8)
    raise RuntimeError("Sample limit exceeded")


def training(seed, seen, size=N):
    return np.concatenate(
        [
            sample(seed + 100, seen, "unique", size),
            sample(seed + 100 + 1000, seen, "train_tied", size),
        ]
    )


def valid(x, mask, d):
    """A connected route of d moves with exactly d+1 cells cannot contain detours."""
    if mask.sum() != d + 1 or np.any(mask[x == 0]):
        return False
    start = tuple(np.argwhere(x == 2)[0])
    goal = tuple(np.argwhere(x == 3)[0])
    return bool(mask[start] and distances(mask, start).get(goal) == d)
