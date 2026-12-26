"""Independent train and test generators. Only tokens and final masks go to fitting."""

from __future__ import annotations

import hashlib
import random
from collections import deque
from pathlib import Path

import numpy as np
from jgar.maze import _bfs_shortest_path, _carve_spanning_maze

BASE = Path(__file__).resolve().parents[3] / "experiments/d16"
SEEDS = tuple(range(91601, 91609))


def prim(n: int, rng: random.Random) -> list[list[int]]:
    cells = [[0] * n for _ in range(n)]
    frontier = []

    def add(r, c):
        cells[r][c] = 1
        for i, j in ((r + 2, c), (r - 2, c), (r, c + 2), (r, c - 2)):
            if 0 < i < n - 1 and 0 < j < n - 1 and not cells[i][j]:
                frontier.append((r, c, i, j))

    add(rng.randrange(1, n - 1, 2), rng.randrange(1, n - 1, 2))
    while frontier:
        r, c, i, j = frontier.pop(rng.randrange(len(frontier)))
        if not cells[i][j]:
            cells[(r + i) // 2][(c + j) // 2] = 1
            add(i, j)
    return cells


def distances(g: list[list[int]], start: tuple[int, int]) -> dict:
    n = len(g)
    todo = deque([start])
    dist = {start: 0}
    while todo:
        r, c = todo.popleft()
        for i, j in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= i < n and 0 <= j < n and g[i][j] and (i, j) not in dist:
                dist[i, j] = dist[r, c] + 1
                todo.append((i, j))
    return dist


def key(g: np.ndarray) -> bytes:
    layout = g != 0
    return min(
        f.tobytes() for j in range(4) for r in [np.rot90(layout, j)] for f in (r, r.T)
    )


def dataset(
    seed: int, seen: set[bytes], kind: str = "train", count: int = 4000
) -> np.ndarray:
    """Balanced short DFS examples, or two uniformly sampled endpoints on a fresh tree."""
    if kind not in ("train", "dfs", "prim"):
        raise ValueError(kind)
    training = kind == "train"
    n = 11 if training else 101
    rng = random.Random(seed)
    targets = [2 + i % 7 for i in range(count)]
    rng.shuffle(targets)
    rows = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > 100 * count:
            raise ValueError("Sampling failed")
        g = (
            prim(n, rng)
            if kind == "prim"
            else _carve_spanning_maze(n, n, rng, 0.05 if training else 0.0)
        )
        points = [(r, c) for r, row in enumerate(g) for c, u in enumerate(row) if u]
        s, t = rng.sample(points, 2)
        d = distances(g, s)
        if training:
            choices = [u for u, v in d.items() if v == targets[len(rows)]]
            if not choices:
                continue
            t = rng.choice(choices)
        back = distances(g, t)
        union = {u for u in d if d[u] + back[u] == d[t]}
        if len(union) != d[t] + 1:
            if training:
                continue
            raise ValueError("Tree has a tie")
        path = _bfs_shortest_path(g, s, t)
        if not path or set(path) != union:
            raise ValueError("Bad reference")
        x = np.asarray(g, np.uint8)
        layout = key(x)
        if layout in seen:
            continue
        seen.add(layout)
        y = np.zeros_like(x)
        for u in path:
            y[u] = 1
        x[s], x[t] = 2, 3
        rows.append((x.ravel(), y.ravel()))
    return np.asarray(rows, np.uint8)


def digest(rows: np.ndarray) -> str:
    return hashlib.sha256(rows.tobytes()).hexdigest()
