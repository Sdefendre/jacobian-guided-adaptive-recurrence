"""Four new maze generators and an independent check of canonical labels."""

import random
import numpy as np

from jgar.maze import _bfs_shortest_path
from scripts.d16.data import digest, distances, key

FAMILIES = ("islands", "rooms", "slalom", "forks")
SIZES = {33: 128, 65: 32}
TOTAL = len(FAMILIES) * sum(SIZES.values())


def layout(n, kind, rng):
    if n < 17 or kind not in FAMILIES:
        raise ValueError("Bad panel configuration")
    g = np.zeros((n, n), np.uint8)
    g[1:-1, 1:-1] = 1
    start, goal = (1, 1), (n - 2, n - 2)
    if kind == "islands":
        for _ in range((n - 2) ** 2 // 25):
            i, j = rng.randint(1, n - 3), rng.randint(1, n - 3)
            g[
                i : min(n - 1, i + rng.randint(2, 4)),
                j : min(n - 1, j + rng.randint(2, 4)),
            ] = 0
    elif kind == "rooms":
        walls = list(range(6, n - 3, 6))
        g[walls, :] = 0
        g[:, walls] = 0
        edges = [0, *walls, n - 1]
        for wall in walls:
            for lo, hi in zip(edges, edges[1:]):
                g[wall, rng.sample(range(lo + 1, hi), 2)] = 1
                g[rng.sample(range(lo + 1, hi), 2), wall] = 1
    elif kind == "slalom":
        j = 3
        bottom = True
        while j < n - 2:
            g[1:-1, j] = 0
            gap = rng.randint(1, 3)
            if bottom:
                g[n - 1 - gap : n - 1, j] = 1
            else:
                g[1 : gap + 1, j] = 1
            bottom = not bottom
            j += rng.randint(2, 4)
        goal = (n - 2 if bottom else 1, n - 2)
    else:
        # Equal upper and lower branches separated by walls and short bridges.
        g.fill(0)
        i, j = n // 2, 1
        start, goal = (i, 1), (i, n - 2)
        while j <= n - 5:
            width = min(rng.randint(2, 5), n - 2 - j)
            depth = rng.randint(1, min(5, i - 1))
            end = j + width
            g[i - depth : i + depth + 1, [j, end]] = 1
            g[[i - depth, i + depth], j : end + 1] = 1
            g[i, end : min(n - 1, end + 3)] = 1
            j = end + 2
        g[i, min(j, n - 2) : n - 1] = 1
    g[start] = g[goal] = 1
    if rng.randrange(2):
        g, start, goal = g.T.copy(), start[::-1], goal[::-1]
    if rng.randrange(2):
        start, goal = goal, start
    return g, start, goal


def reference(grid, start, goal):
    cells = grid.tolist()
    path = _bfs_shortest_path(cells, start, goal)
    if path is None:
        return None
    ds = distances(cells, goal)
    if len(path) != ds[start] + 1:
        raise ValueError("Wrong distance")
    ties = 0
    for (i, j), step in zip(path, path[1:]):
        choices = [
            v
            for v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
            if ds.get(v) == ds[i, j] - 1
        ]
        if choices[0] != step:
            raise ValueError("Noncanonical path")
        ties += len(choices) > 1
    y = np.zeros_like(grid)
    for u in path:
        y[u] = 1
    return y, len(path) - 1, ties


def panel(n, kind, count, seed, seen):
    rng = random.Random(seed)
    rows = []
    for _ in range(100 * count):
        g, start, goal = layout(n, kind, rng)
        identity = key(g)
        if identity in seen:
            continue
        ref = reference(g, start, goal)
        if ref is None:
            continue
        seen.add(identity)
        g[start], g[goal] = 2, 3
        rows.append((g, *ref))
        if len(rows) == count:
            x, y, d, t = zip(*rows)
            return (
                np.stack(x),
                np.stack(y),
                np.array(d, np.int32),
                np.array(t, np.int32),
            )
    raise RuntimeError("Exhausted panel attempts")


def samples(cache=None, *, seed_base=122201, previous=None):
    seen = (
        set()
        if previous is None
        else {key(g) for x, _, _ in previous.values() for g in x}
    )
    info, batches = {}, {}
    for i, (n, count) in enumerate(SIZES.items()):
        groups = []
        for j, kind in enumerate(FAMILIES):
            seed = seed_base + len(FAMILIES) * i + j
            x, y, d, t = panel(n, kind, count, seed, seen)
            groups.append((x, y, d))
            name = f"{n}_{kind}"
            info[name] = dict(
                seed=seed,
                digest=digest(np.stack((x, y), 1)),
                lengths=d.tolist(),
                branching_steps=t.tolist(),
            )
            if cache:
                with (cache / (name + ".npz")).open("xb") as out:
                    np.savez_compressed(out, x=x, y=y, d=d, branching_steps=t)
        batches[n] = tuple(np.concatenate(arrays) for arrays in zip(*groups))
    return info, batches
