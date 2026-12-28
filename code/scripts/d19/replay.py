"""Record illustrative traces after scoring. Check both against compiled execution."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import torch

from scripts.d16.data import digest, distances
from scripts.d18.flow_eval import Router
from .engine import Engine
from .evaluate import panels, verify
from .fit import ROOT
from .gate import local, table

EXAMPLES = ("31_tied", "101_tied", "31_dfs", "21_dfs")


def record(k, data, fit, engine, baseline):
    x, y, ds = data
    index = int(ds.argmin() if k == "21_dfs" else ds.argmax())
    grid = x[index]
    n = len(grid)
    r = fit["route"]
    if r["source"] != 3:
        raise ValueError("Expected learned goal orientation")
    goal = tuple(map(int, np.argwhere(grid == 3)[0]))
    start = tuple(map(int, np.argwhere(grid == 2)[0]))
    depth = distances(grid.tolist(), goal)
    wave = np.zeros_like(grid, dtype=int)
    cycle = [0, r["write"][0], r["write"][r["write"][0]]]
    for u, d in depth.items():
        wave[u] = d + 1

    # Independent reconstruction from first arrival times. Restrict routing
    # and halt features to the symbols that have appeared at this tick.
    def symbol(u, t):
        return cycle[depth[u] % 3] if u in depth and depth[u] < t else -1

    w = fit["local"]["weights"]
    logits = (local() @ torch.tensor(w, dtype=torch.float64)).tolist()
    obs = []
    path = [start]
    u = start
    for t in range(1, 2 * n * n + 2):
        a = symbol(u, t)
        flags = 0
        best = 0
        dest = u
        for j, (i, h) in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
            v = (u[0] + i, u[1] + h)
            b = symbol(v, t)
            if b < 0:
                continue
            flags |= 1 << b
            if a >= 0:
                z = r["scores"][a][b] + r["bearing"][j]
                if z > best:
                    best, dest = z, v
        obs.append(8 * (a + 1) + flags)
        if logits[obs[-1]] > 0:
            break
        if dest != u:
            u = dest
            path.append(u)
    mask, stop = engine(grid[None], r, gate=table(w))
    old, phases = baseline(grid[None], r)
    if (
        len(obs) != stop[0]
        or len(path) != ds[index] + 1
        or len(obs) != 2 * len(path) - 1
        or phases[0, 0] != wave.max() + 1
        or phases[0, 1] != len(path)
        or set(path) != set(zip(*np.nonzero(y[index])))
        or not np.array_equal(mask[0], y[index])
        or not np.array_equal(old, mask)
    ):
        raise ValueError("Replay disagrees with frozen results")
    return dict(
        name=k,
        index=index,
        n=n,
        wave=wave.flatten().tolist(),
        obs=obs,
        path=[int(i * n + j) for i, j in path],
        logits=[round(z, 3) for z in logits],
        oldWave=int(phases[0, 0]),
        end=int(phases.sum()),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "replay.html")
    args = parser.parse_args()
    raw = (ROOT / "fits.json").read_bytes()
    fit = verify(raw)[0]
    study = json.loads((ROOT / "transfer.json").read_bytes())
    if hashlib.sha256(raw).hexdigest() != study["fits_sha256"]:
        raise ValueError("Wrong fits")
    if not args.cache:
        fresh, _ = panels()
    results = []
    with tempfile.TemporaryDirectory() as d:
        engine, baseline = Engine(d), Router(d)
        for k in EXAMPLES:
            if args.cache:
                with np.load(args.cache / f"fresh_{k}.npz") as f:
                    data = f["x"], f["y"], f["d"]
            else:
                data = fresh[k]
            info = study["panels"][k]
            if (
                digest(np.stack(data[:2], 1)) != info["digest"]
                or data[2].tolist() != info["lengths"]
            ):
                raise ValueError("Expected frozen panel")
            results.append(record(k, data, fit, engine, baseline))
    template = Path(__file__).with_name("replay.template.html").read_text()
    with args.out.open("x") as f:
        f.write(
            template.replace(
                "/* RECORDINGS */", json.dumps(results, separators=(",", ":"))
            )
        )


if __name__ == "__main__":
    main()
