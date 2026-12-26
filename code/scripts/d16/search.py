"""Adaptive categorical sampling of four logical updates. All registers start at zero."""

import argparse
import ctypes
import itertools
import json
import platform
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .data import BASE, SEEDS, dataset, digest
from .stop import fit_stop

RULES = np.array(
    [
        [
            e
            for e in itertools.product(range(4), range(4), range(4), range(2))
            if not (e[3] and e[int(slot >= 2)] == 2 + slot % 2)
        ]
        for slot in range(4)
    ],
    np.uint8,
)
SLOTS = np.arange(4)


class Engine:
    def __init__(self, d):
        lib = Path(d) / "score.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("core.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.fn = ctypes.CDLL(str(lib)).score
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.fn.argtypes = [ptr, integer, ptr, integer, integer, ptr]
        self.fn.restype = integer
        self.scores = 0

    def __call__(self, x, actions, cap=32):
        x = np.ascontiguousarray(x, np.uint8)
        actions = np.asarray(actions)
        if (
            actions.ndim != 2
            or actions.shape[1] != 4
            or np.any((actions < 0) | (actions >= 112))
            or cap < 1
        ):
            raise ValueError("Invalid actions or cap")
        self.scores += len(actions) * len(x)
        rules = np.ascontiguousarray(RULES[SLOTS, actions])
        if x.shape[1:] != (2, 121) or rules.shape[1:] != (4, 4):
            raise ValueError("Invalid dimensions")
        y = np.empty((len(actions), len(x)), np.float32)
        if self.fn(
            x.ctypes.data, len(x), rules.ctypes.data, len(actions), cap, y.ctypes.data
        ):
            raise ValueError("Invalid program or grid")
        return y


def credit(f1):
    hits = f1 == 1
    if hits.all(1).any():
        w = hits.all(1).astype(float)
    elif hits.any():
        w = (hits / hits.sum(0).clip(min=1)).sum(1) * (1.0 + hits.sum(1)) ** 2
    else:
        z = f1**16
        w = (z / z.sum(0).clip(min=1)).sum(1)
    return torch.tensor(w / max(w.sum(), 1e-10), dtype=torch.float32)


def validate(eng, rows, candidates):
    """Eliminate candidates in blocks, preserving enumeration order."""
    for i in range(0, len(rows), 128):
        if not len(candidates):
            return None
        candidates = candidates[(eng(rows[i : i + 128], candidates) == 1).all(1)]
    return candidates[0] if len(candidates) else None


def fit(seed, rows, eng, adaptive, limit=128, size=8192):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    z = torch.nn.Parameter(torch.randn(4, 112) * 0.1)
    opt = torch.optim.Adam([z], lr=0.5)
    tried = set()
    pairs = np.array(list(itertools.product(range(112), repeat=2)))

    def finish(action, method):
        hits = int((eng(rows, action[None]) == 1).sum())
        return dict(
            method=method,
            rounds=step,
            samples=step * size,
            pairs=len(tried),
            completions=len(tried) * len(pairs),
            grid_scores=eng.scores - initial,
            actions=action.tolist(),
            rule=RULES[SLOTS, action].tolist(),
            training_hits=hits,
            search_seconds=round(time.perf_counter() - start, 4),
        )

    initial = eng.scores
    for step in range(1, limit + 1):
        ps = z.softmax(1) * 0.45 + 0.55 / 112
        idx = torch.multinomial(ps, size, replacement=True)
        a = idx.T.numpy()
        x = rows[rng.choice(len(rows), 16, replace=False)]
        score = eng(x, a)
        if adaptive:
            weights = credit(score)
            loss = -(z.log_softmax(1).gather(1, idx) * weights).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        direct = validate(eng, rows, a[(score == 1).all(1)])
        if direct is not None:
            return finish(direct, "direct")
        order = np.argsort((score == 1).mean(1) + score.mean(1))[::-1]
        proposals = 0
        for j in order[:1024]:
            pair = tuple(a[j, :2])
            if pair in tried:
                continue
            tried.add(pair)
            cand = np.empty((len(pairs), 4), dtype=int)
            cand[:, :2] = pair
            cand[:, 2:] = pairs
            cand = cand[eng(x[:1], cand).ravel() == 1]
            if len(cand):
                matched = validate(eng, rows, cand[(eng(x[1:], cand) == 1).all(1)])
                if matched is not None:
                    return finish(matched, "conditional")
            proposals += 1
            if proposals == 8:
                break
    return finish(z.detach().argmax(1).numpy(), "cap")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "fits.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh --out to avoid replacing frozen fits.")
    torch.set_num_threads(1)
    seen = set()
    results = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as d:
        eng = Engine(d)
        for seed in SEEDS:
            rows = dataset(seed + 100, seen)
            for name in ("adaptive", "frozen"):
                run = fit(seed, rows, eng, name == "adaptive")
                print(seed, name, run, flush=True)
                t = time.perf_counter()
                stop = fit_stop(rows, run["rule"], seed + 200)
                print("stops", stop, flush=True)
                results.append(
                    dict(
                        seed=seed,
                        arm=name,
                        training_sha256=digest(rows),
                        **run,
                        stop=stop,
                        stop_seconds=round(time.perf_counter() - t, 4),
                    )
                )
    with args.out.open("x") as f:
        json.dump(
            dict(
                python=platform.python_version(),
                torch=torch.__version__,
                numpy=np.__version__,
                arch=platform.machine(),
                seconds=round(time.perf_counter() - start, 4),
                runs=results,
            ),
            f,
            indent=2,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
