"""Evaluate all paired checkpoints. No fitting or transfer-based model selection."""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from scripts.d16.data import digest
from scripts.d17.data import valid

from .data import KINDS, panel
from .soft_writer import ARMS, ROOT, ROUTE_TEMP, SEEDS, WRITE_TEMP, splits

MODES = ("soft", "hard")
CONTROLS = ("constant", "reverse")


def readout(weights, mode):
    if mode not in MODES + CONTROLS:
        raise ValueError(mode)
    a, w, b = [np.array(weights[k], np.float64) for k in ("writer", "pairs", "compass")]
    if a.shape != (3, 3) or w.shape != (3, 3) or b.shape != (4,):
        raise ValueError("Malformed weights")
    if not all(np.isfinite(v).all() for v in (a, w, b)):
        raise ValueError("Non-finite weights")
    if mode == "soft":
        f = np.exp((a - a.max(1, keepdims=True)) / WRITE_TEMP)
        f /= f.sum(1, keepdims=True)
    else:
        f = np.eye(3)[a.argmax(1)]
        if mode == "constant":
            f[:] = [1, 0, 0]
        if mode == "reverse":
            b = -b
    return f, w - w.T, b


class Engine:
    def __init__(self, folder):
        library = Path(folder) / "soft_writer.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("soft_writer.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        self.run = ct.CDLL(str(library)).predict
        p, i = ct.c_void_p, ct.c_int
        self.run.argtypes = [p, i, i, p, p, p, ct.c_double, p, p]
        self.run.restype = i

    def __call__(self, x, weights, mode):
        x = np.ascontiguousarray(x, dtype=np.uint8)
        if (
            x.ndim != 3
            or not 3 <= x.shape[1] == x.shape[2] <= 1024
            or not 0 < len(x) <= 2**31 - 1
            or (x > 3).any()
            or x[:, [0, -1]].any()
            or x[:, :, [0, -1]].any()
            or any(((x == k).sum((1, 2)) != 1).any() for k in (2, 3))
        ):
            raise ValueError("Require bordered grids with one start and one goal")
        f, w, b = readout(weights, mode)
        out = np.zeros_like(x)
        certified = np.zeros(len(x), dtype=np.uint8)
        if self.run(
            x.ctypes.data,
            len(x),
            x.shape[1],
            f.ctypes.data,
            w.ctypes.data,
            b.ctypes.data,
            ROUTE_TEMP if mode == "soft" else 0.0,
            out.ctypes.data,
            certified.ctypes.data,
        ):
            raise ValueError("Expected connected endpoints")
        return out, int(certified.sum())


def grade(engine, x, y, weights, mode):
    out, certified = engine(x, weights, mode)
    correct = (out == y).all((1, 2))
    n = len(x)
    result = dict(exact=int(correct.sum()), n=n)
    if mode == "soft":
        result["full_propagation"] = n - certified
    if x.shape[1] == 101:
        result["valid"] = result["exact"] + sum(
            int(valid(x[i], out[i], int(y[i].sum()) - 1))
            for i in np.flatnonzero(~correct)
        )
    elif x.shape[1] != 11:
        lengths = y.sum((1, 2)) - 1
        for cutoff in (8, 16):
            keep = lengths > cutoff
            result[f"gt{cutoff}"] = dict(
                exact=int(correct[keep].sum()), n=int(keep.sum())
            )
    return result


def passed(train, panels):
    if train["exact"] != 4000 or train["n"] != 4000:
        return False
    for side in (21, 31, 101):
        for kind in KINDS:
            p = panels[f"{side}_{kind}"]
            tests = [p] if side == 101 else [p["gt8"], p["gt16"]]
            if any(t["n"] == 0 or 10 * t["exact"] <= 9 * t["n"] for t in tests):
                return False
    return True


def generate(cache):
    seen = set()
    for i, (side, kind) in enumerate((s, k) for s in (21, 31, 101) for k in KINDS):
        name, seed = f"{side}_{kind}", 99501 + i
        x, y, d = panel(seed, seen, kind, 128 if side == 101 else 64, side)
        if not np.array_equal(y.sum((1, 2)), d + 1):
            raise ValueError("Length and reference disagree")
        rows = np.stack([x, y], 1)
        if cache:
            np.save(cache / name, rows)
        yield (
            name,
            x,
            y,
            dict(seed=seed, sha256=digest(rows), n=len(x), max_moves=int(d.max())),
        )


def evaluate(engine, raw, train_cache, panel_cache):
    runs = json.loads(raw)["runs"]
    if [(r["seed"], r["arm"]) for r in runs] != [(s, a) for s in SEEDS for a in ARMS]:
        raise ValueError("Expected all eight pairs in protocol order")
    if train_cache:
        data = ((s, np.load(train_cache / f"train_{s}.npy")) for s in SEEDS)
    else:
        data = splits()
    results = []
    for i, (seed, rows) in enumerate(data):
        x, y = rows.reshape(4000, 2, 11, 11).transpose(1, 0, 2, 3)
        for run in runs[2 * i : 2 * i + 2]:
            if seed != run["seed"] or digest(rows) != run["sha256"]:
                raise ValueError("Training array mismatch")
            record = dict(seed=seed, arm=run["arm"])
            for mode in MODES:
                train = grade(engine, x, y, run["weights"], mode)
                record[mode] = dict(train=train, panels={})
            print(
                seed,
                run["arm"],
                *(record[m]["train"]["exact"] for m in MODES),
                flush=True,
            )
            results.append(record)
    metadata = {}
    for name, x, y, summary in generate(panel_cache):
        metadata[name] = summary
        for r, run in zip(results, runs):
            for mode in MODES:
                r[mode]["panels"][name] = grade(engine, x, y, run["weights"], mode)
            if x.shape[1] == 101:
                for mode in CONTROLS:
                    r.setdefault(mode, {})[name] = grade(
                        engine, x, y, run["weights"], mode
                    )
        print(name, *(r["soft"]["panels"][name]["exact"] for r in results), flush=True)
    for r in results:
        for mode in MODES:
            r[mode]["passed"] = passed(r[mode]["train"], r[mode]["panels"])
    return dict(
        fits_sha256=hashlib.sha256(raw).hexdigest(), panels=metadata, runs=results
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "fits.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results.json")
    parser.add_argument("--train-cache", type=Path)
    parser.add_argument("--panel-cache", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh result file")
    if args.panel_cache:
        args.panel_cache.mkdir()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        result = evaluate(
            Engine(tmp), args.fits.read_bytes(), args.train_cache, args.panel_cache
        )
    result["seconds"] = round(time.perf_counter() - start, 4)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
