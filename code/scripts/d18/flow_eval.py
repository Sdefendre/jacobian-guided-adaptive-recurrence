"""Out-of-sample checks for published neural readouts. No fitting."""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest
from scripts.d17.data import training, valid

from .data import KINDS, d17_panels, neural_panels, panel
from .flow import ARMS, ROOT, SEEDS, excluded, restore


class Router:
    def __init__(self, d):
        lib = Path(d) / "route.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("flow.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.run = ct.CDLL(str(lib)).route
        p, i = ct.c_void_p, ct.c_int
        self.run.argtypes = [p, i, i, i, p, p, p, p, p]
        self.run.restype = i

    def __call__(self, x, readout):
        x = np.ascontiguousarray(x, np.uint8)
        source = readout["source"]
        w = np.ascontiguousarray(readout["write"], np.int32)
        s = np.ascontiguousarray(readout["scores"], np.float64)
        b = np.ascontiguousarray(readout["bearing"], np.float64)
        if (
            x.ndim != 3
            or not 1 <= x.shape[1] == x.shape[2] <= 1024
            or source not in (2, 3)
            or w.shape != (3,)
            or s.shape != (3, 3)
            or b.shape != (4,)
            or (w < 0).any()
            or (w > 2).any()
            or not np.isfinite(s).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Bad tokens or readout")
        masks = np.zeros_like(x)
        ticks = np.zeros((len(x), 2), np.int32)
        if self.run(
            x.ctypes.data,
            x.shape[1],
            len(x),
            source,
            w.ctypes.data,
            s.ctypes.data,
            b.ctypes.data,
            masks.ctypes.data,
            ticks.ctypes.data,
        ):
            raise ValueError("Missing endpoint")
        return masks, ticks


def interventions(r):
    b = np.array(r["bearing"])
    rev = b.copy()
    rev[np.argsort(b)] = np.sort(b)[::-1]
    return dict(
        constant=dict(r, write=[0] * 3),
        reverse=dict(r, bearing=rev),
        no_pair=dict(r, scores=np.zeros((3, 3))),
    )


def counts(pred, y, ds):
    exact = (pred == y).all((1, 2))
    result = dict(exact=int(exact.sum()), n=len(exact))
    for d in (8, 16):
        long = ds > d
        result[f"gt{d}"] = [int(exact[long].sum()), int(long.sum())]
    return result


def hard(router, r, grids):
    x, y, ds = grids
    mask, t = router(x, r)
    single = sum(
        np.array_equal(m, label) or valid(g, m, int(d))
        for g, m, label, d in zip(x, mask, y, ds)
    )
    return dict(
        **counts(mask, y, ds),
        single=int(single),
        wave=int(t[:, 0].sum()),
        walk=int(t[:, 1].sum()),
    )


def soft(model, grids):
    x, y, ds = grids
    pred = model.soft(torch.from_numpy(x.reshape(len(x), -1)), 4 * x.shape[1])
    if not torch.isfinite(pred).all():
        raise ValueError("Nonfinite soft output")
    return counts((pred.numpy() > 0.5).reshape(y.shape), y, ds)


def unpack(rows, n):
    x, y = rows.reshape(-1, 2, n, n).transpose(1, 0, 2, 3)
    return x, y, y.sum((1, 2)).astype(int) - 1


def fresh():
    seen = set()
    panels = {}
    for n in (21, 31, 101):
        for name in KINDS:
            seed = 98401 + len(panels)
            panels[f"{n}_{name}"] = panel(seed, seen, name, 128 if n == 101 else 64, n)
    return panels


def passed(row):
    expected = {f"{n}_{kind}" for n in (21, 31, 101) for kind in KINDS}
    if row["train"]["exact"] != 4000 or row["fresh"].keys() != expected:
        return False
    for k, v in row["fresh"].items():
        if v["n"] != (128 if k.startswith("101_") else 64):
            return False
        if k.startswith("101_"):
            if v["exact"] <= 0.9 * v["n"]:
                return False
        elif any(v[key][0] <= 0.9 * v[key][1] for key in ("gt8", "gt16")):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "flow.json")
    parser.add_argument("--out", type=Path, default=ROOT / "flow-transfer.json")
    parser.add_argument(
        "--cache", type=Path, help="Existing training cache. Also saves the new panels."
    )
    args = parser.parse_args()
    raw = args.fits.read_bytes()
    fits = json.loads(raw)["runs"]
    if args.out.exists() or [(r["seed"], r["arm"]) for r in fits] != [
        (s, a) for s in SEEDS for a in ARMS
    ]:
        parser.error("Require a full frozen study and a fresh output")
    torch.set_num_threads(1)
    start = time.perf_counter()
    panels = fresh()
    old = neural_panels()
    large, _ = d17_panels()
    old.update({f"101_{k}": unpack(v, 101) for k, v in large.items()})
    summary = {}
    for k, (x, y, ds) in panels.items():
        summary[k] = dict(digest=digest(np.stack([x, y], axis=1)), lengths=ds.tolist())
        if args.cache:
            with (args.cache / f"fresh_{k}.npz").open("xb") as f:
                np.savez_compressed(f, x=x, y=y, d=ds)
    seen = excluded() if not args.cache else set()
    results = []
    with tempfile.TemporaryDirectory() as d:
        router = Router(d)
        for run in fits:
            seed, arm = run["seed"], run["arm"]
            if arm == ARMS[0]:
                rows = (
                    np.load(args.cache / f"train_{seed}.npy")
                    if args.cache
                    else training(seed, seen)
                )
            if digest(rows) != run["sha256"]:
                raise ValueError("Training digest mismatch")
            model = restore(run)
            r = model.readout()
            if (
                r["source"] != run["readout"]["source"]
                or r["write"] != run["readout"]["write"]
            ):
                raise ValueError("Changed readout")
            np.testing.assert_allclose(r["scores"], run["readout"]["scores"], atol=1e-5)
            t = time.perf_counter()
            row = dict(
                seed=seed,
                arm=arm,
                train=hard(router, r, unpack(rows, 11)),
                fresh={k: hard(router, r, g) for k, g in panels.items()},
                previous={k: hard(router, r, g) for k, g in old.items()},
            )
            row["hard_seconds"] = round(time.perf_counter() - t, 4)
            t = time.perf_counter()
            row["soft"] = {
                k: soft(model, g) for k, g in panels.items() if not k.startswith("101_")
            }
            row["soft_seconds"] = round(time.perf_counter() - t, 4)
            row["controls"] = {
                name: {
                    k: hard(router, alt, g)
                    for k, g in panels.items()
                    if k.startswith("101_")
                }
                for name, alt in interventions(r).items()
            }
            row["passed"] = passed(row)
            print(
                seed,
                arm,
                row["passed"],
                row["train"]["exact"],
                [v["exact"] for v in row["fresh"].values()],
                flush=True,
            )
            results.append(row)
    with args.out.open("x") as f:
        json.dump(
            dict(
                fits_sha256=hashlib.sha256(raw).hexdigest(),
                panels=summary,
                runs=results,
                seconds=round(time.perf_counter() - start, 4),
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
