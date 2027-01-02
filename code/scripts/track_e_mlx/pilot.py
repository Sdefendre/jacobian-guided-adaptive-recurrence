"""Calibrate against PyTorch and time two MLX attention implementations."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx
import numpy as np

from .backend import PATHS, SETTINGS, Core, load, probe, stats, tangent, trial


def worst(a: mx.array, b: mx.array) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} != {b.shape}")
    diff = mx.max(mx.abs(a - b)).item()
    if not np.isfinite(diff):
        raise ValueError("non-finite discrepancy")
    return diff


def flip_suffix(x: mx.array) -> mx.array:
    return mx.concatenate([x[:, :128], -x[:, 128:]], axis=1)


def calibrate(core: Core, seed: int) -> tuple[list[dict], list[dict]]:
    """Check JVP on shared inputs and compare FD on a free-running trajectory."""
    w = core.w
    a = w["anchor"]
    h = a
    errors = []
    matches = []
    for t in range(6):
        g = core.residual(h, a)
        ref = w[f"h{t}"]
        check = {
            "seed": seed,
            "path": core.path,
            "step": t + 1,
            "g": worst(core.residual(ref, a), w[f"g{t}"]),
            "h_next": worst(h + g, w[f"h{t + 1}"]),
        }
        if t < 5:
            u = w[f"u{t}"]
            j = tangent(core, a, ref, u)
            k, r = stats(u, j)
            check.update(
                jvp=worst(j, w[f"w{t}"]),
                kappa=worst(k, w[f"k{t}"]),
                rho=worst(r, w[f"r{t}"]),
            )
            ek, er = probe("jvp", core, a, h, g)
            fk, fr = probe("fd", core, a, h, g)
            vals = [np.asarray(s).reshape(-1) for s in (ek, er, fk, fr)]
            if not all(v.size == 256 and np.isfinite(v).all() for v in vals):
                raise ValueError(f"invalid diagnostics at step {t + 1}")
            for idx, z in enumerate(zip(*vals, strict=True)):
                errors.append(
                    dict(
                        seed=seed,
                        path=core.path,
                        step=t + 1,
                        token=idx,
                        exact_k=float(z[0]),
                        exact_r=float(z[1]),
                        fd_k=float(z[2]),
                        fd_r=float(z[3]),
                    )
                )
        if t == 0:
            g2 = core.residual(flip_suffix(h), flip_suffix(a))
            j2 = tangent(core, flip_suffix(a), flip_suffix(h), flip_suffix(u))
            check.update(
                future_g=worst(g[:, :128], g2[:, :128]),
                future_jvp=worst(j[:, :128], j2[:, :128]),
            )
        h = h + g
        mx.eval(h)
        matches.append(check)
    return matches, errors


def ordering(seed: int, path: str, phase: str, index: int) -> list[tuple[str, int]]:
    """Rotate a new seeded shuffle every nine rounds for position balance."""
    modes = SETTINGS.copy()
    random.Random(f"{seed}-{path}-{phase}-{index // 9}").shuffle(modes)
    cut = index % 9
    return modes[cut:] + modes[:cut]


def measure(pathset: dict[str, Core], seed: int) -> list[dict]:
    rows = []
    for phase, count in [("warmup", 5), ("timed", 20)]:
        for rnd in range(count):
            paths = PATHS if (rnd + seed + (phase == "timed")) % 2 else PATHS[::-1]
            for path in paths:
                core = pathset[path]
                reference = None
                for slot, (mode, cadence) in enumerate(
                    ordering(seed, path, phase, rnd)
                ):
                    mx.random.seed(
                        100000 * seed
                        + 1000 * cadence
                        + 100 * int(phase == "timed")
                        + rnd
                    )
                    mx.synchronize()
                    start = time.perf_counter_ns()
                    output = trial(core, mode, cadence)
                    mx.eval(*output)
                    mx.synchronize()
                    dt = time.perf_counter_ns() - start
                    if dt <= 0 or not all(
                        np.isfinite(np.asarray(x)).all() for x in output
                    ):
                        raise ValueError(f"invalid trial {path}/{mode}/{cadence}/{rnd}")
                    final_hash = hashlib.sha256(
                        np.asarray(output[0]).tobytes()
                    ).hexdigest()
                    if reference is None:
                        reference = final_hash
                    if reference != final_hash:
                        raise ValueError(
                            f"final state changed for {path}/{mode}/{cadence}"
                        )
                    n = {0: 0, 1: 5, 2: 3}[cadence]
                    fields = {
                        "none": 0,
                        "fd": 2,
                        "jvp": 2,
                        "random_probe": 3,
                        "residual_only": 1,
                    }[mode]
                    if len(output) != 1 + n * fields:
                        raise ValueError(
                            f"incomplete diagnostics for {path}/{mode}/{cadence}"
                        )
                    rows.append(
                        dict(
                            path=path,
                            seed=seed,
                            phase=phase,
                            round=rnd,
                            slot=slot,
                            mode=mode,
                            cadence=cadence,
                            ns=dt,
                            steps=6,
                            probes=n,
                            fd_extra=n if mode == "fd" else 0,
                            jvp_calls=n if mode == "jvp" else 0,
                            final_hash=final_hash,
                        )
                    )
                    del output
    return rows


def table(file: Path, rows: list[dict]) -> None:
    with gzip.open(file, "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path, help="new directory for raw records")
    args = parser.parse_args()
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    info = {
        "host": mx.device_info()["device_name"],
        "macos": platform.mac_ver()[0],
        "mlx": version("mlx"),
        "numpy": version("numpy"),
        "python": sys.version.split()[0],
        "clock": "perf_counter_ns",
        "load": [os.getloadavg()],
    }
    checks, records, times = [], [], []
    try:
        cpu = json.loads((args.reference / "reference.json").read_text())
        for seed in (1, 2, 3):
            exported = load(args.reference, seed)
            both = {key: Core(exported, key) for key in PATHS}
            for path, core in both.items():
                matches, errors = calibrate(core, seed)
                checks.extend(matches)
                records.extend(errors)
                peak = max(
                    v
                    for row in matches
                    for k, v in row.items()
                    if k not in ("seed", "path", "step")
                )
                if peak > 1e-4:
                    raise ValueError(
                        f"parity failure for seed {seed} on {path}: {peak}"
                    )
            times.extend({"run": "local", **row} for row in measure(both, seed))
            info["load"].append(os.getloadavg())
            print(f"Completed seed {seed}", flush=True)
        config = {"cpu": cpu, "runs": {"local": info}}
        (folder / "environment.json").write_text(json.dumps(config, indent=2) + "\n")
    except BaseException:
        (folder / "exception.log").write_text(traceback.format_exc())
        raise
    finally:
        (folder / "parity.json").write_text(json.dumps(checks, indent=2) + "\n")
        if times:
            table(folder / "timings.csv.gz", times)
        if records:
            table(folder / "errors.csv.gz", records)


if __name__ == "__main__":
    main()
