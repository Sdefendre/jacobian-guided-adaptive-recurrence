"""Synchronous caller timing with mask, tick and work checks after the clock."""

import os
import platform
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from scripts.d22.models import PINS
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import grade, correct
from .data import CELLS, request
from .router import FIXED, POLICIES


def environment(solve):
    return dict(
        format_version=2,
        device=solve.base.gpu[33].name,
        cores=os.cpu_count(),
        os=platform.mac_ver()[0],
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        pins=PINS,
        load=os.getloadavg(),
    )


def order(offset, calibration=False):
    policies = FIXED if calibration else POLICIES
    row = range(5) if calibration else (0, 1, 5, 2, 4, 3)
    n = len(policies)
    return [[policies[(j + offset + r) % n] for j in row] for r in range(n)]


def warmup(solve, batch, fit, policies):
    _, route, opts = fit
    for cell, (_, workers) in CELLS.items():
        data = request(batch, cell)
        x = tuple(v[0] for v in data)
        refs = targets(data)
        for policy in policies:
            _, output = solve(policy, x, workers, route, opts["square_stay"])
            if not correct(grade(output, data), refs):
                raise ArithmeticError(f"Warmup failed for {cell} {policy}")
            del output


def check_times(row, rounds, gpu, archived):
    """Each synchronous request runs at most one command per side, in sequence."""
    wall, device = row["wall_ns"], row["device_ns"]
    commands = row.get("command_ns")
    if len(wall) != rounds or len(device) != rounds:
        raise ValueError("Missing request times")
    if not archived and (not isinstance(commands, list) or len(commands) != rounds):
        raise ValueError("Missing per-command times")
    for i, (elapsed, total) in enumerate(zip(wall, device, strict=True)):
        if (
            type(elapsed) is not int
            or elapsed <= 0
            or type(total) is not int
            or not 0 <= total <= elapsed
            or (total > 0) != any(gpu)
        ):
            raise ValueError("Invalid synchronous device or wall time")
        if archived:
            continue
        pair = commands[i]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                type(ns) is not int or (ns <= 0 if count else ns != 0)
                for ns, count in zip(pair, gpu, strict=True)
            )
            or sum(pair) != total
        ):
            raise ValueError("Invalid per-command timing")


def valid_work(side, gpu_cases):
    counts = (
        "n",
        "exact",
        "timely",
        "timeouts",
        "rounds",
        "columns",
        "extra_columns",
        "gpu_cases",
        "gpu_columns",
    )
    if any(type(side.get(k)) is not int for k in counts):
        return False
    gpu = side["gpu_columns"]
    cpu = side["columns"] - gpu
    cpu_cases = side["n"] - gpu_cases
    # Each solved maze advances mass at least once on its assigned device.
    return (
        side["metal"] is (gpu_cases > 0)
        and side["gpu_cases"] == gpu_cases
        and (gpu >= gpu_cases if gpu_cases else gpu == 0)
        and (cpu >= cpu_cases if cpu_cases else cpu == 0)
        and side["extra_columns"] == 0
        and 0 <= side["max_drift"] <= 0.01
    )


def check_trials(rows, refs, rotations, selection=None, *, archived=False):
    """Recompute policy medians. A duplicate Adaptive call must preserve its work."""
    policies = FIXED if selection is None else POLICIES
    if set(rows) != set(policies) or selection is not None and selection not in FIXED:
        raise ValueError("Missing policy or invalid selection")
    ms = {}
    for k in policies:
        row = rows[k]
        tag = selection if k == "adaptive" else k
        sides = row["sides"]
        counts = [r["n"] for r in refs]
        gpu = [
            counts[0] if tag in ("metal", "forward") else 0,
            counts[1]
            if tag in ("metal", "reverse")
            else counts[1] // 2
            if tag == "half"
            else 0,
        ]
        check_times(row, len(rotations), gpu, archived)
        if (
            row["choice"] != tag
            or not correct(sides, refs)
            or any(not valid_work(r, n) for r, n in zip(sides, gpu, strict=True))
        ):
            raise ValueError(f"Invalid timing or output for {k}")
        if k == "adaptive" and sides != rows[tag]["sides"]:
            raise ValueError("Adaptive work differs from chosen fixed control")
        ms[k] = median(row["wall_ns"]) / 1e6
    return ms


def checkpoints(out, cache):
    """Every run gets a fresh directory even when panels are not requested."""
    folder = cache if cache is not None else out.with_name(out.name + ".blocks")
    folder.mkdir()
    return folder


def measure(solve, batch, fit, cell, rotations, selection=None, *, checkpoint):
    seed, route, opts = fit
    model = opts["square_stay"]
    data = request(batch, cell)
    refs = targets(data)
    x = tuple(v[0] for v in data)
    _, workers = CELLS[cell]
    rows = {}
    load = os.getloadavg()[0]
    block = dict(
        seed=seed, cell=cell, load=load, refs=refs, order=rotations, trials=rows
    )
    attempt = {}
    try:
        for rep, rotation in enumerate(rotations):
            for k in rotation:
                attempt = dict(stage="dispatch", round=rep, policy=k)
                start = perf_counter_ns()
                tag, output = solve(k, x, workers, route, model)
                elapsed = perf_counter_ns() - start
                attempt.update(stage="grade", choice=tag, wall_ns=elapsed)
                row = rows.setdefault(
                    k, dict(choice=tag, wall_ns=[], device_ns=[], command_ns=[])
                )
                row["wall_ns"].append(elapsed)
                commands = [round(y.device * 1e9) for y in output]
                row["command_ns"].append(commands)
                row["device_ns"].append(sum(commands))
                scores = grade(output, data)
                for result, score in zip(output, scores, strict=True):
                    n = score["n"] if result.device else 0
                    if tag == "half":
                        n //= 2
                    score["gpu_cases"] = n
                    columns = result.stats[:, 0]
                    if (columns != np.floor(columns)).any():
                        raise ValueError("Fractional solver work")
                    score["gpu_columns"] = int(columns[len(result.ticks) - n :].sum())
                del output, result
                attempt.update(stage="compare", sides=scores)
                if tag != row["choice"] or row.setdefault("sides", scores) != scores:
                    raise ArithmeticError(
                        f"Unstable choice or output {seed} {cell} {k}"
                    )
        attempt = dict(stage="validate")
        block["ms"] = check_trials(rows, refs, rotations, selection)
    except (Exception, KeyboardInterrupt) as exc:
        if attempt.get("stage") == "dispatch":
            attempt["wall_ns"] = perf_counter_ns() - start
        attempt.update(error=type(exc).__name__, message=str(exc))
        if hasattr(exc, "failures"):
            attempt.update(failures=exc.failures, rejected_seconds=exc.seconds)
        save(checkpoint, dict(block, status="failed", failure=attempt))
        raise
    save(checkpoint, block)
    return block
