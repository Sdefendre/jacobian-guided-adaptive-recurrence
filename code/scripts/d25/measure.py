"""Time complete live calls, then validate and checkpoint each balanced block."""

import os
from time import perf_counter_ns

import numpy as np

from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from .design import POLICIES, decisions
from .dispatch import dispatch


def gpu_counts(k, n):
    if k == "metal":
        return n, 128
    if k in ("forward", "sequential", "forward8"):
        return n, 0
    if k == "reverse":
        return 0, 128
    if k in ("half", "half8"):
        return 0, 64
    if k == "share8":
        return n // 2, 0
    if k in ("cpu", "cpu8"):
        return 0, 0
    raise ValueError("Unknown assignment")


def check_times(row, counts, *, archived):
    """Commands run serially, even when CPU work overlaps them."""
    wall, device = row["wall_ns"], row["device_ns"]
    commands = row.get("command_ns")
    if any(not isinstance(v, list) or len(v) != 10 for v in (wall, device)):
        raise ValueError("Missing request times")
    if not archived and (not isinstance(commands, list) or len(commands) != 10):
        raise ValueError("Missing per-command times")
    for i, (elapsed, total) in enumerate(zip(wall, device, strict=True)):
        if (
            type(elapsed) is not int
            or elapsed <= 0
            or type(total) is not int
            or not 0 <= total <= elapsed
            or (total > 0) != any(counts)
        ):
            raise ValueError("Invalid synchronous device or wall time")
        if archived:
            continue
        pair = commands[i]
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(
                type(ns) is not int or (ns <= 0 if g else ns != 0)
                for ns, g in zip(pair, counts, strict=True)
            )
            or sum(pair) != total
        ):
            raise ValueError("Invalid per-command timing")


def check_work(side, n, g):
    fields = (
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
    if any(type(side.get(k)) is not int for k in fields):
        raise ValueError("Expected integer work counts")
    gpu = side["gpu_columns"]
    cpu = side["columns"] - gpu
    if (
        side["metal"] is not bool(g)
        or side["gpu_cases"] != g
        or side["extra_columns"] != 0
        or type(side["max_drift"]) not in (int, float)
        or not 0 <= side["max_drift"] <= 0.01
        or (gpu < g if g else gpu != 0)
        or (cpu < n - g if n > g else cpu != 0)
    ):
        raise ValueError("Invalid device work")


def check_trials(trials, refs, *, archived=False):
    """Verify work by device and compare each unsplit side with a pure control."""
    if set(trials) != set(POLICIES) or len(refs) != 2 or refs[1]["n"] != 128:
        raise ValueError("Incomplete strategies or inputs")
    for k, row in trials.items():
        sides = row["sides"]
        counts = gpu_counts(k, refs[0]["n"])
        check_times(row, counts, archived=archived)
        if not correct(sides, refs):
            raise ValueError(f"Invalid answer for {k}")
        for j, (s, g) in enumerate(zip(sides, counts, strict=True)):
            n = refs[j]["n"]
            check_work(s, n, g)
            if g in (0, n):
                control = "metal" if g else "cpu"
                if s != trials[control]["sides"][j]:
                    raise ValueError(f"Unmatched device work for {k}")
            else:
                # Full controls also processed every maze omitted from each split.
                gpu = s["gpu_columns"]
                cpu = s["columns"] - gpu
                if (
                    gpu + n - g > trials["metal"]["sides"][j]["columns"]
                    or cpu + g > trials["cpu"]["sides"][j]["columns"]
                ):
                    raise ValueError(f"Split work exceeds full device controls for {k}")
    if trials["half"]["sides"] != trials["half8"]["sides"]:
        raise ValueError("Half split changed with CPU budget")
    return decisions(trials)


def measure(router, batch, fit, order, checkpoint):
    seed, route, opts = fit
    model = opts["square_stay"]
    xs = tuple(side[0] for side in batch)
    count = len(xs[0])
    refs = targets(batch)
    trials = {}
    block = dict(
        seed=seed,
        count=count,
        refs=refs,
        order=order,
        trials=trials,
        load=os.getloadavg()[0],
    )
    attempt = {}
    try:
        for rep, rotation in enumerate(order):
            for k in rotation:
                attempt = dict(stage="dispatch", policy=k, rep=rep)
                start = perf_counter_ns()
                out = dispatch(router, k, xs, route, model)
                elapsed = perf_counter_ns() - start
                attempt.update(stage="grade", wall_ns=elapsed)
                row = trials.setdefault(
                    k, dict(wall_ns=[], device_ns=[], command_ns=[])
                )
                row["wall_ns"].append(elapsed)
                commands = [round(y.device * 1e9) for y in out]
                row["command_ns"].append(commands)
                row["device_ns"].append(sum(commands))
                scores = grade(out, batch)
                for result, score, g in zip(
                    out, scores, gpu_counts(k, count), strict=True
                ):
                    columns = result.stats[:, 0]
                    if (columns < 1).any() or (columns != np.floor(columns)).any():
                        raise ValueError("Invalid per-maze column count")
                    score.update(
                        gpu_cases=g,
                        gpu_columns=int(columns[score["n"] - g :].sum()),
                    )
                del out, result
                attempt.update(stage="compare", sides=scores)
                if (
                    not correct(scores, refs)
                    or row.setdefault("sides", scores) != scores
                ):
                    raise ArithmeticError(f"Incorrect or unstable prediction for {k}")
        attempt = dict(stage="validate")
        block["result"] = check_trials(trials, refs)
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
