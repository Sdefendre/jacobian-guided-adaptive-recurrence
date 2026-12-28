"""Time complete live calls, then validate and checkpoint each balanced block."""

import os
from time import perf_counter_ns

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


def check_trials(trials, refs):
    """Verify work by device and compare each unsplit side with a pure control."""
    if set(trials) != set(POLICIES) or len(refs) != 2 or refs[1]["n"] != 128:
        raise ValueError("Incomplete strategies or inputs")
    for k, row in trials.items():
        sides = row["sides"]
        counts = gpu_counts(k, refs[0]["n"])
        wall, device = row["wall_ns"], row["device_ns"]
        if (
            not correct(sides, refs)
            or len(wall) != 10
            or len(device) != 10
            or any(type(x) is not int or x <= 0 for x in wall)
            or any(
                type(x) is not int or (x <= 0 if any(counts) else x != 0)
                for x in device
            )
        ):
            raise ValueError(f"Invalid answer or timing for {k}")
        for j, (s, g) in enumerate(zip(sides, counts, strict=True)):
            gpu, total = s["gpu_columns"], s["columns"]
            n = refs[j]["n"]
            if (
                s["metal"] != bool(g)
                or s["gpu_cases"] != g
                or s["extra_columns"] != 0
                or not 0 <= s["max_drift"] <= 0.01
                or total <= 0
                or not 0 <= gpu <= total
                or (gpu == 0) != (g == 0)
                or (gpu == total) != (g == n)
            ):
                raise ValueError(f"Invalid work for {k}")
            if g in (0, n):
                control = "metal" if g else "cpu"
                if s != trials[control]["sides"][j]:
                    raise ValueError(f"Unmatched device work for {k}")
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
                row = trials.setdefault(k, dict(wall_ns=[], device_ns=[]))
                row["wall_ns"].append(elapsed)
                row["device_ns"].append(round(sum(y.device for y in out) * 1e9))
                scores = grade(out, batch)
                for result, score, g in zip(
                    out, scores, gpu_counts(k, count), strict=True
                ):
                    score.update(
                        gpu_cases=g,
                        gpu_columns=int(result.stats[score["n"] - g :, 0].sum()),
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
