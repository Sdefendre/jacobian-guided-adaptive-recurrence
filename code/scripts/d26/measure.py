"""Live verification keeps per-case CPU and GPU column controls off the clock."""

import os
from time import perf_counter_ns
import numpy as np

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from .design import POLICIES, decision
from .dispatch import dispatch


def assignment(xs):
    """Build independent device masks in input order from tokens alone."""
    a, b = xs
    # Stable tie break by index. Use a different counting and sorting path
    # from the timed implementation.
    counts = (a > 0).sum((1, 2))
    selected = sorted(range(len(a)), key=counts.__getitem__)[-len(a) // 4 :]
    groups = {}
    for k in POLICIES:
        small = np.zeros(len(a), bool)
        large = np.zeros(len(b), bool)
        if k == "metal":
            small[:] = large[:] = True
        elif k == "forward8":
            small[:] = True
        elif k == "half8":
            large[len(b) // 2 :] = True
        elif k == "share8":
            small[len(a) // 2 :] = True
        elif k == "tail8":
            small[-len(a) // 4 :] = True
        elif k == "dense8":
            small[selected] = True
        groups[k] = (small, large)
    return groups


def check_trials(rows, refs, masks):
    result = decision(rows)
    for k in POLICIES:
        row = rows[k]
        times = row["device_ns"]
        has_gpu = any(m.any() for m in masks[k])
        if (
            len(times) != 8
            or any(type(v) is not int or (v <= 0 if has_gpu else v != 0) for v in times)
            or not correct(row["sides"], refs)
        ):
            raise ValueError(f"Invalid timing or output for {k}")
        for j, (s, mask) in enumerate(zip(row["sides"], masks[k], strict=True)):
            n = int(mask.sum())
            g = s["gpu_columns"]
            if (
                s["gpu_cases"] != n
                or s["metal"] != bool(n)
                or s["assignment"] != digest(mask)
                or s["extra_columns"] != 0
                or s["columns"] <= 0
                or not 0 <= g <= s["columns"]
                or (g == 0) != (n == 0)
                or (g == s["columns"]) != (n == s["n"])
                or not 0 <= s["max_drift"] <= 0.01
            ):
                raise ValueError(f"Device work changed for {k}")
            if n in (0, s["n"]):
                control = "metal" if n else "cpu8"
                if s != rows[control]["sides"][j]:
                    raise ValueError(f"Unmatched work for {k}")
    return result


def measure(router, batch, fit, label, order, checkpoint):
    seed, route, opts = fit
    xs = tuple(side[0] for side in batch)
    model = opts["square_stay"]
    refs = targets(batch)
    masks = assignment(xs)
    rows, columns = {}, {}
    block = dict(
        seed=seed,
        batch=label,
        refs=refs,
        order=order,
        trials=rows,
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
                row = rows.setdefault(k, dict(wall_ns=[], device_ns=[]))
                row["wall_ns"].append(elapsed)
                row["device_ns"].append(round(sum(y.device for y in out) * 1e9))
                scores = grade(out, batch)
                work = tuple(y.stats[:, 0].astype("<i8") for y in out)
                for v, mask, s in zip(work, masks[k], scores, strict=True):
                    s.update(
                        gpu_cases=int(mask.sum()),
                        gpu_columns=int(v[mask].sum()),
                        assignment=digest(mask),
                        column_digest=digest(v),
                    )
                del out
                attempt.update(stage="compare", sides=scores)
                if (
                    not correct(scores, refs)
                    or row.setdefault("sides", scores) != scores
                ):
                    raise ArithmeticError(f"Incorrect or unstable result from {k}")
                columns.setdefault(k, work)
        for k in POLICIES:
            attempt = dict(stage="work", policy=k)
            for cpu, gpu, mask, actual in zip(
                columns["cpu8"], columns["metal"], masks[k], columns[k], strict=True
            ):
                expected = np.where(mask, gpu, cpu)
                if not np.array_equal(actual, expected):
                    attempt["indices"] = np.flatnonzero(expected != actual).tolist()
                    raise ArithmeticError("Per-grid device work mismatch")
        attempt = dict(stage="validate")
        block["result"] = check_trials(rows, refs, masks)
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
