"""Live verification keeps per-case CPU and GPU column controls off the clock."""

import os
from time import perf_counter_ns
import numpy as np

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import check_times, valid_work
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


def control_work(row, refs):
    """Per-maze counts on the two full-device controls, in original order."""
    values = row.get("work")
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError("Missing per-grid control work")
    for counts, ref in zip(values, refs, strict=True):
        limit = np.iinfo(np.int64).max // ref["n"]
        if (
            not isinstance(counts, list)
            or len(counts) != ref["n"]
            or any(type(x) is not int or not 0 < x <= limit for x in counts)
        ):
            raise ValueError("Invalid per-grid control work")
    return [np.asarray(v, dtype="<i8") for v in values]


def check_trials(rows, refs, masks, *, archived=False):
    result = decision(rows)
    if not archived:
        cpu = control_work(rows["cpu8"], refs)
        gpu = control_work(rows["metal"], refs)
    for k in POLICIES:
        row = rows[k]
        counts = [int(mask.sum()) for mask in masks[k]]
        check_times(row, 8, counts, archived)
        if not correct(row["sides"], refs):
            raise ValueError(f"Invalid output for {k}")
        for j, (s, mask) in enumerate(zip(row["sides"], masks[k], strict=True)):
            n = counts[j]
            g = s["gpu_columns"]
            if not valid_work(s, n) or s["assignment"] != digest(mask):
                raise ValueError(f"Device work changed for {k}")
            if n in (0, s["n"]):
                control = "metal" if n else "cpu8"
                if s != rows[control]["sides"][j]:
                    raise ValueError(f"Unmatched work for {k}")
            elif (
                g + s["n"] - n > rows["metal"]["sides"][j]["columns"]
                or s["columns"] - g + n > rows["cpu8"]["sides"][j]["columns"]
            ):
                raise ValueError(f"Split work exceeds full controls for {k}")
            if not archived:
                expected = np.where(mask, gpu[j], cpu[j])
                if (
                    s.get("column_digest") != digest(expected)
                    or s["columns"] != int(expected.sum())
                    or g != int(expected[mask].sum())
                ):
                    raise ValueError(f"Changed per-grid work for {k}")
    return result


def column_counts(answer):
    values = answer.stats[:, 0]
    if (values < 1).any() or (values != np.floor(values)).any():
        raise ValueError("Invalid per-maze column count")
    return values.astype("<i8")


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
                row = rows.setdefault(k, dict(wall_ns=[], device_ns=[], command_ns=[]))
                row["wall_ns"].append(elapsed)
                commands = [round(y.device * 1e9) for y in out]
                row["command_ns"].append(commands)
                row["device_ns"].append(sum(commands))
                scores = grade(out, batch)
                work = tuple(column_counts(y) for y in out)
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
                if k not in columns:
                    columns[k] = work
                    if k in ("cpu8", "metal"):
                        row["work"] = [v.tolist() for v in work]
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
