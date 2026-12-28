"""Verify device assignments, work, masks and earliest ticks outside caller time."""

import os
from time import perf_counter_ns
import numpy as np

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from .design import POLICIES, HYBRIDS, decision
from .dispatch import dispatch


def assignments(x, seed):
    """Independent stable sorts and line counts. Return GPU order, including ties."""
    n = len(x)
    m = n // 4
    indices = np.arange(n)
    density = (x > 0).sum((1, 2))
    draws = indices.copy()
    np.random.Generator(np.random.PCG64(seed)).shuffle(draws)
    offsets = [4, 12, 20, 28]
    rows = ~x[:, 4:29, offsets].any(2)
    cols = ~x[:, offsets, 4:29].any(1)
    score = rows.sum(1) + cols.sum(1)
    return dict(
        cpu8=indices[:0],
        queue8=indices[:0],
        metal=indices,
        tail8=indices[-m:],
        random8=draws[:m],
        dense8=np.array(sorted(indices, key=density.__getitem__)[-m:]),
        sort8=np.array(sorted(draws[:m], key=density.__getitem__)),
        span8=np.array(sorted(indices, key=score.__getitem__)[:m]),
    )


def membership(indices, labels):
    return dict(
        order=digest(indices.astype("<i8")),
        families=np.bincount(labels[indices], minlength=4).tolist(),
    )


def check_trials(trials, refs, groups, labels):
    result = decision(trials)
    # Retain the two per-grid controls so replay can reconstruct every split.
    controls = {}
    for name in ("cpu8", "metal"):
        values = trials[name]["work"]
        if len(values) != 2 or any(
            len(v) != ref["n"] or any(type(n) is not int or n <= 0 for n in v)
            for v, ref in zip(values, refs, strict=True)
        ):
            raise ValueError("Invalid per-grid control")
        controls[name] = [np.array(v, dtype="<i8") for v in values]
    for k in POLICIES:
        row = trials[k]
        sides = row["sides"]
        if (
            len(sides) != 2
            or not correct(sides, refs)
            or row["gpu_small"] != membership(groups[k], labels)
            or len(row["device_ns"]) != 8
            or len(row["selection_ns"]) != 8
        ):
            raise ValueError(f"Invalid assignment, timing or output for {k}")
        for wall, gpu, selection in zip(
            row["wall_ns"], row["device_ns"], row["selection_ns"], strict=True
        ):
            if (
                type(gpu) is not int
                or (gpu <= 0 if k == "metal" or k in HYBRIDS else gpu != 0)
                or type(selection) is not int
                or not 0 <= selection <= wall
                or (k not in HYBRIDS and selection)
            ):
                raise ValueError(f"Invalid device or selection time for {k}")
        for i, side in enumerate(sides):
            n = len(groups[k]) if i == 0 else side["n"] * (k == "metal")
            g = side["gpu_columns"]
            mask = np.full(side["n"], k == "metal")
            if i == 0:
                mask[groups[k]] = True
            work = np.where(mask, controls["metal"][i], controls["cpu8"][i])
            if (
                digest(work) != side["column_digest"]
                or int(work.sum()) != side["columns"]
                or int(work[mask].sum()) != g
            ):
                raise ValueError("Changed per-grid work")
            if (
                side["gpu_cases"] != n
                or side["metal"] != bool(n)
                or side["extra_columns"] != 0
                or side["columns"] <= 0
                or not 0 <= g <= side["columns"]
                or (g == 0) != (n == 0)
                or (g == side["columns"]) != (n == side["n"])
                or not 0 <= side["max_drift"] <= 0.01
            ):
                raise ValueError(f"Invalid device work for {k}")
            if (
                n in (0, side["n"])
                and side != trials["metal" if n else "cpu8"]["sides"][i]
            ):
                raise ValueError("Changed single-device work")
    for k, other in (("random8", "sort8"), ("tail8", "dense8")):
        if (
            np.array_equal(np.sort(groups[k]), np.sort(groups[other]))
            and trials[k]["sides"] != trials[other]["sides"]
        ):
            raise ValueError("Same assignment changed work")
    return result


def measure(router, batch, fit, rooms, order, draw, labels, checkpoint):
    seed, route, opts = fit
    xs = tuple(side[0] for side in batch)
    model = opts["square_stay"]
    refs = targets(batch)
    groups = assignments(xs[0], draw)
    rows, columns = {}, {}
    block = dict(
        seed=seed,
        rooms=rooms,
        draw=draw,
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
                out, selected, cost = dispatch(router, k, xs, route, model, draw)
                elapsed = perf_counter_ns() - start
                attempt.update(stage="grade", wall_ns=elapsed)
                gpu = groups[k]
                if k in HYBRIDS and not np.array_equal(
                    np.arange(len(xs[0]))[selected], gpu
                ):
                    raise ArithmeticError("Incorrect GPU assignment")
                row = rows.setdefault(
                    k, dict(wall_ns=[], device_ns=[], selection_ns=[])
                )
                row["wall_ns"].append(elapsed)
                row["selection_ns"].append(cost)
                row["device_ns"].append(round(sum(y.device for y in out) * 1e9))
                scores = grade(out, batch)
                work = tuple(y.stats[:, 0].astype("<i8") for y in out)
                del out
                for i, (v, side) in enumerate(zip(work, scores, strict=True)):
                    part = v[gpu] if not i else v if k == "metal" else v[:0]
                    side.update(
                        gpu_cases=len(part),
                        gpu_columns=int(part.sum()),
                        column_digest=digest(v),
                    )
                attempt.update(stage="compare", sides=scores)
                if (
                    not correct(scores, refs)
                    or row.setdefault("sides", scores) != scores
                ):
                    raise ArithmeticError(f"Incorrect or unstable result from {k}")
                columns.setdefault(k, work)
        for control in ("cpu8", "metal"):
            rows[control]["work"] = [v.tolist() for v in columns[control]]
        for k in POLICIES:
            attempt = dict(stage="work", policy=k)
            gpu = groups[k]
            rows[k]["gpu_small"] = membership(gpu, labels)
            cpu, metal = columns["cpu8"], columns["metal"]
            expected = cpu[0].copy()
            expected[gpu] = metal[0][gpu]
            if not np.array_equal(expected, columns[k][0]) or not np.array_equal(
                (metal if k == "metal" else cpu)[1], columns[k][1]
            ):
                raise ArithmeticError("Per-grid work mismatch")
        attempt = dict(stage="validate")
        block["result"] = check_trials(rows, refs, groups, labels)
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
