"""Verify device assignments, work, masks and earliest ticks outside caller time."""

import os
from time import perf_counter_ns, monotonic_ns, time_ns
import numpy as np

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d27.measure import membership
from scripts.d35.measure import check_finish
from .design import POLICIES, decide
from .dispatch import dispatch


def assignments(x):
    """Independent line counts and stable ranking, outside caller time."""
    offsets = [4, 12, 20, 28]
    rows = ~x[:, 4:29, offsets].any(2)
    cols = ~x[:, offsets, 4:29].any(1)
    scores = (rows.sum(1) + cols.sum(1)).astype(np.uint8)
    order = np.array(sorted(range(len(x)), key=scores.__getitem__))
    cutoff = int(scores[order[511]])
    eligible = sum(int(v) <= 5 for v in scores)
    top = order[:512]
    quota = eligible - eligible % 64
    broad = sum(int(v) <= 15 for v in scores)

    def axes(n):
        selected = top[:n]
        both = rows.any(1) & cols.any(1)
        return np.asarray(
            sorted(
                selected,
                key=lambda i: (int(scores[i]), int(scores[i] == 6 and not both[i])),
            ),
            dtype=np.intp,
        )

    direct = min(quota, 512)
    if not eligible:
        direct = 256 if broad >= 1024 else 192 if broad >= 896 else 0
    elif eligible < 256 and broad >= 768:
        direct = 256
    adaptive = 128 if 64 <= eligible <= 127 and 640 <= broad <= 767 else direct
    groups = dict(
        cpu8=order[:0],
        metal=np.arange(len(x)),
        flex8=top[:quota],
        fixedaxes=axes(256),
        flexrepeat=top[:quota],
        fixedrepeat=axes(256),
        direct256=axes(direct),
        directrepeat=axes(direct),
        fixed64=axes(64),
        fixed64repeat=axes(64),
        floor128=axes(adaptive),
        floorrepeat=axes(adaptive),
    )

    def band(i):
        return 0 if 6 <= scores[i] <= 15 else 1 if scores[i] <= 5 else 2

    cpu = {}
    for name, indices in groups.items():
        if name in ("cpu8", "metal"):
            continue
        skip = set(indices.tolist())
        rest = [i for i in range(len(x)) if i not in skip]
        rest.sort(key=band)
        cpu[name] = np.asarray(rest, dtype="<i8")
    info = dict(
        moved={
            k: int(np.count_nonzero(groups[k] != top[: len(groups[k])]))
            for k in POLICIES[2:]
        },
        cpu_order={k: digest(v) for k, v in cpu.items()},
        cutoff=cutoff,
        eligible=eligible,
        broad=broad,
        digest=digest(scores),
        histogram=np.bincount(scores, minlength=51).tolist(),
    )
    return groups, scores, info, cpu


def check_trials(trials, refs, groups, labels):
    result = decide(trials)
    for k in POLICIES[2:]:
        check_finish(trials[k], len(groups[k]) > 0)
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
            or len(row["device_ns"]) != 12
            or len(row["selection_ns"]) != 12
        ):
            raise ValueError(f"Invalid assignment, timing or output for {k}")
        for wall, gpu, selection in zip(
            row["wall_ns"], row["device_ns"], row["selection_ns"], strict=True
        ):
            if (
                type(gpu) is not int
                or (gpu <= 0 if len(groups[k]) else gpu != 0)
                or type(selection) is not int
                or not 0 <= selection <= wall
                or (k not in ("cpu8", "metal") and not selection)
                or (k in ("cpu8", "metal") and selection)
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
    # Different policies with identical device assignments must agree on
    # masks, ticks, drift and both sides' work records.
    same = {}
    for k in POLICIES:
        identity = tuple(sorted(groups[k].tolist()))
        if same.setdefault(identity, trials[k]["sides"]) != trials[k]["sides"]:
            raise ValueError("Same device assignment changed solver work")
    return result


def measure(runtime, batch, fit, name, order, labels, checkpoint, clocks):
    seed, route, opts = fit
    xs = tuple(side[0] for side in batch)
    model = opts["square_stay"]
    refs = targets(batch)
    groups, scores_expected, info, cpu_order = assignments(xs[0])
    rows, columns = {}, {}
    block = dict(
        seed=seed,
        batch=name,
        scores=info,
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
                out, selected, cost, scan, cpu_indices, finish = dispatch(
                    runtime, k, xs, route, model, start
                )
                elapsed = perf_counter_ns() - start
                attempt.update(stage="grade", wall_ns=elapsed)
                gpu = groups[k]
                if k not in ("cpu8", "metal") and not np.array_equal(selected, gpu):
                    raise ArithmeticError("Incorrect ordered GPU selection")
                if k in cpu_order and not np.array_equal(cpu_indices, cpu_order[k]):
                    raise ArithmeticError("Incorrect small CPU order")
                if k not in ("cpu8", "metal") and not np.array_equal(
                    scan, scores_expected
                ):
                    raise ArithmeticError(
                        "Native score disagrees with independent counts"
                    )
                row = rows.setdefault(
                    k, dict(wall_ns=[], device_ns=[], selection_ns=[])
                )
                row["wall_ns"].append(elapsed)
                row["selection_ns"].append(cost)
                if finish is not None:
                    row.setdefault("finish_ns", []).append(list(finish))
                row["device_ns"].append(round(sum(y.device for y in out) * 1e9))
                scores = grade(out, batch)
                work = tuple(y.stats[:, 0].astype("<i8") for y in out)
                del out
                for i, (v, side) in enumerate(zip(work, scores, strict=True)):
                    part = v if k == "metal" else (v[:0] if i else v[gpu])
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
        block.update(
            elapsed_wall_ns=time_ns() - clocks[0], elapsed_ns=monotonic_ns() - clocks[1]
        )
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
