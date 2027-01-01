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
from .design import POLICIES, decide, choose, calibration_order
from .dispatch import dispatch


def assignments(x, choice):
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
    adaptive = choice if 1 <= eligible <= 255 and 640 <= broad <= 767 else direct
    groups = dict(
        cpu8=order[:0],
        metal=np.arange(len(x)),
        flex8=top[:quota],
        fixedaxes=axes(256),
        flexrepeat=top[:quota],
        fixedrepeat=axes(256),
        direct256=axes(direct),
        directrepeat=axes(direct),
        fixed128=axes(128),
        fixed128repeat=axes(128),
        calibrated=axes(adaptive),
        calrepeat=axes(adaptive),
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


def check_trials(trials, refs, groups, labels, price):
    result = decide(trials, price)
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


def check_calibration(record, session, seed, batch, labels):
    refs = targets(batch)
    groups, _, info, _ = assignments(batch[0][0], 128)
    if (record["seed"], record["refs"], record["scores"]) != (
        seed,
        refs,
        info,
    ) or "failure" in record:
        raise ValueError("Changed calibration inputs")
    work = {}
    saved = {}
    for arm, r in zip(calibration_order(session, seed), record["calls"], strict=True):
        group = groups[arm]
        if r["arm"] != arm or r["gpu_small"] != membership(group, labels):
            raise ValueError("Changed calibration order or allocation")
        if any(
            type(r[k]) is not int or r[k] <= 0
            for k in ("wall_ns", "selection_ns", "device_ns")
        ):
            raise ValueError("Invalid calibration clocks")
        check_finish(
            {k: [r[k]] for k in ("wall_ns", "selection_ns", "finish_ns")}, True
        )
        sides = r["sides"]
        if not correct(sides, refs) or saved.setdefault(arm, sides) != sides:
            raise ValueError("Changed calibration outputs")
        for i, (side, values) in enumerate(
            zip(sides, record["work"][arm], strict=True)
        ):
            if len(values) != side["n"] or any(
                type(v) is not int or v <= 0 for v in values
            ):
                raise ValueError("Invalid calibration work")
            columns = np.asarray(values, dtype="<i8")
            mask = np.zeros(len(columns), bool)
            if not i:
                mask[group] = True
            if (
                digest(columns) != side["column_digest"]
                or int(columns.sum()) != side["columns"]
                or int(columns[mask].sum()) != side["gpu_columns"]
                or int(mask.sum()) != side["gpu_cases"]
                or side["metal"] != bool(mask.any())
                or side["extra_columns"]
                or not 0 <= side["max_drift"] <= 0.01
            ):
                raise ValueError("Changed calibration work")
            for device in (False, True):
                indices = np.flatnonzero(mask == device)
                known = work.setdefault((i, device), np.zeros_like(columns))
                if np.any((known[indices] != 0) & (known[indices] != columns[indices])):
                    raise ValueError("Calibration work differs on the same device")
                known[indices] = columns[indices]
    cost = record["decision_ns"]
    if (
        type(cost) is not int
        or cost <= 0
        or record["decision"] != choose(record["calls"])
        or record["price_ns"] != cost + sum(r["wall_ns"] for r in record["calls"])
    ):
        raise ValueError("Changed calibration decision or cost")


def calibrate(runtime, batch, fit, session, labels, checkpoint):
    seed, route, opts = fit
    xs = tuple(side[0] for side in batch)
    refs = targets(batch)
    groups, expected, info, cpu = assignments(xs[0], 128)
    record = dict(seed=seed, scores=info, refs=refs, calls=[], work={})
    model = opts["square_stay"]
    try:
        for arm in calibration_order(session, seed):
            start = perf_counter_ns()
            out, selected, cost, scan, indices, finish = dispatch(
                runtime, arm, xs, route, model, start, None
            )
            elapsed = perf_counter_ns() - start
            row = dict(
                arm=arm,
                wall_ns=elapsed,
                selection_ns=cost,
                finish_ns=list(finish),
                device_ns=round(sum(y.device for y in out) * 1e9),
            )
            record["calls"].append(row)
            if (
                not np.array_equal(scan, expected)
                or not np.array_equal(selected, groups[arm])
                or not np.array_equal(indices, cpu[arm])
            ):
                raise ArithmeticError("Incorrect calibration split")
            sides = grade(out, batch)
            work = [y.stats[:, 0].astype("<i8") for y in out]
            record["work"].setdefault(arm, [v.tolist() for v in work])
            for i, (v, side) in enumerate(zip(work, sides, strict=True)):
                part = v[:0] if i else v[selected]
                side.update(
                    gpu_cases=len(part),
                    gpu_columns=int(part.sum()),
                    column_digest=digest(v),
                )
            row.update(sides=sides, gpu_small=membership(selected, labels))
            if not correct(sides, refs):
                raise ArithmeticError("Incorrect calibration masks or ticks")
            del out
        start = perf_counter_ns()
        record["decision"] = choose(record["calls"])
        record["decision_ns"] = perf_counter_ns() - start
        record["price_ns"] = (
            sum(c["wall_ns"] for c in record["calls"]) + record["decision_ns"]
        )
        check_calibration(record, session, seed, batch, labels)
    except (Exception, KeyboardInterrupt) as exc:
        save(
            checkpoint,
            dict(
                record,
                failure=dict(error=type(exc).__name__, message=str(exc), policy=arm),
            ),
        )
        raise
    save(checkpoint, record)
    return record


def measure(runtime, batch, fit, name, order, labels, checkpoint, calibration, clocks):
    choice = calibration["decision"]["choice"]
    seed, route, opts = fit
    xs = tuple(side[0] for side in batch)
    model = opts["square_stay"]
    refs = targets(batch)
    groups, scores_expected, info, cpu_order = assignments(xs[0], choice)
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
                    runtime, k, xs, route, model, start, choice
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
        block["result"] = check_trials(
            rows, refs, groups, labels, calibration["price_ns"]
        )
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
