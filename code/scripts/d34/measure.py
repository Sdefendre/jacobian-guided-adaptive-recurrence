"""Verify device assignments, work, masks and earliest ticks outside caller time."""

import os
from time import perf_counter_ns
import numpy as np

from scripts.d16.data import digest
from scripts.d22.evaluate import save
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d27.measure import membership
from scripts.d33 import measure as previous
from .design import POLICIES, decide
from .dispatch import dispatch


def assignments(x):
    """Assemble independent Python ranks from known fixed and adaptive groups."""
    groups, scores, info, cpu = previous.assignments(x)
    # D3.3 computes these from raw input via a separate NumPy reference.
    # The direct rule only substitutes 256 cases for the positive-Q 192 step.
    q = info["eligible"]
    direct = (
        "fixedaxes"
        if q and len(groups["earlyaxes"]) == 192 and info["broad"] >= 768 and q < 256
        else "earlyaxes"
    )
    low = "fixedaxes" if 0 < q < 256 and info["broad"] >= 512 else "earlyaxes"
    for mapping in (groups, cpu, info["cpu_order"], info["moved"]):
        mapping["direct256"] = mapping[direct]
        mapping["directrepeat"] = mapping[direct]
        mapping["lowjump"] = mapping[low]
        for old in ("fixed256", "stablerepeat", "stepaxes"):
            mapping.pop(old, None)
    return groups, scores, info, cpu


def check_trials(trials, refs, groups, labels):
    """Score D3.4 names, then check work and assignments with the frozen validator."""
    result = decide(trials)

    # The older validator has ten named slots and checks each hybrid against
    # its supplied GPU members. Keep the trial and its actual group together.
    def slots(mapping):
        mapped = dict(mapping)
        for new, old in (
            ("direct256", "fixed256"),
            ("directrepeat", "stablerepeat"),
            ("lowjump", "stepaxes"),
        ):
            mapped[old] = mapped.pop(new)
        return mapped

    previous.check_trials(slots(trials), refs, slots(groups), labels)
    return result


def measure(runtime, batch, fit, name, order, labels, checkpoint):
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
                out, selected, cost, scan, cpu_indices = dispatch(
                    runtime, k, xs, route, model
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
