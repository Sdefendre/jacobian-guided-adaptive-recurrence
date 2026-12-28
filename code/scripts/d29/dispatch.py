"""D2.9 uses the D2.8 native scan and times the entire selection and solve."""

from time import perf_counter_ns
import numpy as np

from scripts.d26.dispatch import allocate, metal_small, tile_solver
from scripts.d28.dispatch import dispatch as previous, runtime as runtime
from .design import CANDIDATES, POLICIES


def select(scores, policy):
    """Return the CPU and ordered GPU indices for the two new policies."""
    eligible = np.count_nonzero(scores <= 5)
    n = min(512, eligible // 64 * 64)
    if policy == "boost8":
        if eligible < 256 and np.count_nonzero(scores <= 7) >= 512:
            n = 256
    elif policy == "slope8":
        n = max(n, 64 * ((np.count_nonzero(scores <= 15) + 256) // 512))
    else:
        raise ValueError("Unknown D2.9 policy")
    if not n:
        return slice(None), np.empty(0, dtype=np.intp)
    selected = np.argsort(scores, kind="stable")[:n]
    keep = np.ones(len(scores), bool)
    keep[selected] = False
    return np.flatnonzero(keep), selected


def dispatch(context, policy, xs, route, model):
    router, scan = context
    if policy not in POLICIES:
        raise ValueError("Unexpected policy")
    if policy not in CANDIDATES:
        return previous(context, policy, xs, route, model)
    a, b = xs
    if (
        a.shape != (2048, 33, 33)
        or b.shape != (128, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or (model["arm"], model["mix"], model["temp"]) != ("stay", 1, 0.24)
    ):
        raise ValueError("Expected a frozen D2.9 request")
    base = router.base
    solve = tile_solver(base.cpu, route, model)
    pool = base.pools[8]
    large = allocate(b)
    pending = [pool.submit(solve, b, large, i, i + 16) for i in range(0, len(b), 16)]
    try:
        start = perf_counter_ns()
        scores = scan(a)
        keep, chosen = select(scores, policy)
        elapsed = perf_counter_ns() - start
        local = a[keep] if len(chosen) else a
        prefix = allocate(local)
        for i in range(0, len(local), 64):
            pending.append(pool.submit(solve, local, prefix, i, i + 64))
        if len(chosen):
            gpu = metal_small(base, a[chosen], route, model)
    finally:
        for future in pending:
            future.result()
    if not len(chosen):
        return (prefix, large), chosen, elapsed, scores
    whole = allocate(a)
    for target, left, right in zip(whole[:3], prefix[:3], gpu[:3], strict=True):
        target[keep] = left
        target[chosen] = right
    return (whole._replace(device=gpu.device), large), chosen, elapsed, scores
