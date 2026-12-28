"""D3.1 uses the D2.8 native scan and times the entire selection and solve."""

from time import perf_counter_ns
import numpy as np

from scripts.d26.dispatch import allocate, metal_small, tile_solver
from scripts.d28.dispatch import dispatch as previous, runtime as runtime
from .design import CANDIDATES, POLICIES, REPEATS


def select(scores, policy):
    """Use the same ranking and queue construction for every hybrid."""
    policy = REPEATS.get(policy, policy)
    if policy == "fixed256":
        n = 256
    elif policy in CANDIDATES or policy == "flex8":
        eligible = np.count_nonzero(scores <= 5)
        n = min(512, eligible // 64 * 64)
        if policy != "flex8" and eligible < 256:
            broad = np.count_nonzero(scores <= 15)
            if broad >= (960 if policy == "early8" else 1024):
                n = 256
            elif policy == "step8" and broad >= 896:
                n = 192
    else:
        raise ValueError("Expected a D3.1 hybrid")
    chosen = np.argsort(scores, kind="stable")[:n] if n else np.empty(0, dtype=np.intp)
    mask = np.ones(len(scores), bool)
    mask[chosen] = False
    if policy != "switch8":
        low = scores <= 5
        high = scores > 15
        keep = np.concatenate(
            [
                np.flatnonzero(mask & ~(low | high)),
                np.flatnonzero(mask & low),
                np.flatnonzero(mask & high),
            ]
        )
    else:
        keep = np.flatnonzero(mask)
    return keep, chosen


def dispatch(context, policy, xs, route, model):
    router, scan = context
    if policy not in POLICIES:
        raise ValueError("Unexpected policy")
    if policy in ("metal", "cpu8"):
        return (*previous(context, policy, xs, route, model), None)
    a, b = xs
    if (
        a.shape != (2048, 33, 33)
        or b.shape != (128, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or (model["arm"], model["mix"], model["temp"]) != ("stay", 1, 0.24)
    ):
        raise ValueError("Expected a frozen D3.1 request")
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
        local = a[keep] if len(chosen) or policy != "switch8" else a
        prefix = allocate(local)
        for i in range(0, len(local), 64):
            pending.append(pool.submit(solve, local, prefix, i, i + 64))
        if len(chosen):
            gpu = metal_small(base, a[chosen], route, model)
    finally:
        for future in pending:
            future.result()
    if not len(chosen) and policy == "switch8":
        return (prefix, large), chosen, elapsed, scores, keep
    whole = allocate(a)
    for i in range(3):
        whole[i][keep] = prefix[i]
        if len(chosen):
            whole[i][chosen] = gpu[i]
    if len(chosen):
        whole = whole._replace(device=gpu.device)
    return (whole, large), chosen, elapsed, scores, keep
