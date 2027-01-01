"""D3.6 uses the D2.8 native scan and times the entire selection and solve."""

from time import perf_counter_ns
import numpy as np

from scripts.d23.dispatch import cpu_jobs
from scripts.d26.dispatch import allocate, metal_small, tile_solver
from scripts.d28.dispatch import dispatch as previous, runtime as runtime
from scripts.d31.confirm import rank
from .design import POLICIES, REPEATS, disputed


def select(x, scores, policy, choice):
    """Choose membership first. Axes only permutes those selected."""
    policy = REPEATS.get(policy, policy)
    if policy == "fixedaxes":
        n = 256
    elif policy == "fixed128":
        n = 128
    elif policy in ("direct256", "calibrated", "flex8"):
        q = np.count_nonzero(scores <= 5)
        n = min(512, q // 64 * 64)
        if policy != "flex8" and q < 256:
            broad = np.count_nonzero(scores <= 15)
            if q:
                if policy == "calibrated" and disputed(q, broad):
                    if choice not in (128, 256):
                        raise ValueError("Expected frozen allocation")
                    n = choice
                elif broad >= 768:
                    n = 256
            elif broad >= 1024:
                n = 256
            elif broad >= 896:
                n = 192
    else:
        raise ValueError("Expected a D3.6 hybrid")
    chosen = np.argsort(scores, kind="stable")[:n] if n else np.empty(0, dtype=np.intp)
    mask = np.ones(len(scores), bool)
    mask[chosen] = False
    low, high = scores <= 5, scores > 15
    keep = np.concatenate(
        [
            np.flatnonzero(mask & ~(low | high)),
            np.flatnonzero(mask & low),
            np.flatnonzero(mask & high),
        ]
    )
    if policy in ("fixed128", "fixedaxes", "direct256", "calibrated"):
        rank(x, scores, chosen)
    return keep, chosen


def dispatch(context, policy, xs, route, model, started, choice):
    router, scan = context
    if policy not in POLICIES:
        raise ValueError("Unexpected policy")
    if policy in ("metal", "cpu8"):
        return (*previous(context, policy, xs, route, model), None, None)
    a, b = xs
    if (
        a.shape != (2048, 33, 33)
        or b.shape != (128, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or (model["arm"], model["mix"], model["temp"]) != ("stay", 1, 0.24)
    ):
        raise ValueError("Expected a frozen D3.6 request")
    base = router.base
    tile = tile_solver(base.cpu, route, model)

    def solve(*args):
        tile(*args)
        return perf_counter_ns() - started

    gpu_start = gpu_done = 0
    pool = base.pools[8]
    large = allocate(b)
    with cpu_jobs(pool) as submit:
        pending = [submit(solve, b, large, i, i + 16) for i in range(0, len(b), 16)]
        start = perf_counter_ns()
        scores = scan(a)
        keep, chosen = select(a, scores, policy, choice)
        elapsed = perf_counter_ns() - start
        local = a[keep]
        prefix = allocate(local)
        for i in range(0, len(local), 64):
            pending.append(submit(solve, local, prefix, i, i + 64))
        if len(chosen):
            gpu_start = perf_counter_ns() - started
            gpu = metal_small(base, a[chosen], route, model)
            gpu_done = perf_counter_ns() - started
        cpu_done = max(future.result() for future in pending)
    whole = allocate(a)
    for i in range(3):
        whole[i][keep] = prefix[i]
        if len(chosen):
            whole[i][chosen] = gpu[i]
    if len(chosen):
        whole = whole._replace(device=gpu.device)
    return (
        (whole, large),
        chosen,
        elapsed,
        scores,
        keep,
        (cpu_done, gpu_start, gpu_done),
    )
