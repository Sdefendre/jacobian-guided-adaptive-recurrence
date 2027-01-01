"""Five matched CPU/Metal splits. Only input arrays and a draw seed guide selection."""

from time import perf_counter_ns
import numpy as np
from scripts.d23.dispatch import cpu_jobs
from scripts.d26.dispatch import allocate, dense_indices, metal_small, tile_solver
from scripts.d26.dispatch import dispatch as control
from .design import HYBRIDS


def blocked(x):
    """Estimate obstructed lines through the interior using four offsets per axis."""

    def lines(y):
        p = y[:, 4:29]
        return np.count_nonzero(
            (p[:, :, 4] | p[:, :, 12] | p[:, :, 20] | p[:, :, 28]) == 0,
            axis=1,
        )

    return lines(x) + lines(x.swapaxes(1, 2))


def select(x, k, seed):
    n = len(x)
    if n < 4 or n % 4:
        raise ValueError("Expected four equal quarters")
    m = n // 4
    if k == "tail8":
        return slice(None, n - m), slice(n - m, None)
    if k == "dense8":
        return dense_indices(x)
    if k in ("random8", "sort8"):
        chosen = np.random.default_rng(seed).permutation(n)[:m]
        if k == "sort8":
            counts = np.count_nonzero(x[chosen], axis=(1, 2))
            chosen = chosen[np.argsort(counts, kind="stable")]
    elif k == "span8":
        chosen = np.argsort(blocked(x), kind="stable")[:m]
    else:
        raise ValueError("Unknown selection")
    keep = np.ones(n, bool)
    keep[chosen] = False
    return np.flatnonzero(keep), chosen


def dispatch(router, k, xs, route, opts, seed):
    a, b = xs
    if (
        a.shape != (2048, 33, 33)
        or b.shape != (128, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or opts["arm"] != "stay"
        or opts["mix"] != 1
        or opts["temp"] != 0.24
    ):
        raise ValueError("Expected a D2.7 request with frozen stay gate")
    if k in ("cpu8", "metal", "queue8"):
        return control(router, k, xs, route, opts), None, 0
    if k not in HYBRIDS:
        raise ValueError("Unknown policy")
    base = router.base
    solve = tile_solver(base.cpu, route, opts)
    large = allocate(b)
    with cpu_jobs(base.pools[8]) as submit:
        pending = [submit(solve, b, large, i, i + 16) for i in range(0, len(b), 16)]
        start = perf_counter_ns()
        keep, selected = select(a, k, seed)
        elapsed = perf_counter_ns() - start
        local = a[keep]
        prefix = allocate(local)
        for i in range(0, len(local), 64):
            pending.append(submit(solve, local, prefix, i, i + 64))
        gpu = metal_small(base, a[selected], route, opts)
        for f in pending:
            f.result()
    whole = allocate(a)
    for dest, left, right in zip(whole[:3], prefix[:3], gpu[:3], strict=True):
        dest[keep] = left
        dest[selected] = right
    return (whole._replace(device=gpu.device), large), selected, elapsed
