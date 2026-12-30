"""One request at a time, one eight-worker pool, one packed context per side."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from math import isfinite
import tempfile

import numpy as np

from scripts.d20.engine import ARMS, vector
from scripts.d21.engine import Engine
from scripts.d22.metal import Metal
from scripts.d23.dispatch import Answer, Dispatcher, collect, cpu_jobs
from scripts.d24.router import Router
from scripts.d25.dispatch import dispatch as previous


def dense_indices(x):
    """Use only nonzero token counts, with ties broken by input position."""
    counts = np.count_nonzero(x, axis=(1, 2))
    chosen = np.argsort(counts, kind="stable")[-(len(x) // 4) :]
    keep = np.ones(len(x), bool)
    keep[chosen] = False
    return np.flatnonzero(keep), chosen


def allocate(x):
    return Answer(
        np.zeros(x.shape, np.int32),
        np.zeros(len(x), np.int32),
        np.zeros((len(x), 4), np.float64),
    )


def tile_solver(engine, route, opts):
    """Prepare the same D2.1 native entry point once per call for disjoint outputs."""
    write = vector(route["write"], (3,))
    if not np.isin(write, [0, 1, 2]).all() or route["source"] != 3:
        raise ValueError("Invalid goal-seeded route")
    write = write.astype(np.int32)
    scores = vector(route["scores"], (3, 3))
    bearing = vector(route["bearing"], (4,))
    if (abs(scores).max() + abs(bearing).max()) / opts["temp"] > 700:
        raise ValueError("Stay could underflow")
    weights = vector(opts["weights"], (5,))
    noise = vector(opts.get("noise", (0, 0)), (2,))
    mode = 1 + ARMS.index("stay")

    def tile(x, out, i, j):
        n = x.shape[1]
        status = engine.run(
            x[i:j].ctypes.data,
            n,
            n,
            j - i,
            write.ctypes.data,
            scores.ctypes.data,
            bearing.ctypes.data,
            opts["temp"],
            opts["mix"],
            mode,
            2 * n * n + 1,
            None,
            weights.ctypes.data,
            noise.ctypes.data,
            0,
            out.marks[i:j].ctypes.data,
            out.ticks[i:j].ctypes.data,
            out.stats[i:j].ctypes.data,
            None,
        )
        if status:
            raise ArithmeticError(f"Native CPU solver failed with code {status}")

    return tile


def metal_small(base, x, route, opts):
    marks, ticks, raw, seconds, _ = base.gpu[33](x, route, **opts)
    if not isfinite(seconds) or seconds <= 0:
        raise ArithmeticError("Missing device time")
    stats = np.stack([raw[k] for k in ("columns", "extra", "spread", "drift")], axis=1)
    return Answer(marks, ticks, stats, seconds)


def share_double(base, a, b, route, opts):
    """Extend D2.5 Share8 to twice the input counts, with the same sharding."""

    def cpu(x):
        m, t, s, _ = base.cpu(x, route, **opts)
        return Answer(m, t, s)

    def shards(x):
        width = len(x) // 8
        return [submit(cpu, x[i : i + width]) for i in range(0, len(x), width)]

    with cpu_jobs(base.pools[8]) as submit:
        large = shards(b)
        small = shards(a[: len(a) // 2])
        tail = metal_small(base, a[len(a) // 2 :], route, opts)
        prefix = collect(small)
        joined = (
            np.concatenate(pair) for pair in zip(prefix[:3], tail[:3], strict=True)
        )
        return Answer(*joined, tail.device), collect(large)


def dispatch(router, k, xs, route, opts):
    a, b = xs
    if (
        len(a) not in (2048, 4096)
        or a.shape[1:] != (33, 33)
        or b.shape != (len(a) // 16, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or opts["arm"] != "stay"
        or opts["mix"] != 1
        or opts["temp"] != 0.24
    ):
        raise ValueError("Expected a contiguous D2.6 request with the frozen stay gate")
    base = router.base
    if k == "metal":
        return router(k, xs, 8, route, opts)[1]
    if k == "share8" and len(a) == 4096:
        return share_double(base, a, b, route, opts)
    if k in ("cpu8", "forward8", "half8", "share8"):
        return previous(router, k, xs, route, opts)
    if k not in ("queue8", "tail8", "dense8"):
        raise ValueError("Unknown strategy")

    solve = tile_solver(base.cpu, route, opts)
    large = allocate(b)
    with cpu_jobs(base.pools[8]) as submit:
        pending = [submit(solve, b, large, i, i + 16) for i in range(0, len(b), 16)]
        cut = len(a) if k == "queue8" else len(a) * 3 // 4
        if k == "dense8":
            keep, selected = dense_indices(a)
            local = a[keep]
        else:
            keep, selected = slice(0, cut), slice(cut, None)
            local = a[:cut]
        prefix = allocate(local)
        for i in range(0, cut, 64):
            pending.append(submit(solve, local, prefix, i, i + 64))
        if k != "queue8":
            gpu = metal_small(base, a[selected], route, opts)
        for f in pending:
            f.result()
    if k == "queue8":
        return prefix, large
    whole = allocate(a)
    for dest, left, right in zip(whole[:3], prefix[:3], gpu[:3], strict=True):
        dest[keep] = left
        dest[selected] = right
    return whole._replace(device=gpu.device), large


@contextmanager
def runtime():
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        cpu = Engine(folder)
        gpu = {
            n: stack.enter_context(Metal(folder, n * n * count, count, packed_side=n))
            for n, count in ((33, 4096), (65, 256))
        }
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
        yield Router(Dispatcher(cpu, gpu, {8: pool}), {})
