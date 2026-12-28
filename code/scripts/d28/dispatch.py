"""One synchronous request. Start the large CPU jobs before scanning small inputs."""

from contextlib import contextmanager
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns
import numpy as np

from scripts.d26.dispatch import allocate, metal_small, tile_solver, runtime as engines
from scripts.d27.dispatch import dispatch as previous
from .design import POLICIES


class Scanner:
    def __init__(self, directory):
        library = Path(directory) / "scan.dylib"
        subprocess.run(
            [
                "clang++",
                "-O3",
                "-std=c++17",
                "-dynamiclib",
                str(Path(__file__).with_name("scan.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        self.scan = ct.CDLL(str(library)).scan_lines
        self.scan.argtypes = [ct.c_void_p, ct.c_void_p]
        self.scan.restype = None

    def __call__(self, x):
        if x.shape != (2048, 33, 33) or x.dtype != np.uint8 or not x.flags.c_contiguous:
            raise ValueError("Expected 2048 contiguous uint8 side-33 grids")
        scores = np.empty(2048, np.uint8)
        self.scan(x.ctypes.data, scores.ctypes.data)
        return scores


@contextmanager
def runtime():
    with tempfile.TemporaryDirectory() as directory, engines() as router:
        yield router, Scanner(directory)


def select(scores, policy):
    """Count before sorting, avoiding a sort when the CPU takes the whole batch."""
    if policy == "fixed512":
        n = 512
    elif policy == "fixed256":
        n = 256
    elif policy in ("gate8", "flex8"):
        available = np.count_nonzero(scores <= 5)
        step = 512 if policy == "gate8" else 64
        n = min(512, available // step * step)
    else:
        raise ValueError("Unknown native policy")
    if not n:
        return slice(None), np.empty(0, dtype=np.intp)
    selected = np.argsort(scores, kind="stable")[:n]
    keep = np.ones(len(scores), bool)
    keep[selected] = False
    return np.flatnonzero(keep), selected


def dispatch(runtime, policy, xs, route, model):
    router, scan = runtime
    if policy not in POLICIES:
        raise ValueError("Unexpected policy")
    if policy in ("cpu8", "queue8", "metal", "span8"):
        out, chosen, elapsed = previous(router, policy, xs, route, model, 0)
        return out, chosen, elapsed, None
    a, b = xs
    if (
        a.shape != (2048, 33, 33)
        or b.shape != (128, 65, 65)
        or any(x.dtype != np.uint8 or not x.flags.c_contiguous for x in xs)
        or (model["arm"], model["mix"], model["temp"]) != ("stay", 1, 0.24)
    ):
        raise ValueError("Expected a frozen D2.8 request")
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
