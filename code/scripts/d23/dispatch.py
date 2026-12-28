"""One synchronous request. Only token arrays and frozen parameters enter here."""

from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from typing import NamedTuple
import tempfile

import numpy as np

from scripts.d21.engine import Engine
from scripts.d22.metal import Metal

POLICIES = ("cpu", "gpu", "split", "overlap", "pair", "cpu2", "cpu8", "overlap8")
SIDES = (33, 65)


class Answer(NamedTuple):
    marks: np.ndarray
    ticks: np.ndarray
    stats: np.ndarray
    device: float = 0.0


def collect(jobs):
    """Restore input order even if the last chunk finishes first."""
    parts = [job.result() for job in jobs]
    return Answer(*(np.concatenate(col) for col in zip(*(p[:3] for p in parts))))


@contextmanager
def cpu_jobs(pool):
    """On failure, drain just this request before the caller can reuse the pool."""
    jobs = []

    def submit(fn, *args):
        job = pool.submit(fn, *args)
        jobs.append(job)
        return job

    try:
        yield submit
    except BaseException:
        # Preserve the original error even if a sibling CPU task also failed.
        wait([job for job in jobs if not job.cancel()])
        raise


class Dispatcher:
    """One caller at a time. Each Metal context has its own mutable buffers."""

    def __init__(self, cpu, gpu, pools):
        self.cpu, self.gpu, self.pools = cpu, gpu, pools

    def __call__(self, policy, inputs, route, opts):
        small, large = inputs
        if any(
            x.ndim != 3 or x.shape[1:] != (n, n) or not len(x)
            for x, n in zip(inputs, SIDES, strict=True)
        ):
            raise ValueError("Expected nonempty 33 and 65 batches")
        if opts["arm"] != "stay" or opts["mix"] != 1 or opts["temp"] != 0.24:
            raise ValueError("Expected the D2.2 full-sharpening stay gate")

        def cpu(x):
            m, t, stats, _ = self.cpu(x, route, **opts)
            return Answer(m, t, stats)

        def gpu(x):
            m, t, raw, seconds, _ = self.gpu[x.shape[1]](x, route, **opts)
            if not seconds > 0:
                raise ArithmeticError("Missing device timing")
            stats = np.stack(
                [raw[k] for k in ("columns", "extra", "spread", "drift")], axis=1
            )
            return Answer(m, t, stats, seconds)

        if policy == "cpu":
            return cpu(small), cpu(large)
        if policy == "gpu":
            return gpu(small), gpu(large)
        if policy == "split":
            return gpu(small), cpu(large)
        if policy in ("overlap", "pair"):
            with cpu_jobs(self.pools[2]) as submit:
                pending = submit(cpu, large)
                first = gpu(small) if policy == "overlap" else cpu(small)
                return first, pending.result()
        if policy not in ("cpu2", "cpu8", "overlap8"):
            raise ValueError(f"Unknown policy {policy}")
        workers = 2 if policy == "cpu2" else 8
        if any(len(x) % workers for x in inputs):
            raise ValueError("CPU shards must have equal size")

        def shards(x):
            width = len(x) // workers
            return [submit(cpu, x[i : i + width]) for i in range(0, len(x), width)]

        with cpu_jobs(self.pools[workers]) as submit:
            large_jobs = shards(large)
            first = gpu(small) if policy == "overlap8" else collect(shards(small))
            return first, collect(large_jobs)


@contextmanager
def runtime(count=512):
    """Compile engines, reserve shared buffers, and keep CPU pools across calls."""
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        cpu = Engine(folder)
        gpu = {
            n: stack.enter_context(Metal(folder, count * n * n, count, packed_side=n))
            for n in SIDES
        }
        pools = {
            n: stack.enter_context(ThreadPoolExecutor(max_workers=n)) for n in (2, 8)
        }
        yield Dispatcher(cpu, gpu, pools)
