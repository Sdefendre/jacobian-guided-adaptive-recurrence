"""Route only by observable batch counts and available CPU solver workers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import tempfile
import numpy as np

from scripts.d21.engine import Engine
from scripts.d22.metal import Metal
from scripts.d23.dispatch import Dispatcher, Answer, collect, cpu_jobs
from .data import CELLS

FIXED = ("cpu", "metal", "forward", "reverse", "half")
POLICIES = (*FIXED, "adaptive")


class Router:
    """Reuse D2.3's native engines and call each packed Metal context serially."""

    def __init__(self, base, table):
        self.base = base
        self.plans = {}
        for cell, choice in table.items():
            if choice not in FIXED:
                raise ValueError("Invalid calibration choice")
            self.plans[CELLS[cell]] = choice

    def __call__(self, policy, inputs, workers, route, opts):
        a, b = inputs
        if (
            workers not in (1, 8)
            or a.shape[1:] != (33, 33)
            or b.shape[1:] != (65, 65)
            or not len(a)
            or not len(b)
            or opts["arm"] != "stay"
            or opts["mix"] != 1
            or opts["temp"] != 0.24
        ):
            raise ValueError("Invalid request, capacity or model")
        if policy == "adaptive":
            policy = self.plans.get(((len(a), len(b)), workers))
            if not policy:
                raise ValueError("Uncalibrated batch")
        if policy == "cpu":
            return policy, self.base(
                "cpu" if workers == 1 else "cpu8", inputs, route, opts
            )
        if policy == "metal":
            return policy, self.base("gpu", inputs, route, opts)
        if policy == "forward":
            return policy, self.base(
                "overlap" if workers == 1 else "overlap8", inputs, route, opts
            )
        if policy not in ("reverse", "half"):
            raise ValueError("Unknown policy")
        cut = len(b) // 2 if policy == "half" else 0
        if len(a) % workers or cut % workers or (policy == "half" and len(b) % 2):
            raise ValueError("Unequal shards")

        def cpu(x):
            m, t, s, _ = self.base.cpu(x, route, **opts)
            return Answer(m, t, s)

        def shards(x):
            width = len(x) // workers
            return [submit(cpu, x[j : j + width]) for j in range(0, len(x), width)]

        def serial():
            first = cpu(b[:cut]) if cut else None
            return cpu(a), first

        with cpu_jobs(self.base.pools[2 if workers == 1 else 8]) as submit:
            if workers == 1:
                pending = submit(serial)
            else:
                large = shards(b[:cut]) if cut else None
                small = shards(a)

            m, t, raw, seconds, _ = self.base.gpu[65](b[cut:], route, **opts)
            if not seconds > 0:
                raise ArithmeticError("Missing device timing")
            stats = np.stack(
                [raw[k] for k in ("columns", "extra", "spread", "drift")], axis=1
            )
            if workers == 1:
                left, prefix = pending.result()
            else:
                left = collect(small)
                prefix = collect(large) if cut else None
        if prefix is not None:
            m, t, stats = (
                np.concatenate(pair)
                for pair in zip(prefix[:3], (m, t, stats), strict=True)
            )
        return policy, (left, Answer(m, t, stats, seconds))


@contextmanager
def runtime(table):
    with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
        cpu = Engine(folder)
        gpu = {
            n: stack.enter_context(Metal(folder, n * n * count, count, packed_side=n))
            for n, count in ((33, 2048), (65, 512))
        }
        pools = {
            n: stack.enter_context(ThreadPoolExecutor(max_workers=n)) for n in (2, 8)
        }
        yield Router(Dispatcher(cpu, gpu, pools), table)
