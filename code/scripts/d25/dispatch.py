"""Eight-worker split of the small batch. Preserve every D2.4 engine."""

from concurrent.futures import wait
from math import isfinite

import numpy as np

from scripts.d23.dispatch import Answer, collect
from scripts.d24.router import FIXED
from .design import COUNTS


def dispatch(router, policy, inputs, route, opts):
    if policy in FIXED:
        return router(policy, inputs, 1, route, opts)[1]
    if policy == "sequential":
        return router.base("split", inputs, route, opts)
    if policy in ("cpu8", "forward8", "half8"):
        return router(policy[:-1], inputs, 8, route, opts)[1]
    if policy != "share8":
        raise ValueError("Unknown policy")
    a, b = inputs
    if (
        a.shape[1:] != (33, 33)
        or len(a) not in COUNTS
        or b.shape != (128, 65, 65)
        or opts["arm"] != "stay"
        or opts["mix"] != 1
        or opts["temp"] != 0.24
    ):
        raise ValueError("Expected a registered D2.5 request")
    base = router.base
    cut = len(a) // 2

    def cpu(batch):
        marks, ticks, stats, _ = base.cpu(batch, route, **opts)
        return Answer(marks, ticks, stats)

    jobs = []

    def submit(batch):
        start = len(jobs)
        width = len(batch) // 8
        for i in range(0, len(batch), width):
            jobs.append(base.pools[8].submit(cpu, batch[i : i + width]))
        return jobs[start:]

    try:
        large = submit(b)
        small = submit(a[:cut])
        marks, ticks, raw, seconds, _ = base.gpu[33](a[cut:], route, **opts)
        if not isfinite(seconds) or seconds <= 0:
            raise ArithmeticError("Missing GPU time")
        stats = np.stack(
            [raw[k] for k in ("columns", "extra", "spread", "drift")], axis=1
        )
        prefix = collect(small)
        joined = (
            np.concatenate(pair)
            for pair in zip(prefix[:3], (marks, ticks, stats), strict=True)
        )
        return Answer(*joined, seconds), collect(large)
    except BaseException:
        # Include partially submitted batches. Sibling errors must not mask the cause.
        wait([job for job in jobs if not job.cancel()])
        raise
