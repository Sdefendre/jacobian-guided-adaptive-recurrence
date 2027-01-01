"""D3.6 allocation, balanced timing and exact calibration accounting."""

from statistics import median
from scripts.d35 import design as previous

ROOT = previous.ROOT.parent / "d36"
SEEDS, SESSIONS = previous.SEEDS, previous.SESSIONS
MIXES, COHORTS, BOUNDARY = previous.MIXES, previous.COHORTS, previous.BOUNDARY
CANDIDATES = ("calibrated", "direct256")
BRANCHES = previous.BRANCHES
REPEATS = dict(
    flexrepeat="flex8",
    fixedrepeat="fixedaxes",
    directrepeat="direct256",
    fixed128repeat="fixed128",
    calrepeat="calibrated",
)
POLICIES = (
    *previous.POLICIES[:8],
    "fixed128",
    "fixed128repeat",
    "calibrated",
    "calrepeat",
)
COUNT = len(MIXES) * len(POLICIES)
CALIBRATION = (64, 64, 512, 1408)


def disputed(q, broad):
    return 0 < q < 256 and 640 <= broad < 768


def calibration_order(session, seed):
    i = SESSIONS.index(session)
    j = SEEDS[:: 1 - 2 * i].index(seed)
    return [
        arm
        for r in range(3)
        for arm in ("fixed128", "fixedaxes")[:: 1 - 2 * ((i + j + r) % 2)]
    ]


def choose(calls):
    cpu = median(r["finish_ns"][0] for r in calls if r["arm"] == "fixed128")
    metal = median(r["finish_ns"][2] for r in calls if r["arm"] == "fixedaxes")
    return dict(cpu128_ns=cpu, metal256_ns=metal, choice=256 if cpu > metal else 128)


def quality(samples, blocks):
    wall = mono = 0
    gaps = []
    worst = drift = high = 0
    for i, b in enumerate(blocks):
        dw, dm = b["elapsed_wall_ns"] - wall, b["elapsed_ns"] - mono
        if dm <= 0:
            raise ValueError("Non-increasing monotonic clock")
        wall, mono = b["elapsed_wall_ns"], b["elapsed_ns"]
        worst = max(worst, dw)
        drift = max(drift, abs(dw - dm))
        if dw > 60_000_000_000 or abs(dw - dm) > 5_000_000_000:
            gaps.append(dict(index=i, wall_ns=dw, monotonic_ns=dm))
        high += b["load"] > 32
    settled = len(samples) >= 3 and all(v <= 32 for _, v in samples[-3:])
    return dict(
        settled=settled,
        above=high,
        gaps=gaps,
        max_interval_ns=worst,
        max_skew_ns=drift,
        clean=settled and not gaps and 10 * high <= len(blocks),
    )


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    names = tuple(MIXES)
    slots = tuple(names[(8 + 13 * i) % len(names)] for i in range(len(names)))[
        ::direction
    ]
    for j, seed in enumerate(SEEDS[::direction]):
        start = 7 * j % len(slots)
        for i, batch in enumerate(slots[start:] + slots[:start]):
            offset = j * len(slots) + i
            rounds = [
                [
                    POLICIES[(k + offset + r) % 12]
                    for k in (0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6)
                ]
                for r in range(12)
            ]
            yield seed, batch, [row[::direction] for row in rounds[::direction]]


def twice_median(values):
    if len(values) != 12 or any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("Expected twelve positive integer times")
    return sum(sorted(values)[5:7])


def decide(trials, price):
    if set(trials) != set(POLICIES) or type(price) is not int or price <= 0:
        raise ValueError("Wrong policies or price")
    raw = {k: twice_median(trials[k]["wall_ns"]) for k in POLICIES}
    times = {
        k: v * COUNT + (2 * price if k in ("calibrated", "calrepeat") else 0)
        for k, v in raw.items()
    }
    best = min(BRANCHES, key=times.get)
    return dict(
        twice_ns=raw,
        units=times,
        best=best,
        within={a: 10 * times[a] <= 11 * times[best] for a in CANDIDATES},
    )


def verdict(rows, arm):
    if not rows:
        raise ValueError("Empty cohort")
    totals = {k: sum(r["units"][k] for r in rows) for k in (*BRANCHES, arm)}
    within = sum(r["within"][arm] for r in rows)
    beats = all(totals[arm] < totals[k] for k in BRANCHES)
    return dict(beats_both=beats, within=within, passed=beats and within == len(rows))
