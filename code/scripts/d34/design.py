"""Cohorts, balanced rounds and scoring for the registered D3.4 test."""

from scripts.d33 import design as previous
from scripts.d32.design import twice_median

ROOT = previous.ROOT.parent / "d34"
SEEDS, SESSIONS = previous.SEEDS, previous.SESSIONS
MAIN, TRANSFER = previous.MAIN, previous.TRANSFER
EXTRA = {
    f"S{n}-{i}": (64, 64, n, 1920 - n)
    for i, n in enumerate(
        (
            160,
            192,
            256,
            320,
            383,
            384,
            416,
            448,
            512,
            576,
            639,
            640,
            672,
            704,
            736,
            767,
        ),
        1,
    )
}
MIXES = {
    **{k: previous.MIXES[k] for k in MAIN},
    **EXTRA,
    **{k: previous.MIXES[k] for k in TRANSFER},
}
COHORTS = {"main": MAIN, "extra": tuple(EXTRA), "transfer": TRANSFER}
CANDIDATES = ("direct256", "earlyaxes", "lowjump")
BRANCHES = previous.BRANCHES
REPEATS = {
    "flexrepeat": "flex8",
    "fixedrepeat": "fixedaxes",
    "directrepeat": "direct256",
}
POLICIES = (
    "cpu8",
    "metal",
    *BRANCHES,
    "flexrepeat",
    "fixedrepeat",
    "earlyaxes",
    "direct256",
    "directrepeat",
    "lowjump",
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
                    POLICIES[(k + offset + r) % 10]
                    for k in (0, 1, 9, 2, 8, 3, 7, 4, 6, 5)
                ]
                for r in range(10)
            ]
            yield seed, batch, [row[::direction] for row in rounds[::direction]]


def decide(trials):
    if set(trials) != set(POLICIES):
        raise ValueError("Wrong policies")
    times = {k: twice_median(trials[k]["wall_ns"]) for k in POLICIES}
    best = min(BRANCHES, key=times.get)
    return dict(
        twice_ns=times,
        winner=min(times, key=times.get),
        best=best,
        within={a: 10 * times[a] <= 11 * times[best] for a in CANDIDATES},
    )


def verdict(rows, arm):
    if not rows:
        raise ValueError("Empty cohort")
    totals = {k: sum(r["twice_ns"][k] for r in rows) for k in (*BRANCHES, arm)}
    within = sum(r["within"][arm] for r in rows)
    beats = all(totals[arm] < totals[k] for k in BRANCHES)
    return dict(beats_both=beats, within=within, passed=beats and within == len(rows))
