"""D3.8 balanced crossover and independent controlled batches."""

from scripts.d34 import design as previous
from scripts.d36.design import twice_median, quality as quality

ROOT = previous.ROOT.parent / "d38"
SEEDS, SESSIONS = previous.SEEDS, previous.SESSIONS
BOUNDARY = {
    f"Q{q}-{suffix}": (q, s)
    for q in (127, 128)
    for suffix, s in (
        ("511", 511),
        *((f"512{c}", 512) for c in "abcdefgh"),
        ("513", 513),
    )
}
MIXES = {
    **previous.MIXES,
    **{name: (64, 64, s, 1920 - s) for name, (_, s) in BOUNDARY.items()},
}
COHORTS = {**previous.COHORTS, "boundary": tuple(BOUNDARY)}
CANDIDATES = ("floor128", "direct256")
BRANCHES = previous.BRANCHES
REPEATS = dict(
    flexrepeat="flex8",
    fixedrepeat="fixedaxes",
    directrepeat="direct256",
    fixed64repeat="fixed64",
    floorrepeat="floor128",
)
POLICIES = (
    "cpu8",
    "metal",
    *BRANCHES,
    "flexrepeat",
    "fixedrepeat",
    "direct256",
    "directrepeat",
    "fixed64",
    "fixed64repeat",
    "floor128",
    "floorrepeat",
)


def fit_order(session):
    return (SEEDS[5:] + SEEDS[:5])[:: (1, -1)[SESSIONS.index(session)]]


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    names = tuple(MIXES)
    slots = tuple(names[(8 + 13 * i) % len(names)] for i in range(len(names)))[
        ::direction
    ]
    for j, seed in enumerate(fit_order(session)):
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
