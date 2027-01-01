"""D3.5 extends D3.4 with independent controlled batches at the switch."""

from scripts.d34 import design as previous
from scripts.d32.design import twice_median

ROOT = previous.ROOT.parent / "d35"
SEEDS, SESSIONS = previous.SEEDS, previous.SESSIONS
BOUNDARY = {
    f"Q{q}-{suffix}": (q, s)
    for q in (127, 128)
    for suffix, s in (("511", 511), ("512a", 512), ("512b", 512), ("513", 513))
}
MIXES = {
    **previous.MIXES,
    **{name: (64, 64, s, 1920 - s) for name, (_, s) in BOUNDARY.items()},
}
COHORTS = {**previous.COHORTS, "boundary": tuple(BOUNDARY)}
CANDIDATES = ("switch640", "direct256")
BRANCHES = previous.BRANCHES
REPEATS = {**previous.REPEATS, "switchrepeat": "switch640"}
POLICIES = (
    "cpu8",
    "metal",
    *BRANCHES,
    "flexrepeat",
    "fixedrepeat",
    "direct256",
    "directrepeat",
    "switch640",
    "switchrepeat",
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
