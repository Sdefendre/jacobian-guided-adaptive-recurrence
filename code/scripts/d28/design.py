"""Frozen D2.8 timings and decisions."""

from scripts.d27.design import ROOT as PREVIOUS, SEEDS as SEEDS, SESSIONS as SESSIONS

ROOT = PREVIOUS.parent / "d28"
MIXES = {
    "I0": (0, 0, 1024, 1024),
    "I256": (256, 0, 896, 896),
    "I448": (448, 0, 800, 800),
    "I511": (511, 0, 769, 768),
    "I512": (512, 0, 768, 768),
    "I683": (683, 0, 683, 682),
    "Balanced": (512, 512, 512, 512),
    "Rooms": (171, 1536, 171, 170),
    "Fork-heavy": (64, 64, 128, 1792),
    "Slalom-heavy": (64, 64, 1792, 128),
    "Room edge": (0, 512, 768, 768),
    "Room surplus": (0, 768, 1152, 128),
}
MAIN = tuple(MIXES)[:8]
SHIFT = tuple(MIXES)[8:]
CANDIDATES = ("gate8", "flex8")
BRANCHES = ("queue8", "fixed512")
POLICIES = ("cpu8", "metal", "queue8", "span8", "fixed256", "fixed512", *CANDIDATES)
RIVALS = {
    "best": BRANCHES,
    "cpu": ("cpu8", "queue8"),
    **{k: (k,) for k in POLICIES},
}


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    slots = (5, 1, 9, 4, 7, 10, 2, 12, 6, 3, 11, 8)[::direction]
    for j, seed in enumerate(SEEDS[::direction]):
        start = 5 * j % len(slots)
        for i, slot in enumerate(slots[start:] + slots[:start]):
            offset = j * len(slots) + i
            rounds = [
                [POLICIES[(k + offset + r) % 8] for k in (0, 1, 7, 2, 6, 3, 5, 4)]
                for r in range(8)
            ]
            yield (
                seed,
                tuple(MIXES)[slot - 1],
                [row[::direction] for row in rounds[::direction]],
            )


def twice_median(values):
    if len(values) != 8 or any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("Expected eight positive integer times")
    return sum(sorted(values)[3:5])


def decide(trials):
    if set(trials) != set(POLICIES):
        raise ValueError("Wrong strategies")
    times = {k: twice_median(trials[k]["wall_ns"]) for k in POLICIES}
    best = min(BRANCHES, key=times.get)
    return dict(
        twice_ns=times,
        winner=min(times, key=times.get),
        best=best,
        within={a: 10 * times[a] <= 11 * times[best] for a in CANDIDATES},
    )


def compare(result, arm, comparator):
    times = result["twice_ns"]
    reference = min(RIVALS[comparator], key=times.get)
    a, b = times[arm], times[reference]
    return dict(
        baseline=reference, win=a < b, saved=10 * a <= 9 * b, within=10 * a <= 11 * b
    )


def verdict(results, arm):
    if not results:
        raise ValueError("Empty cohort")
    totals = {k: sum(v["twice_ns"][k] for v in results) for k in POLICIES}
    within = sum(v["within"][arm] for v in results)
    beats = all(totals[arm] < totals[k] for k in BRANCHES)
    return dict(
        beats_both=beats, within=within, passed=beats and within == len(results)
    )
