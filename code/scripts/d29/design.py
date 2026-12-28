"""D2.9 mixtures, timing order and prespecified comparisons."""

from scripts.d28.design import (
    ROOT as PREVIOUS,
    SEEDS as SEEDS,
    SESSIONS as SESSIONS,
    twice_median,
)

ROOT = PREVIOUS.parent / "d29"
MIXES = {
    **{
        f"S{n}": (64, 64, n, 1920 - n)
        for n in (128, 512, 960, 1280, 1440, 1536, 1664, 1792)
    },
    "Pure slalom": (0, 0, 2048, 0),
    "Half forks": (0, 0, 1024, 1024),
    "Low 64": (32, 32, 1728, 256),
    "Low 192": (96, 96, 384, 1472),
    "Edge 255": (255, 0, 1536, 257),
    "Edge 256": (256, 0, 1536, 256),
    "Islands 448": (448, 0, 800, 800),
    "Balanced": (512, 512, 512, 512),
}
MAIN = tuple(MIXES)[:8]
SHIFT = tuple(MIXES)[8:]
CANDIDATES = ("boost8", "slope8")
BRANCHES = ("flex8", "fixed256")
POLICIES = ("cpu8", "metal", "queue8", "fixed512", "fixed256", "flex8", *CANDIDATES)
RIVALS = {
    "best": BRANCHES,
    "d28": ("queue8", "fixed512"),
    **{k: (k,) for k in POLICIES},
}


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    slots = (5, 10, 1, 14, 7, 12, 3, 16, 8, 11, 2, 15, 6, 9, 4, 13)[::direction]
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
