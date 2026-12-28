"""D3.1 frozen scheduling and comparisons."""

from scripts.d30.design import (
    ROOT as PREVIOUS,
    SEEDS as SEEDS,
    SESSIONS as SESSIONS,
    MIXES as OLD,
    SHIFT as SHIFT,
)

ROOT = PREVIOUS.parent / "d31"
SLALOMS = (128, 512, 704, 768, 800, 831, 832, 833, 864, 895, 896, 1792)
MAIN = tuple(f"S{n}" for n in SLALOMS)
MIXES = {
    **{f"S{n}": (64, 64, n, 1920 - n) for n in SLALOMS},
    **{k: OLD[k] for k in SHIFT},
}
CANDIDATES = ("switch8", "order8", "early8", "step8")
BRANCHES = ("flex8", "fixed256")
REPEATS = {"flexrepeat": "flex8", "fixedrepeat": "fixed256"}
POLICIES = ("cpu8", "metal", *BRANCHES, *REPEATS, *CANDIDATES)
RIVALS = {"best": BRANCHES, "repeat": tuple(REPEATS), **{k: (k,) for k in POLICIES}}


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    slots = (9, 14, 1, 18, 7, 12, 3, 20, 8, 15, 2, 17, 6, 13, 4, 19, 10, 5, 16, 11)[
        ::direction
    ]
    for j, seed in enumerate(SEEDS[::direction]):
        start = 7 * j % len(slots)
        for i, slot in enumerate(slots[start:] + slots[:start]):
            offset = j * len(slots) + i
            rounds = [
                [
                    POLICIES[(k + offset + r) % 10]
                    for k in (0, 1, 9, 2, 8, 3, 7, 4, 6, 5)
                ]
                for r in range(10)
            ]
            yield (
                seed,
                tuple(MIXES)[slot - 1],
                [row[::direction] for row in rounds[::direction]],
            )


def twice_median(values):
    if len(values) != 10 or any(type(v) is not int or v <= 0 for v in values):
        raise ValueError("Expected ten positive integer times")
    return sum(sorted(values)[4:6])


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
