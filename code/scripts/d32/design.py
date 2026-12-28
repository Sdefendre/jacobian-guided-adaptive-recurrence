"""D3.2 frozen scheduling and comparisons."""

from scripts.d31.design import (
    ROOT as PREVIOUS,
    SEEDS as SEEDS,
    SESSIONS as SESSIONS,
    MIXES as OLD,
    SHIFT as SHIFT,
)

ROOT = PREVIOUS.parent / "d32"
SLALOMS = (128, 512, 704, 768, 831, 832, 864, 895, 896, 897, 960, 1792)
BOUNDARY = {
    "Q127-895": (127, 895),
    "Q128-895": (128, 895),
    "Q127-896": (127, 896),
    "Q128-896": (128, 896),
}
MAIN = tuple(f"S{n}" for n in SLALOMS)
MIXES = {
    **{f"S{n}": (64, 64, n, 1920 - n) for n in SLALOMS},
    **{k: OLD[f"S{n}"] for k, (_, n) in BOUNDARY.items()},
    **{k: OLD[k] for k in SHIFT},
}
COHORTS = {"main": MAIN, "boundary": tuple(BOUNDARY), "transfer": SHIFT}
CANDIDATES = ("step8", "stepaxes", "guard8")
BRANCHES = ("flex8", "fixedaxes")
REPEATS = {"flexrepeat": "flex8", "fixedrepeat": "fixedaxes"}
POLICIES = ("cpu8", "metal", *BRANCHES, *REPEATS, "fixed256", *CANDIDATES)
RIVALS = {"best": BRANCHES, "repeat": tuple(REPEATS), **{k: (k,) for k in POLICIES}}


def schedule(session):
    direction = (1, -1)[SESSIONS.index(session)]
    slots = (
        9,
        18,
        1,
        14,
        21,
        7,
        12,
        3,
        24,
        8,
        15,
        2,
        20,
        6,
        16,
        17,
        4,
        23,
        10,
        5,
        19,
        11,
        13,
        22,
    )[::direction]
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
