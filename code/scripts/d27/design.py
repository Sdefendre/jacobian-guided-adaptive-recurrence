"""Frozen conditions, random streams, balanced timing and paired decisions."""

from scripts.d25.design import SEEDS as SEEDS
from scripts.d26.design import ROOT as PREVIOUS

ROOT = PREVIOUS.parent / "d27"
SESSIONS = ("first", "second")
ROOMS = (0, 256, 512, 1024, 1536, 2048)
HYBRIDS = ("tail8", "random8", "dense8", "sort8", "span8")
POLICIES = ("cpu8", "metal", "queue8", *HYBRIDS)
CPU = ("cpu8", "queue8")
BASE = ("random8", "tail8")
TESTS = {
    "selection": ("dense8", BASE),
    "random": ("dense8", ("random8",)),
    "tail": ("dense8", ("tail8",)),
    **{k: (k, CPU) for k in HYBRIDS},
    "order": ("sort8", ("random8",)),
    "span": ("span8", BASE),
    "density": ("span8", ("dense8",)),
}


def start(session):
    return 127000 + 1000 * SESSIONS.index(session)


def draw_seed(session, rooms, fit):
    return start(session) + 500 + 10 * (1 + ROOMS.index(rooms)) + SEEDS.index(fit)


def counts(rooms):
    if rooms not in ROOMS:
        raise ValueError("Unknown room mixture")
    n, r = divmod(2048 - rooms, 3)
    return n + (r > 0), rooms, n + (r > 1), n


def schedule(session):
    step = (1, -1)[SESSIONS.index(session)]
    names = (512, 0, 1536, 256, 2048, 1024)[::step]
    for i, seed in enumerate(SEEDS[::step]):
        j = i % len(names)
        for pos, rooms in enumerate(names[j:] + names[:j]):
            offset = i * len(names) + pos
            rounds = [
                [POLICIES[(k + offset + r) % 8] for k in (0, 1, 7, 2, 6, 3, 5, 4)]
                for r in range(8)
            ]
            yield seed, rooms, [row[::step] for row in rounds[::step]]


def decision(trials):
    if set(trials) != set(POLICIES):
        raise ValueError("Missing or unexpected strategy")
    twice = {}
    for k in POLICIES:
        times = sorted(trials[k]["wall_ns"])
        if len(times) != 8 or any(type(v) is not int or v <= 0 for v in times):
            raise ValueError("Invalid caller timing")
        twice[k] = times[3] + times[4]
    tests = {}
    for tag, (candidate, rivals) in TESTS.items():
        best = min(rivals, key=twice.get)
        a, b = twice[candidate], twice[best]
        tests[tag] = dict(best=best, win=a < b, passed=10 * a <= 9 * b)
    return dict(
        ms={k: v / 2e6 for k, v in twice.items()},
        tests=tests,
        winner=min(twice, key=twice.get),
    )
