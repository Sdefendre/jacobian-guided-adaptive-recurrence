"""Two sizes, common layouts, disjoint fresh panels and balanced timing order."""

import json
import numpy as np

from scripts.d24.data import ROOT as D24, build, generate, prior
from scripts.d25.design import ROOT as D25, SEEDS, SETS
from .pilot import ROOT as ROOT

FRESH = {"F": 126101, "G": 126201, "H": 126301, "I": 126401}
ORDER = {
    "first": ("D", "F", "E", "G", "DE", "FG"),
    "second": ("HI", "DE", "I", "E", "H", "D"),
}
POLICIES = ("cpu8", "metal", "forward8", "half8", "share8", "queue8", "tail8", "dense8")
CPU = ("cpu8", "queue8")
TESTS = {
    "primary": ("dense8", CPU),
    "all": ("dense8", POLICIES[:-1]),
    "cpu": ("dense8", ("cpu8",)),
    "queue": ("dense8", ("queue8",)),
    "selection": ("dense8", ("tail8",)),
    "previous": ("dense8", ("share8",)),
    "tail": ("tail8", CPU),
    "balance": ("queue8", ("cpu8",)),
}


def join(a, b):
    return tuple(
        tuple(np.concatenate(pair) for pair in zip(u, v, strict=True))
        for u, v in zip(a, b, strict=True)
    )


def rebuild(until="second", cache=None):
    """Independently rebuild the D2.5 exclusions, then extend the same seen set."""
    if until not in ORDER:
        raise ValueError("Unknown session")
    seen = prior()

    def verify(label, manifest):
        if json.loads((D24 / (label + ".json")).read_bytes())["panels"] != manifest:
            raise ValueError("D2.4 layouts changed")

    info, calibration = generate("calibration", seen)
    verify("calibration", info)
    verify("results", {**generate("A", seen)[0], **generate("B", seen)[0]})
    verify("direct", build("C", 124301, (2048, 512), seen)[0])
    panels, batches = {}, {}
    for i, (name, seed) in enumerate({**SETS, **FRESH}.items(), 1):
        dest = cache if name in FRESH and name in ORDER[until] else None
        panels[name], batches[name] = build(name, seed, (2048, 128), seen, dest)
        if len(seen) != 14208 + 2176 * i:
            raise ValueError("Duplicate layout")
        if (
            name in SETS
            and json.loads((D25 / f"{name}.json").read_bytes())["panels"]
            != panels[name]
        ):
            raise ValueError("Unmatched replay set")
        if name == ("G" if until == "first" else "I"):
            break
    for name in ("DE", "FG", "HI"):
        if name[-1] in batches:
            batches[name] = join(*(batches[k] for k in name))
    return calibration, panels, batches


def schedule(session):
    names = ORDER[session]
    step = 1 if session == "first" else -1
    for i, seed in enumerate(SEEDS[::step]):
        j = i % len(names)
        for pos, name in enumerate(names[j:] + names[:j]):
            offset = i * len(names) + pos
            rounds = [
                [POLICIES[(k + offset + r) % 8] for k in (0, 1, 7, 2, 6, 3, 5, 4)]
                for r in range(8)
            ]
            yield seed, name, [row[::step] for row in rounds[::step]]


def decision(trials):
    if set(trials) != set(POLICIES):
        raise ValueError("Missing or unexpected strategy")
    twice = {}
    for k in POLICIES:
        times = sorted(trials[k]["wall_ns"])
        if len(times) != 8 or any(type(v) is not int or v <= 0 for v in times):
            raise ValueError("Invalid timing")
        twice[k] = times[3] + times[4]
    tests = {}
    for tag, (candidate, rivals) in TESTS.items():
        best = min(rivals, key=twice.get)
        tests[tag] = dict(best=best, passed=10 * twice[candidate] <= 9 * twice[best])
    return dict(
        ms={k: v / 2e6 for k, v in twice.items()},
        tests=tests,
        winner=min(twice, key=twice.get),
    )
