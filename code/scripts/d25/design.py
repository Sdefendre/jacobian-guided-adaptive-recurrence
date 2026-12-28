"""Cases, schedules and predeclared comparisons for D2.5."""

import json
from pathlib import Path
from statistics import median

from scripts.d24.data import ROOT as PRIOR, build, generate, prior
from scripts.d24.router import FIXED

ROOT = Path(PRIOR).parent / "d25"
SETS = {"D": 125101, "E": 125201}
COUNTS = (128, 256, 512, 1024, 2048)
POLICIES = (*FIXED, "sequential", "cpu8", "forward8", "half8", "share8")
RIVALS = tuple(k for k in FIXED if k != "forward")
TESTS = {
    "primary": ("forward", RIVALS),
    "strict": ("forward", (*RIVALS, "sequential")),
    "overlap": ("forward", ("sequential",)),
    "parallel": ("forward", ("cpu8",)),
    "share": ("share8", ("cpu8", "forward8", "half8", "metal")),
}
LOAD_LIMIT = 32
SEEDS = tuple(range(110201, 110209))


def rebuild(until="E", cache=None):
    """Replay the committed exclusions before generating any new panel."""
    seen = prior()
    info, calibration = generate("calibration", seen)
    for filename, names in (
        ("calibration", ("calibration",)),
        ("results", ("A", "B")),
        ("direct", ("C",)),
    ):
        manifest = {}
        for name in names:
            if name == "C":
                info, _ = build(name, 124301, (2048, 512), seen)
            elif name != "calibration":
                info, _ = generate(name, seen)
            manifest.update(info)
        if manifest != json.loads((PRIOR / f"{filename}.json").read_bytes())["panels"]:
            raise ValueError(f"Changed D2.4 panels in {filename}")
    if len(seen) != 14208:
        raise ValueError("Prior layout count changed")
    cases = {}
    for i, (name, seed) in enumerate(SETS.items(), 1):
        cases[name] = build(
            name, seed, (2048, 128), seen, cache if name == until else None
        )
        if len(seen) != 14208 + i * 2176:
            raise ValueError("Layout collision")
        if name == until:
            return calibration, cases
    raise ValueError("Unknown session")


def request(batch, count):
    if count not in COUNTS:
        raise ValueError("Unexpected small batch")
    return tuple(
        tuple(x[:n] for x in side) for side, n in zip(batch, (count, 128), strict=True)
    )


def schedule(name):
    """Each block balances position and within-round carryover."""
    if name not in SETS:
        raise ValueError("Bad session")
    direction = 1 if name == "D" else -1
    counts = COUNTS[::direction]
    for i, seed in enumerate(SEEDS[::direction]):
        shift = i % len(counts)
        for j, count in enumerate(counts[shift:] + counts[:shift]):
            offset = len(counts) * i + j
            rounds = [
                [
                    POLICIES[(k + offset + r) % 10]
                    for k in (0, 1, 9, 2, 8, 3, 7, 4, 6, 5)
                ]
                for r in range(10)
            ]
            yield seed, count, [row[::direction] for row in rounds[::direction]]


def decisions(trials):
    """Compare exact medians by cross-multiplying twice the median in ns."""
    times = {k: sorted(trials[k]["wall_ns"]) for k in POLICIES}
    if any(len(v) != 10 for v in times.values()):
        raise ValueError("Incomplete rounds")
    twice = {k: t[4] + t[5] for k, t in times.items()}
    tests = {}
    for key, (candidate, options) in TESTS.items():
        best = min(options, key=twice.get)
        tests[key] = dict(best=best, passed=10 * twice[candidate] <= 9 * twice[best])
    return dict(ms={k: median(t) / 1e6 for k, t in times.items()}, tests=tests)


def threshold(groups):
    """First count for which the margin holds at every remaining tested count."""
    limit = None
    for n in reversed(COUNTS):
        pairs = groups[n]
        if len(pairs) != 16:
            raise ValueError("Expected two sessions and eight fits")
        if not all(x["tests"]["primary"]["passed"] for x in pairs):
            break
        limit = n
    return limit
