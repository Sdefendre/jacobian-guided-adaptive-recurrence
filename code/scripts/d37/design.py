"""Registered D3.7 crossover schedule and exact cost accounting."""

from scripts.d36 import design as previous
from scripts.d36.design import (
    COUNT as COUNT,
    COHORTS as COHORTS,
    BOUNDARY as BOUNDARY,
    BRANCHES as BRANCHES,
    CALIBRATION as CALIBRATION,
    SEEDS as SEEDS,
    SESSIONS as SESSIONS,
    MIXES as MIXES,
    choose as choose,
    quality as quality,
    disputed as disputed,
    verdict as verdict,
)

ROOT = previous.ROOT.parent / "d37"
PASSES = ("short", "long")
SWITCH = {"switch640": "fixed128", "switchrepeat": "fixed128repeat"}
POLICIES = (*previous.POLICIES[:8], *SWITCH, *previous.POLICIES[10:])
CANDIDATES = ("calibrated", "direct256", "switch640")


def fit_order(session):
    return (SEEDS[3:] + SEEDS[:3])[:: (1, -1)[SESSIONS.index(session)]]


def pass_order(session, seed):
    j = fit_order(session).index(seed)
    return PASSES[:: 1 - 2 * (j % 2)]


def calibration_order(session, seed, method):
    j = fit_order(session).index(seed)
    return [
        arm
        for r in range((1, 3)[PASSES.index(method)])
        for arm in ("fixed128", "fixedaxes")[:: 1 - 2 * ((j // 2 + r) % 2)]
    ]


def schedule(session):
    """Reuse the previous balanced grid while rotating which fit starts."""
    mapping = dict(zip(previous.POLICIES, POLICIES, strict=True))
    old = iter(previous.schedule(session))
    for seed in fit_order(session):
        group = []
        for _ in MIXES:
            _, name, order = next(old)
            group.append((name, [[mapping[k] for k in row] for row in order]))
        for method in pass_order(session, seed):
            for name, order in group:
                yield seed, method, name, order


def slots(mapping):
    """The D3.6 validator checks actual ordered memberships in twelve slots."""
    if set(mapping) != set(POLICIES):
        raise ValueError("Unexpected D3.7 policies")
    return {SWITCH.get(k, k): v for k, v in mapping.items()}


def score(result):
    """Restore live policy names and score the uncalibrated switch too."""
    for name in ("twice_ns", "units"):
        times = result[name]
        for new, old in SWITCH.items():
            times[new] = times.pop(old)
    t = result["units"]
    result["within"]["switch640"] = 10 * t["switch640"] <= 11 * t[result["best"]]
    return result
