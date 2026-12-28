"""Sufficient real-arithmetic bounds for the published routes and learned gates.

All inequalities are checked with rational arithmetic on the exact stored
binary64 weights. JSON numbers are rounded only for presentation.
"""

import argparse
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
import hashlib
import json
from pathlib import Path

from scripts.d20.fit import parents
from .evaluate import verify
from .fit import ROOT

T = Q(6, 25)
A, P, NEAR = Q(87, 100), Q(855, 1000), Q(99, 100)
SQRT_LOW, SQRT_HIGH = Q(1414, 1000), Q(1415, 1000)


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=512)
def ratio_bound(gap):
    """Upper bound exp(-gap/T) by the reciprocal of the degree-24 sum."""
    require(gap > 0, "Noncanonical winner")
    x = gap / T
    term = total = Q(1)
    for k in range(1, 25):
        term *= x / k
        total += term
    return 1 / total


def strip_bound(bias, scores, w):
    # exp(x) <= exp(7.7) < 2300 by bounding all terms after degree 32
    # with a geometric series. The slope bound is only used at T=0.24.
    x = (bias[1] - bias[2]) / T
    u = Q(77, 10)
    require(0 < x <= u, "South/west margin changed")
    term = total = Q(1)
    for k in range(1, 33):
        term *= u / k
        total += term
    require(total + term * (u / 33) / (1 - u / 34) < 2300, "Strip ratio bound failed")
    upper = Q(2300, 2301) ** 2048
    require(upper < Q(1, 2), "Strip bound inconclusive")
    # The readout is a running peak. There is one more tick before the
    # deadline. Reaching the corner at that tick requires exactly one stay.
    smallest = min(scores[i][w[w[i]]] + bias[k] for i in range(3) for k in (1, 2))
    late = 2049 * ratio_bound(smallest)
    require(late < Q(1, 2), "One-stay bound inconclusive")
    return dict(first_possible=float(upper), deadline=float(late))


def route_bounds(route):
    w = route["write"]
    require(
        route["source"] == 3 and w in ([1, 2, 0], [2, 0, 1]), "Expected a three-cycle"
    )
    bias = list(map(Q, route["bearing"]))
    scores = [list(map(Q, row)) for row in route["scores"]]
    probabilities = []
    near = []
    # -1: closer, 0: absent or still blank, +1: farther.
    for i in range(3):
        for offsets in product((-1, 0, 1), repeat=4):
            closer = [j for j, v in enumerate(offsets) if v == -1]
            if not closer and i != 0:
                continue
            want = closer[0] if closer else 4
            logits = {4: Q(0)}
            for j, v in enumerate(offsets):
                if v:
                    logits[j] = scores[i][w[i] if v == 1 else w[w[i]]] + bias[j]
            odds = sum(
                (ratio_bound(logits[want] - v) for j, v in logits.items() if j != want),
                Q(0),
            )
            lower = 1 / (1 + odds)
            probabilities.append(lower)
            # At distance two at most two *perpendicular* moves can lead
            # to a cell adjacent to the same goal. At one there is only one.
            if (
                not closer
                or (i == w[0] and len(closer) == 1)
                or (
                    i == w[w[0]]
                    and (
                        len(closer) == 1
                        or (len(closer) == 2 and closer[0] < 2 <= closer[1])
                    )
                )
            ):
                near.append(lower)
    require(min(probabilities) >= P and min(near) >= NEAR, "Transition bound failed")
    return dict(
        contexts=len(probabilities),
        near_contexts=len(near),
        p_lower=float(min(probabilities)),
        near_lower=float(min(near)),
        strip_linear_upper=strip_bound(bias, scores, w),
    )


def feature_bounds(b):
    def sharpen(v):
        return (1 - b) * v + b * v * v / (v * v + (1 - v) ** 2)

    r = A * P
    require(sharpen(r) >= A, "Canonical mass invariant failed")
    penultimate = sharpen(A * NEAR)
    goal = sharpen(penultimate * NEAR)
    require(A <= penultimate <= goal, "Final mass bound failed")
    d = penultimate + goal - 1
    e = 1 - min(penultimate, goal) * NEAR
    s = (1 - e) ** 2
    # At a nonterminal move z.v < 0 for v=Py-z. On the next canonical
    # coordinate, z <= 1-A because the previous cell cannot reach it directly.
    require(-r * (2 * r - 1) + (1 - r) ** 2 < 0, "Invalid dot product sign")
    jvp_low = (1 - b) * (r - (1 - A)) / SQRT_HIGH
    jvp_high = ((1 - b) * e + 2 * b * e * e / s * (1 + e / s)) / d
    require(SQRT_LOW**2 < 2 < SQRT_HIGH**2, "Invalid square root enclosure")
    require(SQRT_LOW * (2 * A - 1) > Q(1, 2) and r > Q(1, 2), "Fixed gate failed")
    return dict(
        restored=sharpen(r),
        penultimate=penultimate,
        goal=goal,
        final_motion=SQRT_LOW * d,
        features={
            "stay": (r, 1 - goal * NEAR),
            "lookahead": (2 * A - 1, (1 - min(goal, sharpen(goal * NEAR))) / d),
            "jgar": (jvp_low, jvp_high),
        },
    )


def gate_bounds(weights, bounds, arm):
    state, delta, hist, probe, bias = map(Q, weights)
    if min(state, delta, hist) < 0 or probe > 0:
        return dict(certified=False, reason="Coefficient signs outside this bound")
    lo, hi = bounds["features"][arm]
    moving = (delta + hist) * SQRT_HIGH + probe * lo + bias
    arriving = (
        state * (bounds["goal"] - 1)
        + (delta + hist) * bounds["final_motion"]
        + probe * hi
        + bias
    )
    return dict(
        wait_upper=float(bias),
        moving_upper=float(moving),
        arrival_lower=float(arriving),
        certified=bool(max(bias, moving) < 0 < arriving),
    )


def certificate(raw):
    fits = verify(raw)
    runs = []
    for fit, parent in zip(fits, parents(), strict=True):
        record = route_bounds(parent["route"])
        record["seed"] = fit["seed"]
        for name, b in (("skip", Q(17, 20)), ("square", Q(1))):
            bounds = feature_bounds(b)
            gates = fit["models"][name]["arms"]
            record[name] = {
                a: gate_bounds(gates[a]["weights"], bounds, a)
                for a in ("stay", "lookahead", "jgar")
            }
        runs.append(record)
    return dict(fits_sha256=hashlib.sha256(raw).hexdigest(), runs=runs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "certificate.json")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    report = certificate((ROOT / "fits.json").read_bytes())
    for r in report["runs"]:
        print(
            r["seed"],
            r["p_lower"],
            r["near_lower"],
            {
                k: [a for a, v in r[k].items() if v["certified"]]
                for k in ("skip", "square")
            },
        )
    with args.out.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
