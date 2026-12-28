"""Post-fit inequalities for a four-neighbor grid. No maze labels are used.

All comparisons are rational, including the lower bounds on exponentials.
See experiments/d18/soft-writer/README.md for the argument these support.
"""

import json
from fractions import Fraction as Q
from math import factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "experiments/d18/soft-writer"
LIMIT = 10_000


def exp_lower(x):
    """Positive arguments only. Dropping the positive tail is conservative."""
    if x <= 0:
        raise ValueError("Positive argument required")
    return sum(x**k / factorial(k) for k in range(61))


def margins(weights):
    # The saved numbers are binary32 values round-tripped via Python floats.
    a = [[Q(v) for v in row] for row in weights["writer"]]
    w = [[Q(v) for v in row] for row in weights["pairs"]]
    b = [Q(v) for v in weights["compass"]]
    skew = [[w[i][j] - w[j][i] for j in range(3)] for i in range(3)]
    # The cycle orientation below was read from the frozen noisy checkpoints.
    writer = min(
        a[i][(i + 1) % 3] - a[i][j]
        for i in range(3)
        for j in range(3)
        if j != (i + 1) % 3
    )
    bias = min(b[i] - b[i + 1] for i in range(3))
    descent = min(skew[i][i - 1] - skew[i][(i + 1) % 3] for i in range(3))
    descent -= max(b) - min(b)
    bound = max(abs(v) for row in skew for v in row)
    return writer, bias, descent, bound


def certify(weights):
    writer, bias, descent, bound = margins(weights)
    if writer < Q("5.7") or bias < Q("1.157") or descent < 4 or bound > 7:
        return False
    # One row of the soft writer sends at most this much mass off-cycle.
    if writer / Q("0.18") < 31 or exp_lower(Q(31)) <= 10**13:
        return False
    error = LIMIT * Q(2, 10**13)
    # A logit uses two cell states. Each has L1 error <= 2*error.
    # Two competing logits may deviate in opposite directions.
    gap = min(bias, descent) - 8 * bound * error
    if gap / Q("0.1") < Q("11.5") or exp_lower(Q("11.5")) <= 90_000:
        return False
    return 1 - LIMIT * Q(3, 90_000) >= Q(2, 3)


def main():
    fits = json.loads((ROOT / "fits.json").read_bytes())["runs"]
    if [r["seed"] for r in fits if r["arm"] == "noisy"] != list(range(97201, 97209)):
        raise ValueError("Require all eight noisy fits")
    for run in fits:
        if run["arm"] != "noisy":
            continue
        weights = run["weights"]
        if not certify(weights):
            raise ValueError(f"Margin check failed for {run['seed']}")
        print(run["seed"], *(round(float(v), 6) for v in margins(weights)))


if __name__ == "__main__":
    main()
