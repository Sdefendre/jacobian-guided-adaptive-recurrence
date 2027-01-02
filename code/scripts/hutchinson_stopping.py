"""Exact first-crossing probabilities for the rank-one example in experiments/."""

from fractions import Fraction
from math import comb, log, sqrt


def crossing(k: int, steps: int, threshold: Fraction) -> tuple[Fraction, Fraction]:
    """Return one-look and fresh-probe family risks for RMS <= threshold."""
    if k < 1 or steps < 1 or not 0 < threshold < 1:
        raise ValueError("positive counts and a threshold in (0, 1) required")
    cutoff = int(k * threshold**2 / 2)
    p = Fraction(sum(comb(k, i) for i in range(cutoff + 1)), 2**k)
    return p, 1 - (1 - p) ** steps


def safe_ratio(k: int, steps: int, alpha: float) -> float | None:
    """Largest sufficient observed/target RMS ratio, or None if vacuous."""
    if k < 1 or steps < 1 or not 0 < alpha < 1:
        raise ValueError("positive counts and a risk in (0, 1) required")
    margin = sqrt(6 * log(steps / alpha) / k)
    return sqrt(1 - margin) if margin <= 1 else None


if __name__ == "__main__":
    for count in (1, 2, 4, 8, 16, 32, 64, 128):
        single, family = crossing(count, 16, Fraction(7, 10))
        print(
            count,
            f"{float(single):.6g}",
            f"{float(family):.6g}",
            safe_ratio(count, 16, 0.05),
        )
