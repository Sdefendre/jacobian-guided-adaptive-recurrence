"""Independent enumeration and implementation checks for the stopping note."""

import importlib.util
import itertools
import unittest
from fractions import Fraction

from scripts.hutchinson_stopping import crossing, safe_ratio


class TestProbeStopping(unittest.TestCase):
    def test_enumeration(self):
        for k in range(1, 6):
            for threshold in (Fraction(1, 2), Fraction(7, 10)):
                hits = 0
                for signs in itertools.product((-1, 1), repeat=2 * k):
                    energy = sum((a + b) ** 2 for a, b in zip(signs[::2], signs[1::2]))
                    hits += energy <= 2 * k * threshold**2
                p, risk = crossing(k, 3, threshold)
                self.assertEqual(p, Fraction(hits, 4**k))
                self.assertEqual(risk, p + (1 - p) * p + (1 - p) ** 2 * p)

    def test_budget(self):
        self.assertIsNone(safe_ratio(32, 16, 0.05))
        for k in (64, 128, 256):
            ratio = safe_ratio(k, 16, 0.05)
            self.assertIsNotNone(ratio)
            self.assertLessEqual(crossing(k, 16, Fraction(ratio))[1], 0.05)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_repository_probe(self):
        import torch
        from jgar.probes import hutchinson_frobenius_jvp

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(37)
            h = torch.zeros(8192, 2, dtype=torch.float64)
            for row in ([1.0, 1.0], [2**0.5, 0.0]):
                matrix = h.new_tensor([row, [0.0, 0.0]])
                rms = hutchinson_frobenius_jvp(
                    lambda x, mat=matrix: x @ mat.T, h, num_probes=4
                )
                observed = (rms <= 0.7).double().mean().item()
                if row[1]:
                    self.assertAlmostEqual(observed, 1 / 16, delta=0.015)
                else:
                    self.assertEqual(observed, 0.0)

    def test_orthogonal_variance(self):
        # Exact enumeration for a non-diagonal four-dimensional Gram matrix.
        import statistics

        rows = list(itertools.product((-1, 1), repeat=4))
        hadamard = [[(-1) ** ((i & j).bit_count()) for j in range(4)] for i in range(4)]

        def energy(v):
            a, b, c, d = v
            return Fraction((a + 2 * b - d) ** 2 + (b + c) ** 2, 4)

        independent = statistics.pvariance(map(energy, rows))
        for k in range(1, 5):
            means = []
            for signs in rows:
                values = [
                    energy([x * y for x, y in zip(signs, row)]) for row in hadamard
                ]
                means.extend(
                    sum(sample) / k for sample in itertools.combinations(values, k)
                )
            self.assertEqual(statistics.mean(means), 2)
            self.assertEqual(
                statistics.pvariance(means), independent * (4 - k) / (3 * k)
            )
