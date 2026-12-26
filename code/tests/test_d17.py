"""Compare two independent D1.7 implementations, including all one-symbol gates."""

import itertools
import shutil
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from scripts.d17.data import training, valid
    from scripts.d17.engine import Engine
    from scripts.d17.rules import CONDITIONS, RULE_COUNT, trace


@unittest.skipUnless(np is not None and shutil.which("c++"), "Requires NumPy and C++17")
class D17Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.engine = Engine(cls.directory.name)
        cls.rows = training(222, set(), 7)

    def test_packed_search(self):
        self.assertEqual(RULE_COUNT, 3291600)
        # Synthesize labels from a simple program to obtain a nonempty version space.
        rows = self.rows[:2].copy()
        x = rows[:, 0].reshape(-1, 11, 11)

        def output(code):
            return list(trace(x, code, 32))[-1][0].reshape(2, 121)

        rows[:, 1] = output([1, 2, 3, 1, 1, 0])
        actual, counts = self.engine.search(rows, maxk=1)
        expected = []
        unique = 0
        for code in itertools.product([1], [2, 3], [2, 3], [0, 1], [0, 1], range(25)):
            good = (output(code) == rows[:, 1]).all(1)
            unique += int(good[0])
            if good.all():
                expected.append(code)
        self.assertTrue(expected)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(counts[0].tolist(), [400, unique, len(expected), 400 + unique])

    def test_simulator(self):
        rng = np.random.default_rng(37)
        for n in (3, 11, 68, 101):
            x = rng.integers(0, 2, (1, n, n), dtype=np.uint8)
            x[0, 0, 0], x[0, 0, 2] = 2, 3
            for _ in range(12):
                code = [3, 2, 3, rng.integers(64), rng.integers(512), rng.integers(25)]
                tests = CONDITIONS[rng.integers(728, size=2)]
                times, masks = self.engine(x[0], code, tests, 6, 14, 9)
                frames = list(trace(x, code, 14))
                for k, test in enumerate(tests):
                    first = 0
                    for j, frame in enumerate(frames, 1):
                        event = x != 0
                        for field, v in zip(frame[k + 1], test):
                            if v >= 0:
                                event &= field == v
                        if event.any():
                            first = j
                            break
                    self.assertEqual(times[k], first)
                stable = next(
                    (
                        j
                        for j, (_, _, changes) in enumerate(frames, 1)
                        if not any(v.any() for v in changes)
                    ),
                    0,
                )
                self.assertEqual(times[2:].tolist(), [6, stable, 9])
                for mask, tick in zip(masks, times):
                    if tick:
                        np.testing.assert_array_equal(mask, frames[tick - 1][0][0])

    def test_masks(self):
        x = np.array([[2, 1], [1, 3]])
        self.assertTrue(valid(x, np.array([[1, 0], [1, 1]]), 2))
        self.assertTrue(valid(x, np.array([[1, 1], [0, 1]]), 2))
        self.assertFalse(valid(x, np.ones_like(x), 2))
        self.assertFalse(valid(x, np.array([[1, 1], [1, 0]]), 2))
        rows = self.rows.copy()
        rows[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            self.engine.search(rows)
