"""Semantic checks for the D1.6 search engine and transfer evaluator."""

import hashlib
import json
import shutil
import tempfile
import unittest

try:
    import numpy as np
    import torch  # noqa: F401
except ImportError:
    np = None
else:
    from scripts.d16.audit import decode
    from scripts.d16.data import BASE, SEEDS, dataset, key
    from scripts.d16.evaluate import Simulator, settings
    from scripts.d16.search import RULES, SLOTS, Engine
    from scripts.d16.stop import CONDITIONS, fit_stop, select, trace


@unittest.skipUnless(
    np is not None and shutil.which("c++"), "Requires NumPy, Torch and C++17"
)
class D16Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.sim = Simulator(cls.directory.name)
        cls.eng = Engine(cls.directory.name)
        cls.rows = dataset(9999, set(), count=21)

    def test_training(self):
        self.assertEqual(RULES.shape, (4, 112, 4))
        self.assertEqual(len(CONDITIONS), 80)
        x, y = self.rows.reshape(-1, 2, 11, 11).transpose(1, 0, 2, 3)
        self.assertEqual(len(set(map(key, x))), 21)
        self.assertEqual(
            sorted((y.sum((1, 2)) - 1).tolist()), sorted(list(range(2, 9)) * 3)
        )
        actions = np.random.default_rng(800).integers(0, 112, (40, 4))
        scores = self.eng(self.rows, actions, 9)
        for action, score in zip(actions, scores):
            pred = list(trace(x, RULES[SLOTS, action], 9))[-1][0]
            f1 = 2 * (pred * y).sum((1, 2)) / (pred.sum((1, 2)) + y.sum((1, 2)))
            np.testing.assert_allclose(f1, score)

    def test_transfer(self):
        rng = np.random.default_rng(801)
        # Include widths on both sides of a machine word and no border.
        for n in (3, 11, 67, 101):
            tokens = rng.integers(0, 2, (1, n, n), dtype=np.uint8)
            tokens[0, 0, 0], tokens[0, -1, -1] = 2, 3
            for _ in range(12):
                rule = RULES[SLOTS, rng.integers(0, 112, 4)]
                tests = CONDITIONS[rng.integers(0, 80, 2)]
                t, m = self.sim(tokens[0], rule, tests, 7, 11, 5)
                frames = list(trace(tokens, rule, 11))
                for k, test in enumerate(tests):
                    first = 0
                    for j, frame in enumerate(frames, 1):
                        hit = tokens != 0
                        for val, field in zip(test, frame[k + 1]):
                            if val != -1:
                                hit &= field == val
                        if hit.any():
                            first = j
                            break
                    self.assertEqual(t[k], first)
                stable = next(
                    (
                        j
                        for j, (_, _, delta) in enumerate(frames, 1)
                        if not any(v.any() for v in delta)
                    ),
                    0,
                )
                self.assertEqual(t[2:].tolist(), [7, stable, 5])
                for tick, mask in zip(t, m):
                    if tick:
                        np.testing.assert_array_equal(mask, frames[tick - 1][0][0])

    def test_missing_is_failure(self):
        times = np.full((80, 2), 4)
        times[5] = [2, 3]
        times[6] = [2, 2]
        exact = np.array([[0, 1, 1, 0], [0, 1, 1, 0]], bool)
        chosen = select(times, exact)
        self.assertEqual(chosen["hits"], 2)
        self.assertEqual(chosen["steps"], 4)
        self.assertEqual(chosen["condition"], CONDITIONS[6].tolist())

    def test_frozen_rules(self):
        raw = (BASE / "fits.json").read_bytes()
        transfer = json.loads((BASE / "transfer.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), transfer["fits_sha256"])
        runs = json.loads(raw)["runs"]
        self.assertEqual(
            [(r["seed"], r["arm"]) for r in runs],
            [(s, a) for s in SEEDS for a in ("adaptive", "frozen")],
        )
        for run, result in zip(runs, transfer["runs"], strict=True):
            decode(run)
            rule, tests = settings(run)
            self.assertEqual(result["seed"], run["seed"])
            self.assertEqual(result["arm"], run["arm"])
            for kind, panel in transfer["panels"].items():
                d = np.array(panel["distances"])
                np.testing.assert_array_equal(result[kind]["state_ticks"], 3 * d + 1)
                self.assertEqual(
                    result[kind]["metrics"]["fixed404"]["hits"],
                    int((3 * d + 1 <= 404).sum()),
                )
            # Independent short data with all 7 lengths, including cycle candidates.
            fitted = fit_stop(self.rows, rule, run["seed"])["state"]
            self.assertEqual(fitted["hits"], len(self.rows))
            for x, y in self.rows.reshape(-1, 2, 11, 11):
                ticks, masks = self.sim(x, rule, tests, 0, 32, 32)
                self.assertEqual(ticks[0], 3 * int(y.sum()) - 2)
                np.testing.assert_array_equal(masks[0], y)

    def test_invalid(self):
        invalid = self.rows.copy()
        invalid[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            self.eng(invalid, [[0] * 4])
        with self.assertRaises(ValueError):
            self.sim(np.zeros((130, 130)), np.zeros((4, 4)), np.zeros((2, 4)), 1)
