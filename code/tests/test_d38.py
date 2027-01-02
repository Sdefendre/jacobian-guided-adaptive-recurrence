"""Balance, assignment, decision and replay checks for D3.8."""

from itertools import permutations
import unittest

try:
    import torch
    import numpy as np
except ImportError:
    torch = None
else:
    from scripts.d38.design import (
        decide,
        MIXES,
        SEEDS,
        SESSIONS,
        POLICIES,
        schedule,
        fit_order,
        quality,
        BOUNDARY,
        COHORTS,
    )
    from scripts.d38.dispatch import select
    from scripts.d38.measure import assignments
    from scripts.d38.metrics import compare, spread, decisions


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ProtocolTests(unittest.TestCase):
    def test_order_and_balance(self):
        self.assertEqual([len(x) for x in COHORTS.values()], [12, 16, 8, 20])
        self.assertEqual([fit_order(s)[0] for s in SESSIONS], [110206, 110205])
        for q in (127, 128):
            self.assertEqual(list(BOUNDARY.values()).count((q, 512)), 8)
        for s in SESSIONS:
            blocks = list(schedule(s))
            self.assertEqual(len(blocks), 448)
            self.assertCountEqual(fit_order(s), SEEDS)
            for i, seed in enumerate(fit_order(s)):
                group = blocks[i * 56 : (i + 1) * 56]
                self.assertCountEqual(
                    [(a, n) for a, n, _ in group], [(seed, n) for n in MIXES]
                )
                for _, _, order in group:
                    for row in [*order, *zip(*order, strict=True)]:
                        self.assertCountEqual(row, POLICIES)
                    self.assertCountEqual(
                        [(a, b) for row in order for a, b in zip(row, row[1:])],
                        permutations(POLICIES, 2),
                    )

    def test_static_floor(self):
        for q, broad, want in (
            (0, 640, 0),
            (0, 896, 192),
            (0, 1024, 256),
            (63, 640, 0),
            (64, 640, 128),
            (127, 639, 64),
            (127, 640, 128),
            (127, 767, 128),
            (127, 768, 256),
            (128, 640, 128),
            (192, 640, 192),
            (255, 768, 256),
            (320, 768, 320),
            (650, 700, 512),
        ):
            x = np.ones((2048, 33, 33), np.uint8)
            x[q:broad, 4:10, :] = 0
            x[broad:, 4:20, :] = 0
            groups, scores, info, cpu = assignments(x)
            self.assertEqual((info["eligible"], info["broad"]), (q, broad))
            self.assertEqual(len(groups["floor128"]), want)
            for k in POLICIES[2:]:
                keep, gpu = select(x, scores, k)
                np.testing.assert_array_equal(groups[k], gpu)
                np.testing.assert_array_equal(cpu[k], keep)
            self.assertEqual(
                len(groups["direct256"]),
                64 if 64 <= q < 128 and 640 <= broad < 768 else want,
            )
            self.assertEqual(len(groups["fixed64"]), 64)

    def test_criteria(self):
        trials = {k: dict(wall_ns=[100] * 12) for k in POLICIES}
        for ns, ok in [(110, True), (111, False)]:
            trials["floor128"]["wall_ns"] = [ns] * 12
            row = decide(trials)
            self.assertEqual(row["within"]["floor128"], ok)
            self.assertEqual(spread(row, "floor128", "floorrepeat"), not ok)
        rows = [
            dict(batch=str(i), twice_ns=dict(a=80 if i < 4 else 101, b=100))
            for i in range(8)
        ]
        self.assertFalse(compare(rows, "a", "b")["passed"])
        rows[4]["twice_ns"]["a"] = 99
        self.assertTrue(compare(rows, "a", "b")["passed"])
        self.assertFalse(compare([], "a", "b")["passed"])

    def test_gate_and_independent_repeats(self):
        parts = {
            s: {
                g: {
                    m: {
                        k: dict(passed=True)
                        for k in (
                            "floor128",
                            "direct256",
                            "direct",
                            "fixed64",
                            "fixed256",
                        )
                    }
                    for m in ("candidates", "original", "repeat")
                }
                for g in ("main", "q127l640", "changed")
            }
            for s in SESSIONS
        }
        self.assertTrue(all(decisions(parts, True)["confirmed"].values()))
        self.assertFalse(any(decisions(parts, False)["confirmed"].values()))
        parts["second"]["q127l640"]["repeat"]["fixed256"]["passed"] = False
        outcome = decisions(parts, True)["confirmed"]
        self.assertTrue(outcome["controlled"])
        self.assertFalse(outcome["optimum"])

    def test_quality_keeps_gaps(self):
        samples = [[i * 5, 30] for i in range(3)]
        blocks = [
            dict(elapsed_wall_ns=i * 10**9, elapsed_ns=i * 10**9, load=30)
            for i in range(1, 449)
        ]
        for b in blocks[:44]:
            b["load"] = 33
        self.assertTrue(quality(samples, blocks)["clean"])
        blocks[44]["load"] = 33
        self.assertFalse(quality(samples, blocks)["clean"])
        blocks[-1]["elapsed_wall_ns"] += 6_000_000_000
        self.assertEqual(quality(samples, blocks)["gaps"][0]["index"], 447)
