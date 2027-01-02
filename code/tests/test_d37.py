"""Balance, assignment, charge and replay checks for D3.7."""

from itertools import permutations
import unittest

try:
    import torch
    import numpy as np
except ImportError:
    torch = None
else:
    from scripts.d36.design import decide
    from scripts.d36.dispatch import select
    from scripts.d37.design import (
        MIXES,
        SEEDS,
        SESSIONS,
        COUNT,
        POLICIES,
        schedule,
        fit_order,
        pass_order,
        calibration_order,
        score,
        slots,
        quality,
    )
    from scripts.d37.measure import assignments, route_for
    from scripts.d37.metrics import shorter, compare


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ProtocolTests(unittest.TestCase):
    def test_order_and_balance(self):
        self.assertEqual(COUNT, 528)
        self.assertEqual([fit_order(s)[0] for s in SESSIONS], [110204, 110203])
        for session in SESSIONS:
            blocks = list(schedule(session))
            self.assertEqual(len(blocks), 704)
            for i, seed in enumerate(fit_order(session)):
                before, after = pass_order(session, seed)
                left, right = (
                    blocks[i * 88 : i * 88 + 44],
                    blocks[i * 88 + 44 : (i + 1) * 88],
                )
                self.assertCountEqual([r[2] for r in left], MIXES)
                for (s, m, n, rounds), other in zip(left, right, strict=True):
                    self.assertEqual((s, m), (seed, before))
                    self.assertEqual(other, (seed, after, n, rounds))
                    for row in rounds:
                        self.assertCountEqual(row, POLICIES)
                    for col in zip(*rounds, strict=True):
                        self.assertCountEqual(col, POLICIES)
                    self.assertCountEqual(
                        [(a, b) for row in rounds for a, b in zip(row, row[1:])],
                        permutations(POLICIES, 2),
                    )

    def test_calibration_lengths_and_order(self):
        for seed in SEEDS:
            self.assertNotEqual(pass_order("first", seed), pass_order("second", seed))
            starts = []
            for s in SESSIONS:
                pair = calibration_order(s, seed, "short")
                self.assertCountEqual(pair, ["fixed128", "fixedaxes"])
                self.assertEqual(
                    calibration_order(s, seed, "long"), pair + pair[::-1] + pair
                )
                starts.append(pair[0])
            self.assertNotEqual(*starts)

    def test_static_switch(self):
        for q, broad, want in (
            (0, 640, 0),
            (127, 639, 64),
            (127, 640, 256),
            (128, 767, 256),
            (128, 768, 256),
            (320, 768, 320),
        ):
            x = np.ones((2048, 33, 33), np.uint8)
            x[q:broad, 4:10, :] = 0
            x[broad:, 4:20, :] = 0
            groups, scores, info, cpu = assignments(x, 128)
            self.assertEqual((info["eligible"], info["broad"]), (q, broad))
            self.assertEqual(len(groups["switch640"]), want)
            for k in POLICIES[2:]:
                arm, choice = route_for(k, 128)
                keep, gpu = select(x, scores, arm, choice)
                np.testing.assert_array_equal(groups[k], gpu)
                np.testing.assert_array_equal(cpu[k], keep)
            if 0 < q < 256 and 640 <= broad < 768:
                self.assertEqual(len(groups["calibrated"]), 128)

    def test_prices_and_inclusive_limit(self):
        trials = {k: dict(wall_ns=[100] * 12) for k in POLICIES}
        for price, expected in ((5280, True), (5281, False)):
            r = score(decide(slots(trials), price))
            self.assertEqual(set(r["units"]), set(POLICIES))
            self.assertEqual(r["within"]["calibrated"], expected)
            self.assertEqual(r["units"]["calrepeat"], 105600 + 2 * price)
            self.assertEqual(r["units"]["switch640"], 105600)
            self.assertTrue(r["within"]["switch640"])

    def test_pass_normalization_and_batch_majority(self):
        def row(method, a, d):
            return dict(
                method=method,
                seed=1,
                batch="S512",
                units=dict(calibrated=a, direct256=d, calrepeat=a, directrepeat=d),
            )

        rows = [row("short", 90, 100), row("long", 91, 110)]
        self.assertFalse(shorter(rows)["original"]["passed"])
        rows[1] = row("long", 92, 100)
        self.assertTrue(shorter(rows)["repeat"]["passed"])
        with self.assertRaises(ValueError):
            shorter(rows[:1])
        rows[1] = dict(row("long", 101, 100), batch="S128")
        self.assertFalse(compare(rows, "calibrated", "direct256")["passed"])
        self.assertFalse(compare([], "calibrated", "direct256")["passed"])

    def test_quality_keeps_gaps(self):
        samples = [[i * 5, 30] for i in range(3)]
        blocks = [
            dict(elapsed_wall_ns=i * 10**9, elapsed_ns=i * 10**9, load=30)
            for i in range(1, 705)
        ]
        for b in blocks[:70]:
            b["load"] = 33
        self.assertTrue(quality(samples, blocks)["clean"])
        blocks[70]["load"] = 33
        self.assertFalse(quality(samples, blocks)["clean"])
        blocks[-1]["elapsed_wall_ns"] += 6_000_000_000
        self.assertEqual(quality(samples, blocks)["gaps"][0]["index"], 703)
