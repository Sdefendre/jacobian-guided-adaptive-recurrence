"""D2.2 protocol, saved measurements, and native Metal integration."""

import json
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d16.data import key
    from scripts.d17.data import training, valid
    from scripts.d21.engine import Engine
    from scripts.d22.data import FAMILIES, panel, reference, samples
    from scripts.d22.development import compare
    from scripts.d22.evaluate import decisions
    from scripts.d22.metal import CapacityError, Metal
    from scripts.d22.models import METHODS, ROOT, models
    from scripts.d22.packed import Recover, best_cool
    from scripts.d22.report import check_scores, render


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class TransferTests(unittest.TestCase):
    def test_maze_families(self):
        seen = set()
        for i, family in enumerate(FAMILIES):
            x, y, d, ties = panel(25, family, 6, 122010 + i, seen)
            self.assertEqual(len(seen), 6 * (i + 1))
            for grid, mask, steps in zip(x, y, d):
                self.assertIn(key(np.rot90(grid.T)), seen)
                self.assertEqual(np.count_nonzero(grid == 2), 1)
                self.assertEqual(np.count_nonzero(grid == 3), 1)
                self.assertTrue(valid(grid, mask, steps))
            if family == "forks":
                self.assertTrue((ties > 0).all())
        isolated = np.eye(7, dtype=np.uint8)
        self.assertIsNone(reference(isolated, (1, 1), (5, 5)))

    def test_capacity_charges_both_launches(self):
        x = np.zeros((2, 33, 33), np.uint8)
        events = []
        fast = Mock(side_effect=CapacityError(np.array([0, 4]), 0.3))
        retry = Mock(return_value=(1, 2, 3, 0.5, None))
        solver = Recover(fast, retry, events, "small")
        kwargs = dict(temp=0.24, mix=1.0)
        self.assertEqual(solver(x, {}, **kwargs), (1, 2, 3, 0.8, None))
        retry.assert_called_once_with(x, {}, **kwargs)
        self.assertEqual(events[0]["failures"], [(1, 4)])
        self.assertEqual(events[0]["kernel"], "small")
        fast.side_effect = ArithmeticError("mass drift")
        with self.assertRaisesRegex(ArithmeticError, "mass drift"):
            solver(x, {}, **kwargs)
        self.assertEqual(retry.call_count, 1)

    def test_decision_boundaries(self):
        scores = json.loads((ROOT / "transfer.json").read_bytes())["runs"][0]["totals"]
        for pair in scores.values():
            for backend in ("cpu", "metal"):
                pair[backend]["seconds"] = 1
        self.assertFalse(decisions(scores)["distinct"])
        scores["skip_jgar"]["metal"]["seconds"] = 0.9
        self.assertTrue(decisions(scores)["distinct"])
        scores["skip_stay"]["metal"]["seconds"] = 0.99
        self.assertFalse(decisions(scores)["distinct"])
        scores["square_stay"]["metal"]["seconds"] = 0.9
        self.assertTrue(decisions(scores)["acceleration"])
        scores["square_stay"]["metal"]["earliest"] -= 1
        self.assertFalse(decisions(scores)["sharpening"])
        self.assertFalse(decisions(scores)["acceleration"])

    def test_byte_fields_must_beat_the_faster_cool_time(self):
        runs = json.loads((ROOT / "small.json").read_bytes())["runs"]
        self.assertEqual(sum(r["small"]["decision"]["sharpening"] for r in runs), 4)
        self.assertEqual(sum(best_cool(r)["sharpening"] for r in runs), 2)
        for r in runs:
            if r["seed"] in (110203, 110208):
                self.assertTrue(r["small"]["decision"]["sharpening"])
                self.assertFalse(best_cool(r)["sharpening"])
        row = runs[0]
        small = row["small"]["totals"]
        small["cool_stay"]["metal"]["seconds"] = 0.001
        self.assertEqual(best_cool(row)["kernel"], "small")
        self.assertFalse(best_cool(row)["sharpening"])

    def test_reject_corrupt_record(self):
        row = json.loads((ROOT / "transfer.json").read_bytes())["runs"][0]
        _, batches = samples()
        v = row["sizes"]["33"]["square_stay"]["metal"]
        v["tick_digest"] = "wrong"
        with self.assertRaisesRegex(ValueError, "predictions"):
            check_scores(row, batches, METHODS)
        v["wall"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check_scores(row, batches, METHODS)

    def test_rebuild_all_studies(self):
        self.assertEqual(render(), (ROOT / "results.html").read_text())
        invalid = json.loads((ROOT / "overflow.json").read_bytes())
        self.assertEqual((invalid["status"], len(invalid["completed"])), ("invalid", 3))
        packed = json.loads((ROOT / "packed.json").read_bytes())
        events = [e for r in packed["runs"] for e in r["fallbacks"]]
        self.assertEqual(len(events), 9)
        self.assertTrue(
            all(
                e["mix"] == 0
                and e["temperature"] == 0.24
                and e["failures"]
                and e["rejected_seconds"] > 0
                for e in events
            )
        )


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_features_and_live_predictions(self):
        _, route, opts = models()[0]
        x = training(122023, set(), 8)[:, 0].reshape(-1, 11, 11)
        with tempfile.TemporaryDirectory() as tmp, Metal(tmp, x.size, len(x)) as gpu:
            cpu = Engine(tmp)
            for row in compare(cpu, gpu, x, route, opts).values():
                self.assertLess(row["max_active"], 2e-5)
                self.assertEqual(row["mask_mismatches"] + row["stop_mismatches"], 0)
            for cfg in opts.values():
                m, t, *_ = cpu(x, route, **cfg)
                g, u, _, seconds, _ = gpu(x, route, **cfg)
                self.assertGreater(seconds, 0)
                np.testing.assert_array_equal(m > 0, g > 0)
                np.testing.assert_array_equal(t, u)
            bad = x.copy()
            bad[0, 0, 1] = 1
            with self.assertRaises(ArithmeticError):
                gpu(bad, route, **opts["square_stay"])
            with self.assertRaises(ValueError):
                gpu(x.astype(float), route, **opts["square_stay"])

    def test_local_queue_wrap_and_partial_groups(self):
        _, route, opts = models()[0]
        with tempfile.TemporaryDirectory() as tmp:
            for side in (33, 65):
                x, y, d, _ = panel(side, "slalom", 17, 122033 + side, set())
                for config in (
                    dict(compact=True),
                    dict(packed_side=side),
                    dict(packed_side=side, small=True),
                ):
                    with Metal(tmp, x.size, len(x), **config) as gpu:
                        for k in ("square_stay", "cool_stay"):
                            m, t, *_ = gpu(x, route, **opts[k])
                            np.testing.assert_array_equal(y, m > 0)
                            np.testing.assert_array_equal(2 * d + 1, t)
                        with self.assertRaises(ValueError):
                            gpu(x, route, **opts["skip_jgar"])
