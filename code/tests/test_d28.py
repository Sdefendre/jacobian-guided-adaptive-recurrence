"""Exercise the score boundary, CPU fallback, GPU splits and D2.8 replay."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d22.data import panel
    from scripts.d22.models import models
    from scripts.d23.data import targets
    from scripts.d23.evaluate import correct, grade
    from scripts.d27.dispatch import blocked
    from scripts.d28.design import (
        MAIN,
        SHIFT,
        MIXES,
        POLICIES,
        ROOT,
        SEEDS,
        SESSIONS,
        compare,
        decide,
        schedule,
        verdict,
    )
    from scripts.d28.dispatch import Scanner, dispatch, runtime, select
    from scripts.d28.measure import assignments, check_trials, measure
    from scripts.d28.report import audit, regenerate, render


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual((len(MAIN), len(SHIFT)), (8, 4))
        self.assertTrue(all(sum(v) == 2048 for v in MIXES.values()))
        for session in SESSIONS:
            blocks = list(schedule(session))
            self.assertCountEqual(
                [(s, n) for s, n, _ in blocks],
                [(s, n) for s in SEEDS for n in MIXES],
            )
            for _, _, rounds in blocks:
                for row in rounds:
                    self.assertCountEqual(row, POLICIES)
                for col in zip(*rounds, strict=True):
                    self.assertCountEqual(col, POLICIES)
                self.assertCountEqual(
                    [(a, b) for row in rounds for a, b in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )

    def test_exact_boundaries_and_stable_choice(self):
        idx = np.arange(2048)
        for n in (0, 63, 64, 255, 256, 447, 448, 511, 512, 513, 2048):
            scores = np.full(len(idx), 6, np.uint8)
            scores[len(idx) - n :] = 5
            if n:
                scores[-1] = 0
            expected = sorted(idx, key=scores.__getitem__)
            for policy, quota in (
                ("gate8", 512 if n >= 512 else 0),
                ("flex8", min(n // 64 * 64, 512)),
                ("fixed256", 256),
                ("fixed512", 512),
            ):
                keep, chosen = select(scores, policy)
                np.testing.assert_array_equal(chosen, expected[:quota])
                np.testing.assert_array_equal(idx[keep], np.setdiff1d(idx, chosen))
        with self.assertRaises(ValueError):
            select(scores, "unknown")

    def test_exact_latency_limits(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["fixed512"]["wall_ns"] = [105] * 8
        trials["gate8"]["wall_ns"] = [110] * 8
        trials["flex8"]["wall_ns"] = [90] * 8
        result = decide(trials)
        self.assertEqual(result["best"], "queue8")
        self.assertTrue(result["within"]["gate8"])
        self.assertTrue(compare(result, "flex8", "best")["saved"])
        self.assertFalse(verdict([result], "gate8")["passed"])
        self.assertTrue(verdict([result], "flex8")["passed"])
        trials["gate8"]["wall_ns"] = [110, 111] * 4
        trials["flex8"]["wall_ns"] = [90, 91] * 4
        result = decide(trials)
        self.assertFalse(result["within"]["gate8"])
        self.assertFalse(compare(result, "flex8", "best")["saved"])
        trials["gate8"]["wall_ns"] = [50] * 8
        self.assertFalse(verdict([result, decide(trials)], "gate8")["passed"])
        trials["metal"]["wall_ns"][0] = 0
        with self.assertRaises(ValueError):
            decide(trials)

    def test_failure_is_saved_without_retry(self):
        batch = tuple(
            (
                np.zeros((n, side, side), np.uint8),
                np.zeros((n, side, side), np.uint8),
                np.ones(n, np.int32),
            )
            for n, side in ((2048, 33), (128, 65))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "failure.json"
            with (
                patch(
                    "scripts.d28.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    "I0",
                    [["gate8", "cpu8"]],
                    np.zeros(2048, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "gate8")


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the actual disjoint panel for negative tests. A seed alone
        # can regenerate earlier fork layouts rejected by the live session.
        def inputs():
            for session, data in zip(SESSIONS, regenerate(), strict=True):
                if session == "first":
                    cls.x = data[2]["I0"][0][0]
                    cls.labels = data[3]["I0"]
                yield data

        cls.study = audit(inputs())

    def test_offline_rejects_changed_work_and_routes(self):
        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(r for r in doc["blocks"] if r["batch"] == "I0")
        groups, _, info = assignments(self.x)
        labels = self.labels
        self.assertEqual(info, b["scores"])
        self.assertEqual(
            check_trials(b["trials"], b["refs"], groups, labels), b["result"]
        )
        for field in ("device", "assignment", "work", "time"):
            t = deepcopy(b["trials"])
            if field == "device":
                t["gate8"]["device_ns"][0] = 100
            elif field == "assignment":
                t["flex8"]["gpu_small"]["order"] = "changed"
            elif field == "work":
                t["metal"]["work"][0][10] += 1
            else:
                t["fixed512"]["selection_ns"][3] = -1
            with self.assertRaises(ValueError):
                check_trials(t, b["refs"], groups, labels)

    def test_complete_replay(self):
        study = self.study
        for s in study["sessions"].values():
            self.assertEqual(s["calls"], 6144)
            self.assertEqual(s["predictions"], 13369344)
            self.assertEqual(len(s["rows"]), 96)
        self.assertEqual(render(study), (ROOT / "results.html").read_text())


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal and clang++",
)
class NativeTests(unittest.TestCase):
    def test_scanner_and_input_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            scan = Scanner(folder)
            x = np.random.default_rng(899).integers(
                0, 4, size=(2048, 33, 33), dtype=np.uint8
            )
            x[0] = 0
            x[1] = 3
            np.testing.assert_array_equal(scan(x), blocked(x))
            for bad in (x[:500], x[:, :, ::-1], x.astype(np.int32)):
                with self.assertRaises(ValueError):
                    scan(bad)

    def test_live_choices_and_output_order(self):
        _, route, opts = models()[0]
        rng = np.random.default_rng(130990)
        large = tuple(
            x[np.arange(128) % 16] for x in panel(65, "rooms", 16, 130996, set())[:3]
        )
        islands = panel(33, "islands", 32, 130997, set())[:3]
        slalom = panel(33, "slalom", 32, 130998, set())[:3]
        with runtime() as pool:
            for n in (0, 256, 1024):
                order = rng.permutation(
                    np.r_[np.arange(n) % 32, 32 + np.arange(2048 - n) % 32]
                )
                small = tuple(
                    np.concatenate(pair)[order]
                    for pair in zip(islands, slalom, strict=True)
                )
                xs = (small[0], large[0])
                refs = targets((small, large))
                groups, _, _ = assignments(small[0])
                for k in ("gate8", "flex8"):
                    out, chosen, _, _ = dispatch(
                        pool, k, xs, route, opts["square_stay"]
                    )
                    np.testing.assert_array_equal(chosen, groups[k])
                    self.assertTrue(correct(grade(out, (small, large)), refs))
                    self.assertEqual(out[0].device > 0, bool(len(chosen)))
