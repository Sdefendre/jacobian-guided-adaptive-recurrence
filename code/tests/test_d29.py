"""Exercise the score boundary, CPU fallback, GPU splits and D2.9 replay."""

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
    from scripts.d29.design import (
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
    from scripts.d29.dispatch import dispatch, runtime, select
    from scripts.d29.measure import assignments, check_trials, measure
    from scripts.d29.report import audit, regenerate, render, predicted_branch, proxy


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual((len(MAIN), len(SHIFT)), (8, 8))
        self.assertEqual(len(MIXES), 16)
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

    def assert_route(self, scores, policy, quota):
        idx = np.arange(2048)
        expected = sorted(idx, key=scores.__getitem__)[:quota]
        keep, chosen = select(scores, policy)
        np.testing.assert_array_equal(chosen, expected)
        np.testing.assert_array_equal(idx[keep], np.setdiff1d(idx, expected))

    def test_cutoff_and_stable_order(self):
        rng = np.random.default_rng(29)
        for n in (
            0,
            63,
            64,
            127,
            128,
            191,
            192,
            255,
            256,
            257,
            448,
            511,
            512,
            513,
            2048,
        ):
            for m in (511, 512, 513):
                scores = np.full(2048, 8, np.uint8)
                scores[:m] = 7
                scores[:n] = 5
                rng.shuffle(scores)
                base = min(512, n // 64 * 64)
                self.assert_route(
                    scores, "boost8", 256 if n < 256 and m >= 512 else base
                )
                self.assert_route(scores, "slope8", max(256, base))
        with self.assertRaises(ValueError):
            select(scores, "bad")

    def test_gradual_rounding_and_flex_floor(self):
        for count, quota in (
            (0, 0),
            (255, 0),
            (256, 64),
            (767, 64),
            (768, 128),
            (1279, 128),
            (1280, 192),
            (1791, 192),
            (1792, 256),
            (2048, 256),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[2048 - count :] = 15
            self.assert_route(scores, "slope8", quota)
            self.assert_route(scores, "boost8", 0)
            scores[:448] = 4
            for arm in ("boost8", "slope8"):
                self.assert_route(scores, arm, 448)

    def test_proxy_uses_scores_before_times(self):
        for n, broad, expected in [
            (255, 1023, "flex8"),
            (255, 1024, "fixed256"),
            (256, 1024, "flex8"),
            (0, 2048, "fixed256"),
        ]:
            self.assertEqual(predicted_branch(dict(eligible=n, broad=broad)), expected)
        rows = [
            dict(
                seed=i,
                batch="x",
                best="flex8",
                twice_ns={"flex8": 100, "fixed256": 110 + i},
            )
            for i in range(2)
        ]
        result = proxy(rows, {"x": dict(eligible=127, broad=1024)})
        self.assertEqual(result["agreement"], 0)
        self.assertEqual(result["best"]["within"], 1)
        self.assertEqual(len(result["misses"]), 1)
        self.assertEqual(result["misses"][0][:3], ("x", 1, "fixed256"))

    def test_exact_latency_limits(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["fixed256"]["wall_ns"] = [105] * 8
        trials["boost8"]["wall_ns"] = [110] * 8
        trials["slope8"]["wall_ns"] = [90] * 8
        result = decide(trials)
        self.assertEqual(result["best"], "flex8")
        self.assertTrue(result["within"]["boost8"])
        self.assertTrue(compare(result, "slope8", "best")["saved"])
        self.assertFalse(verdict([result], "boost8")["passed"])
        self.assertTrue(verdict([result], "slope8")["passed"])
        trials["boost8"]["wall_ns"] = [110, 111] * 4
        trials["slope8"]["wall_ns"] = [90, 91] * 4
        result = decide(trials)
        self.assertFalse(result["within"]["boost8"])
        self.assertFalse(compare(result, "slope8", "best")["saved"])
        trials["boost8"]["wall_ns"] = [50] * 8
        self.assertFalse(verdict([result, decide(trials)], "boost8")["passed"])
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
                    "scripts.d29.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    "S1792",
                    [["boost8", "cpu8"]],
                    np.zeros(2048, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "boost8")


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the actual disjoint panel for negative tests. A seed alone
        # can regenerate earlier fork layouts rejected by the live session.
        def inputs():
            for session, data in zip(SESSIONS, regenerate(), strict=True):
                if session == "first":
                    cls.x = data[2]["S1792"][0][0]
                    cls.labels = data[3]["S1792"]
                yield data

        cls.study = audit(inputs())

    def test_offline_rejects_changed_work_and_routes(self):
        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(r for r in doc["blocks"] if r["batch"] == "S1792")
        groups, _, info = assignments(self.x)
        labels = self.labels
        self.assertEqual(info, b["scores"])
        self.assertEqual(
            check_trials(b["trials"], b["refs"], groups, labels), b["result"]
        )
        for field in ("device", "assignment", "work", "time"):
            t = deepcopy(b["trials"])
            if field == "device":
                t["boost8"]["device_ns"][0] = -1
            elif field == "assignment":
                t["slope8"]["gpu_small"]["order"] = "changed"
            elif field == "work":
                t["metal"]["work"][0][10] += 1
            else:
                t["fixed512"]["selection_ns"][3] = -1
            with self.assertRaises(ValueError):
                check_trials(t, b["refs"], groups, labels)

    def test_complete_replay(self):
        study = self.study
        for s in study["sessions"].values():
            self.assertEqual(s["calls"], 8192)
            self.assertEqual(s["predictions"], 17825792)
            self.assertEqual(len(s["rows"]), 128)
        self.assertEqual(render(study), (ROOT / "results.html").read_text())


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal and clang++",
)
class NativeTests(unittest.TestCase):
    def test_live_choices_and_output_order(self):
        _, route, opts = models()[0]
        rng = np.random.default_rng(130990)
        large = tuple(
            x[np.arange(128) % 16] for x in panel(65, "rooms", 16, 130996, set())[:3]
        )
        islands = panel(33, "islands", 32, 130997, set())[:3]
        slalom = panel(33, "slalom", 32, 130998, set())[:3]
        forks = panel(33, "forks", 32, 130999, set())[:3]
        with runtime() as pool:
            for n, m in ((0, 0), (0, 2048), (64, 1280), (448, 800)):
                order = rng.permutation(
                    np.r_[
                        np.arange(n) % 32,
                        32 + np.arange(m) % 32,
                        64 + np.arange(2048 - n - m) % 32,
                    ]
                )
                small = tuple(
                    np.concatenate(cols)[order]
                    for cols in zip(islands, slalom, forks, strict=True)
                )
                xs = (small[0], large[0])
                refs = targets((small, large))
                groups, _, _ = assignments(small[0])
                for k in ("boost8", "slope8"):
                    out, chosen, _, _ = dispatch(
                        pool, k, xs, route, opts["square_stay"]
                    )
                    np.testing.assert_array_equal(chosen, groups[k])
                    self.assertTrue(correct(grade(out, (small, large)), refs))
                    self.assertEqual(out[0].device > 0, bool(len(chosen)))
