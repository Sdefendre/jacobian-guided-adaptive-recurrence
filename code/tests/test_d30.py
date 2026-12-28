"""Exercise the score boundary, CPU fallback, GPU splits and D3.0 replay."""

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
    from scripts.d30.design import (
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
    from scripts.d30.dispatch import dispatch, runtime, select
    from scripts.d30.measure import assignments, check_trials, measure
    from scripts.d30.report import (
        audit,
        regenerate,
        render,
        diagnostics,
        variation,
        summary,
    )


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual((len(MAIN), len(SHIFT)), (12, 8))
        self.assertEqual(len(MIXES), 20)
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

    def test_cutoff_and_stable_order(self):
        rng = np.random.default_rng(30)
        for n in (0, 63, 64, 127, 128, 255, 256, 257, 448, 511, 512, 513, 2048):
            for m in (1023, 1024, 1025):
                scores = np.full(2048, 16, np.uint8)
                scores[:m] = 15
                scores[:n] = 5
                rng.shuffle(scores)
                quota = 256 if n < 256 and m >= 1024 else min(512, n // 64 * 64)
                gpu = sorted(range(len(scores)), key=scores.__getitem__)[:quota]
                cpu = np.setdiff1d(np.arange(2048), gpu)

                def rank(i):
                    return 0 if 6 <= scores[i] <= 15 else 1 if scores[i] <= 5 else 2

                for arm in ("switch8", "order8"):
                    keep, chosen = select(scores, arm)
                    np.testing.assert_array_equal(chosen, gpu)
                    np.testing.assert_array_equal(
                        keep, cpu if arm == "switch8" else sorted(cpu, key=rank)
                    )
        with self.assertRaises(ValueError):
            select(scores, "bad")

    def test_repeat_cannot_change_registered_result(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["switch8"]["wall_ns"] = [98] * 8
        trials["flexrepeat"]["wall_ns"] = [50] * 8
        outcome = decide(trials)
        self.assertTrue(verdict([outcome], "switch8")["passed"])
        self.assertFalse(compare(outcome, "switch8", "repeat")["within"])
        rows = [dict(outcome, choice="flex8") for _ in range(2)]
        audit = diagnostics(rows)
        self.assertEqual(audit["correct"], 2)
        self.assertEqual(audit["winner_changes"], 2)
        self.assertAlmostEqual(
            audit["choice_gap_ms"] + audit["live_gap_ms"],
            audit["live_ms"] - audit["best_ms"],
        )

    def test_earlier_switch_prices_the_repeat(self):
        from scripts.d30.report import prediction

        rows = [
            dict(
                eligible=64,
                broad=n,
                choice="flex8",
                best="fixed256",
                twice_ns={
                    "fixed256": 80,
                    "flex8": 100,
                    "fixedrepeat": 88,
                    "flexrepeat": 99,
                },
            )
            for n in (767, 768)
        ]
        original = prediction(rows, 1024)
        early = prediction(rows, 768)
        self.assertEqual((original["agreement"], early["agreement"]), (0, 1))
        self.assertEqual((early["changed"], early["improved"]), (1, 1))
        self.assertEqual(early["comparisons"]["best"]["within"], 1)
        self.assertAlmostEqual(early["comparisons"]["best"]["time"], 93.5 / 2e6)

    def test_repeat_boundaries(self):
        rows = [
            dict(twice_ns={"flexrepeat": v, "flex8": 100}) for v in (89, 90, 110, 111)
        ]
        result = variation(rows, "flexrepeat")
        self.assertEqual((result["above"], result["below"]), (1, 1))
        self.assertAlmostEqual(result["median_absolute"], 10.5)
        self.assertEqual(result["signed"], 0)

    def test_reject_bad_archive(self):
        from scripts.d30.data import from_archive

        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "other.zip"
            bad.write_bytes(b"missing inputs")
            with self.assertRaises(ValueError):
                from_archive(bad)

    def test_exact_latency_limits(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["fixed256"]["wall_ns"] = [105] * 8
        trials["switch8"]["wall_ns"] = [110] * 8
        trials["order8"]["wall_ns"] = [90] * 8
        result = decide(trials)
        self.assertEqual(result["best"], "flex8")
        self.assertTrue(result["within"]["switch8"])
        self.assertTrue(compare(result, "order8", "best")["saved"])
        self.assertFalse(verdict([result], "switch8")["passed"])
        self.assertTrue(verdict([result], "order8")["passed"])
        trials["switch8"]["wall_ns"] = [110, 111] * 4
        trials["order8"]["wall_ns"] = [90, 91] * 4
        result = decide(trials)
        self.assertFalse(result["within"]["switch8"])
        self.assertFalse(compare(result, "order8", "best")["saved"])
        trials["switch8"]["wall_ns"] = [50] * 8
        self.assertFalse(verdict([result, decide(trials)], "switch8")["passed"])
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
                    "scripts.d30.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    "S1792",
                    [["switch8", "cpu8"]],
                    np.zeros(2048, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "switch8")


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
        groups, _, info, _ = assignments(self.x)
        labels = self.labels
        self.assertEqual(info, b["scores"])
        self.assertEqual(
            check_trials(b["trials"], b["refs"], groups, labels), b["result"]
        )
        for field in ("device", "assignment", "work", "time"):
            t = deepcopy(b["trials"])
            if field == "device":
                t["switch8"]["device_ns"][0] = -1
            elif field == "assignment":
                t["order8"]["gpu_small"]["order"] = "changed"
            elif field == "work":
                t["metal"]["work"][0][10] += 1
            else:
                t["fixedrepeat"]["selection_ns"][3] = -1
            with self.assertRaises(ValueError):
                check_trials(t, b["refs"], groups, labels)

    def test_complete_replay(self):
        study = self.study
        for s in study["sessions"].values():
            self.assertEqual(s["calls"], 10240)
            self.assertEqual(s["predictions"], 22282240)
            self.assertEqual(len(s["rows"]), 160)
        self.assertEqual(
            summary(study), json.loads((ROOT / "summary.json").read_bytes())
        )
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
                groups, _, _, wanted = assignments(small[0])
                for k in ("switch8", "order8"):
                    out, chosen, _, _, keep = dispatch(
                        pool, k, xs, route, opts["square_stay"]
                    )
                    np.testing.assert_array_equal(chosen, groups[k])
                    np.testing.assert_array_equal(keep, wanted[k])
                    self.assertTrue(correct(grade(out, (small, large)), refs))
                    self.assertEqual(out[0].device > 0, bool(len(chosen)))
