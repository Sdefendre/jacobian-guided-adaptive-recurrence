"""D3.4 checks on independent ranks, balanced timing and saved outcomes."""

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
    from scripts.d34.design import (
        COHORTS,
        MIXES,
        POLICIES,
        SEEDS,
        SESSIONS,
        decide,
        schedule,
        verdict,
    )
    from scripts.d34.dispatch import dispatch, runtime, select
    from scripts.d34.measure import assignments, measure


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual(tuple(map(len, COHORTS.values())), (12, 16, 8))
        self.assertEqual(
            tuple(k for cohort in COHORTS.values() for k in cohort), tuple(MIXES)
        )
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

    def test_quotas_and_matched_pairs(self):
        x = np.ones((2048, 33, 33), np.uint8)
        for q, broad, flex, early, direct, low in (
            (0, 0, 0, 0, 0, 0),
            (0, 768, 0, 0, 0, 0),
            (0, 896, 0, 192, 192, 192),
            (0, 1024, 0, 256, 256, 256),
            (1, 511, 0, 0, 0, 0),
            (1, 512, 0, 0, 0, 256),
            (127, 767, 64, 64, 64, 256),
            (128, 768, 128, 192, 256, 256),
            (192, 767, 192, 192, 192, 256),
            (255, 895, 192, 192, 256, 256),
            (127, 1023, 64, 192, 256, 256),
            (128, 1024, 128, 256, 256, 256),
            (256, 1024, 256, 256, 256, 256),
            (448, 1024, 448, 448, 448, 448),
            (2048, 2048, 512, 512, 512, 512),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[:broad] = 15
            scores[:q] = 5
            np.random.default_rng(q).shuffle(scores)
            for arm, n in zip(
                POLICIES[2:],
                (flex, 256, flex, 256, early, direct, direct, low),
                strict=True,
            ):
                keep, chosen = select(x, scores, arm)
                gpu = sorted(range(len(scores)), key=scores.__getitem__)[:n]
                cpu = np.setdiff1d(np.arange(2048), gpu)
                np.testing.assert_array_equal(chosen, gpu)
                np.testing.assert_array_equal(
                    keep,
                    sorted(
                        cpu,
                        key=lambda i: 0
                        if 6 <= scores[i] <= 15
                        else 1
                        if scores[i] <= 5
                        else 2,
                    ),
                )
        with self.assertRaises(ValueError):
            select(x, scores, "bad")

    def test_stable_ties_and_group_boundary(self):
        x = np.ones((2048, 33, 33), np.uint8)
        x[127:1024, 4:10, :] = 0
        x[1024:, 4:20, :] = 0
        for i in (131, 160, 250, 259):
            x[i] = 1
            x[i, 4:7, :] = 0
            x[i, :, 4:7] = 0
        groups, scores, info, cpu = assignments(x)
        self.assertEqual((info["eligible"], info["broad"]), (127, 1024))
        for k in POLICIES[2:]:
            keep, gpu = select(x, scores, k)
            np.testing.assert_array_equal(keep, cpu[k])
            np.testing.assert_array_equal(gpu, groups[k])
        self.assertEqual(
            groups["direct256"][127:132].tolist(), [131, 160, 250, 127, 128]
        )
        self.assertEqual(groups["lowjump"][127], 131)
        self.assertEqual(groups["flex8"].size, 64)
        self.assertNotIn(259, groups["fixedaxes"])
        np.testing.assert_array_equal(groups["fixedaxes"], groups["fixedrepeat"])
        np.testing.assert_array_equal(groups["direct256"], groups["directrepeat"])
        self.assertEqual(
            set(info["moved"]),
            {"direct256", "earlyaxes", "fixedaxes", "directrepeat", "lowjump"},
        )

    def test_no_substitution_and_exact_ceiling(self):
        trials = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        trials["fixedaxes"]["wall_ns"] = [105] * 10
        trials["direct256"]["wall_ns"] = [110] * 10
        trials["flexrepeat"]["wall_ns"] = [50] * 10
        edge = decide(trials)
        self.assertTrue(edge["within"]["direct256"])
        self.assertFalse(verdict([edge], "direct256")["passed"])
        trials["direct256"]["wall_ns"] = [110, 111] * 5
        miss = decide(trials)
        self.assertFalse(miss["within"]["direct256"])
        trials["direct256"]["wall_ns"] = [70] * 10
        win = decide(trials)
        self.assertTrue(verdict([edge, win], "direct256")["passed"])
        self.assertFalse(verdict([miss, win], "direct256")["passed"])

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
                    "scripts.d34.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    "S1792",
                    [["direct256", "cpu8"]],
                    np.zeros(2048, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "direct256")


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
            for n, m in (
                (0, 0),
                (0, 2048),
                (0, 1024),
                (64, 448),
                (64, 704),
                (64, 832),
                (64, 1280),
                (448, 800),
            ):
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
                for k in wanted:
                    out, chosen, _, _, keep = dispatch(
                        pool, k, xs, route, opts["square_stay"]
                    )
                    np.testing.assert_array_equal(chosen, groups[k])
                    np.testing.assert_array_equal(keep, wanted[k])
                    self.assertTrue(correct(grade(out, (small, large)), refs))
                    self.assertEqual(out[0].device > 0, bool(len(chosen)))


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ScoringTests(unittest.TestCase):
    def test_narrow_test_needs_both_and_strict_majority(self):
        from scripts.d34.report import quotas, replicated

        rows = []
        for name in ("a", "b"):
            rows.append(
                dict(
                    session="first",
                    batch=name,
                    quota=dict(direct256=256, earlyaxes=192, lowjump=256),
                    twice_ns=dict(
                        direct256=90, directrepeat=90, earlyaxes=100, lowjump=95
                    ),
                    device_twice_ns=dict(
                        direct256=80, directrepeat=80, earlyaxes=90, lowjump=88
                    ),
                )
            )
        self.assertTrue(replicated(quotas(rows)))
        self.assertFalse(replicated(quotas(rows, earlier=True)))
        rows[1]["twice_ns"]["directrepeat"] = 101
        self.assertFalse(replicated(quotas(rows)))
        self.assertEqual(quotas(rows)["changed"]["repeat"]["batch_wins"], 1)
        for row in rows:
            row["quota"]["direct256"] = 128
            row["twice_ns"]["lowjump"] = 85
        self.assertTrue(replicated(quotas(rows, earlier=True)))
        rows[1]["twice_ns"]["lowjump"] = 95
        self.assertFalse(replicated(quotas(rows, earlier=True)))

    def test_no_layout_shortcuts(self):
        from scripts.d34.data import generate, from_archive

        for session in SESSIONS:
            with self.assertRaises(ValueError):
                generate(session, set())
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "incomplete.zip"
            bad.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                from_archive(bad)

    def test_supplement_ties_empty_bands_and_natural_check(self):
        from scripts.d34.report import prediction

        def point(name, broad, low):
            return dict(
                session="second",
                batch=name,
                broad=broad,
                quota=dict(lowjump=256, direct256=64),
                twice_ns=dict(lowjump=low, direct256=100, directrepeat=101),
            )

        rows = [
            point("S384-6", 512, 110),
            point("S512-9", 640, 90),
            point("S512", 640, 90),
        ]
        self.assertTrue(prediction(rows)["split"])
        self.assertFalse(prediction(rows[:-1])["natural"])
        self.assertFalse(prediction(rows[1:])["split"])
        self.assertTrue(prediction(rows[1:])["natural"])
        rows[0]["twice_ns"]["lowjump"] = 101
        self.assertFalse(prediction(rows)["split"])
        rows[0]["quota"]["direct256"] = 256
        self.assertIsNone(
            prediction(rows)["bands"]["below"]["comparisons"]["direct256"]
        )


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.d34 import report
        from scripts.d34.data import exclusions

        _, seen = exclusions()

        def inputs():
            for i, data in enumerate(report.regenerate(seen)):
                if i == 0:
                    cls.x = data[2]["S704"][0][0]
                    cls.labels = data[3]["S704"]
                yield data

        cls.study = report.audit(inputs())
        cls.size = len(seen)

    def test_full_replay(self):
        from scripts.d34.design import ROOT
        from scripts.d34 import report
        from scripts.d34.tables import tables

        self.assertEqual(self.size, 812416)
        for session in self.study["sessions"].values():
            self.assertEqual(
                (session["calls"], session["predictions"]), (28800, 62668800)
            )
            self.assertEqual(len(session["rows"]), 288)
            for name, v in session["inputs"].items():
                q, broad = v["eligible"], v["broad"]
                early = v["gpu"]["earlyaxes"]
                for k, cutoff in (
                    ("direct256", 768),
                    ("directrepeat", 768),
                    ("lowjump", 512),
                ):
                    wanted = 256 if 0 < q < 256 and broad >= cutoff else early
                    self.assertEqual(v["gpu"][k], wanted)
                if name == "Half forks":
                    self.assertEqual(early, 256)
                if name == "S704":
                    self.assertEqual((early, v["gpu"]["direct256"]), (192, 256))
        stats = report.summary(self.study)
        self.assertEqual(stats, json.loads((ROOT / "summary.json").read_bytes()))
        self.assertEqual(report.render(self.study), (ROOT / "results.html").read_text())
        self.assertEqual(tables(self.study), (ROOT / "details.md").read_text())

    def test_modified_repeat_rejected(self):
        from copy import deepcopy
        from scripts.d34.design import ROOT
        from scripts.d34.measure import check_trials

        b = next(
            b
            for b in json.loads((ROOT / "first.json").read_bytes())["blocks"]
            if b["batch"] == "S704"
        )
        group, _, info, _ = assignments(self.x)
        self.assertEqual(info, b["scores"])
        for key in ("order", "work", "clock"):
            trials = deepcopy(b["trials"])
            repeat = trials["directrepeat"]
            if key == "order":
                repeat["gpu_small"]["order"] = "bad"
            elif key == "work":
                repeat["sides"][0]["columns"] += 1
            else:
                repeat["wall_ns"][0] = 0
            with self.assertRaises(ValueError):
                check_trials(trials, b["refs"], group, self.labels)
