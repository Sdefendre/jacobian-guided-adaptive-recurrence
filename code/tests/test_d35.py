"""D3.5 checks on independent ranks, balanced timing and saved outcomes."""

from itertools import permutations
import json
from time import perf_counter_ns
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
    from scripts.d35.design import (
        COHORTS,
        MIXES,
        POLICIES,
        SEEDS,
        SESSIONS,
        decide,
        schedule,
        verdict,
    )
    from scripts.d35.dispatch import dispatch, runtime, select
    from scripts.d35.measure import assignments, measure


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_registered_schedule(self):
        self.assertEqual(tuple(map(len, COHORTS.values())), (12, 16, 8, 8))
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
        for q, broad, flex, direct, switch in (
            (0, 0, 0, 0, 0),
            (0, 768, 0, 0, 0),
            (0, 896, 0, 192, 192),
            (0, 1024, 0, 256, 256),
            (1, 639, 0, 0, 0),
            (1, 640, 0, 0, 256),
            (127, 639, 64, 64, 64),
            (128, 639, 128, 128, 128),
            (127, 640, 64, 64, 256),
            (128, 640, 128, 128, 256),
            (128, 767, 128, 128, 256),
            (128, 768, 128, 256, 256),
            (255, 767, 192, 192, 256),
            (256, 1024, 256, 256, 256),
            (448, 1024, 448, 448, 448),
            (2048, 2048, 512, 512, 512),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[:broad] = 15
            scores[:q] = 5
            np.random.default_rng(q).shuffle(scores)
            for arm, n in zip(
                POLICIES[2:],
                (flex, 256, flex, 256, direct, direct, switch, switch),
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
        self.assertEqual(groups["switch640"][127], 131)
        self.assertEqual(groups["flex8"].size, 64)
        self.assertNotIn(259, groups["fixedaxes"])
        np.testing.assert_array_equal(groups["fixedaxes"], groups["fixedrepeat"])
        np.testing.assert_array_equal(groups["direct256"], groups["directrepeat"])
        self.assertEqual(
            set(info["moved"]),
            {"direct256", "switchrepeat", "fixedaxes", "directrepeat", "switch640"},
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
                    "scripts.d35.measure.dispatch",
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
                (128, 511),
                (128, 512),
                (128, 513),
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
                    start = perf_counter_ns()
                    out, chosen, _, _, keep, finish = dispatch(
                        pool, k, xs, route, opts["square_stay"], start
                    )
                    end = perf_counter_ns() - start
                    self.assertTrue(0 < finish[0] <= end)
                    self.assertTrue(
                        0 < finish[1] < finish[2] <= end
                        if len(chosen)
                        else finish[1:] == (0, 0)
                    )
                    np.testing.assert_array_equal(chosen, groups[k])
                    np.testing.assert_array_equal(keep, wanted[k])
                    self.assertTrue(correct(grade(out, (small, large)), refs))
                    self.assertEqual(out[0].device > 0, bool(len(chosen)))


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ScoringTests(unittest.TestCase):
    def test_worker_timing_bounds(self):
        from scripts.d35.measure import check_finish

        def check(timing, has_gpu=True):
            check_finish(
                dict(finish_ns=[timing], wall_ns=[100], selection_ns=[4]), has_gpu
            )

        check([80, 8, 90])
        check([65, 0, 0], False)
        for times in (
            [True, 8, 90],
            [0, 8, 90],
            [100, 9, 8],
            [80, 3, 8],
            [80, 8, 101],
            [101, 8, 90],
        ):
            with self.assertRaises(ValueError):
                check(times)
        with self.assertRaises(ValueError):
            check([65, 0, 50], False)

    def test_no_layout_shortcuts(self):
        from scripts.d35.data import generate, from_archive

        for session in SESSIONS:
            with self.assertRaises(ValueError):
                generate(session, set())
        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "incomplete.zip"
            bad.write_bytes(b"incomplete")
            with self.assertRaises(ValueError):
                from_archive(bad)

    def test_controlled_inputs_reach_both_sides_of_the_quota_rounding(self):
        from scripts.d35.data import generate
        from scripts.d35.design import BOUNDARY
        from scripts.d35.data import boundary

        # Use a short, separate calibration fixture outside the study seeds.
        slots = {k: MIXES[k] for k in ("Q127-512a", "Q128-512b")}
        with (
            patch("scripts.d35.data.MIXES", slots),
            patch("scripts.d35.data.PRIOR", 0),
            patch("scripts.d35.data.PER_SESSION", 4224),
            patch("scripts.d35.data.BASES", (138500, 139500)),
        ):
            with patch("scripts.d35.data.boundary", wraps=boundary) as build:
                _, _, batches, _ = generate("first", set())
                self.assertEqual(build.call_count, 2)
        for k, (small, _) in batches.items():
            group, _, info, _ = assignments(small[0])
            q = BOUNDARY[k][0]
            self.assertEqual((info["eligible"], info["broad"]), (q, 640))
            self.assertEqual(
                (len(group["direct256"]), len(group["switch640"])), (q // 64 * 64, 256)
            )

    def test_majority_and_means_required_for_each_pair_of_arms(self):
        from scripts.d35.report import boundary, compare, supported

        def row(batch, original, repeat):
            return dict(
                batch=batch,
                session="first",
                eligible=127,
                broad=640,
                twice_ns=dict(
                    flex8=100,
                    fixedaxes=98,
                    switch640=original,
                    switchrepeat=repeat,
                    direct256=100,
                    directrepeat=100,
                ),
            )

        a, b = row("Q127-512a", 90, 90), row("Q127-512b", 90, 90)
        self.assertFalse(supported(compare([])))
        self.assertTrue(supported(boundary([a, b])["127"]))
        self.assertFalse(supported(boundary([a, b])["128"]))
        # Extra S512 and natural S512 are outside the controlled test.
        self.assertFalse(
            supported(boundary([row("S512", 90, 90), row("S512-9", 90, 90)])["127"])
        )
        for key in ("switchrepeat", "switch640"):
            b["twice_ns"][key] = 100
            self.assertFalse(supported(compare([a, b])))
            b["twice_ns"][key] = 160
            self.assertFalse(supported(compare([a, b, row("c", 90, 90)])))
            b["twice_ns"][key] = 90

    def test_clocks_use_per_round_last_and_post(self):
        from scripts.d35.report import finish

        row = dict(
            finish_ns={"x": [[90, 5, 80], [30, 7, 80], [54, 30, 54]]},
            calls_ns={"x": [100, 91, 60]},
        )
        f = finish(row, "x")
        self.assertEqual((f["cpu_last"], f["metal_last"]), (1, 1))
        self.assertEqual(f["post_ms"], 10 / 1e6)
        self.assertEqual(f["host_ms"], 73 / 1e6)


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.d35 import report
        from scripts.d35.data import exclusions

        _, seen = exclusions()

        def inputs():
            for i, data in enumerate(report.regenerate(seen)):
                if i == 0:
                    cls.x = data[2]["S512"][0][0]
                    cls.labels = data[3]["S512"]
                yield data

        cls.study = report.audit(inputs())
        cls.size = len(seen)

    def test_full_replay(self):
        from scripts.d35.design import ROOT
        from scripts.d35 import report
        from scripts.d35.tables import tables

        self.assertEqual(self.size, 992896)
        for session in self.study["sessions"].values():
            self.assertEqual(
                (session["calls"], session["predictions"]), (35200, 76595200)
            )
            self.assertEqual(len(session["rows"]), 352)
            for name, v in session["inputs"].items():
                q, broad = v["eligible"], v["broad"]
                self.assertEqual(v["gpu"]["flex8"], min(q // 64 * 64, 512))
                for k, cutoff in (
                    ("switch640", 640),
                    ("switchrepeat", 640),
                    ("direct256", 768),
                    ("directrepeat", 768),
                ):
                    if q == 0:
                        wanted = 256 if broad >= 1024 else 192 if broad >= 896 else 0
                    else:
                        wanted = (
                            256 if q < 256 and broad >= cutoff else v["gpu"]["flex8"]
                        )
                    self.assertEqual(v["gpu"][k], wanted)
                if name.startswith("Q"):
                    self.assertEqual((q, broad), (int(name[1:4]), 128 + int(name[5:8])))
        stats = report.summary(self.study)
        self.assertEqual(stats, json.loads((ROOT / "summary.json").read_bytes()))
        self.assertEqual(report.render(self.study), (ROOT / "results.html").read_text())
        self.assertEqual(tables(self.study), (ROOT / "details.md").read_text())

    def test_modified_repeat_rejected(self):
        from copy import deepcopy
        from scripts.d35.design import ROOT
        from scripts.d35.measure import check_trials

        b = next(
            b
            for b in json.loads((ROOT / "first.json").read_bytes())["blocks"]
            if b["batch"] == "S512"
        )
        group, _, info, _ = assignments(self.x)
        self.assertEqual(info, b["scores"])
        for key in ("order", "work", "clock", "finish"):
            trials = deepcopy(b["trials"])
            repeat = trials["switchrepeat"]
            if key == "order":
                repeat["gpu_small"]["order"] = "bad"
            elif key == "work":
                repeat["sides"][0]["columns"] += 1
            elif key == "finish":
                repeat["finish_ns"][0][0] = repeat["wall_ns"][0] + 1
            else:
                repeat["wall_ns"][0] = 0
            with self.assertRaises(ValueError):
                check_trials(trials, b["refs"], group, self.labels)
