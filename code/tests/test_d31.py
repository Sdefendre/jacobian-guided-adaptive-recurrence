"""Exercise the score boundary, CPU fallback, GPU splits and D3.1 replay."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
from statistics import median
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
    from scripts.d31 import confirm, packing
    from scripts.d31.data import exclusions, generate
    from scripts.d31.design import (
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
    from scripts.d31.dispatch import dispatch, runtime, select
    from scripts.d31.measure import assignments, check_trials, measure
    from scripts.d31.report import (
        audit,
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
        rng = np.random.default_rng(31)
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
        trials = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        trials["order8"]["wall_ns"] = [98] * 10
        trials["flexrepeat"]["wall_ns"] = [50] * 10
        outcome = decide(trials)
        self.assertTrue(verdict([outcome], "order8")["passed"])
        self.assertFalse(compare(outcome, "order8", "repeat")["within"])
        rows = [dict(outcome, choice="flex8") for _ in range(2)]
        audit = diagnostics(rows)
        self.assertEqual(audit["correct"], 2)
        self.assertEqual(audit["live_ms"], 98 / 1e6)
        self.assertEqual(audit["winner_changes"], 2)
        self.assertAlmostEqual(
            audit["choice_gap_ms"] + audit["live_gap_ms"],
            audit["live_ms"] - audit["best_ms"],
        )

    def test_intermediate_and_early_thresholds(self):
        for broad, expected in (
            (895, (64, 64, 64)),
            (896, (64, 64, 192)),
            (959, (64, 64, 192)),
            (960, (64, 256, 192)),
            (1023, (64, 256, 192)),
            (1024, (256, 256, 256)),
        ):
            scores = np.full(2048, 16, np.uint8)
            scores[:broad] = 15
            scores[:64] = 5
            for policy, n in zip(("order8", "early8", "step8"), expected, strict=True):
                keep, chosen = select(scores, policy)
                np.testing.assert_array_equal(chosen, np.arange(n))
                np.testing.assert_array_equal(keep, np.arange(n, 2048))
            scores[:448] = 5
            for policy in ("order8", "early8", "step8"):
                self.assertEqual(len(select(scores, policy)[1]), 448)

    def test_identical_queues_for_matching_quotas(self):
        scores = np.random.default_rng(31).permutation(
            np.repeat([0, 5, 6, 15, 16, 50], [20, 76, 510, 304, 600, 538])
        )
        for original, same in (
            ("flex8", ("flexrepeat", "order8")),
            ("fixed256", ("fixedrepeat",)),
        ):
            keep, gpu = select(scores, original)
            for name in same:
                other, chosen = select(scores, name)
                np.testing.assert_array_equal(other, keep)
                np.testing.assert_array_equal(chosen, gpu)
        self.assertFalse(
            np.array_equal(select(scores, "switch8")[0], select(scores, "order8")[0])
        )

    def test_repeated_estimate_uses_only_matched_controls(self):
        from scripts.d31.report import prediction

        rows = [
            dict(
                eligible=128,
                broad=limit,
                choice="flex8",
                best="fixed256",
                twice_ns=dict(flex8=100, fixed256=80, flexrepeat=105, fixedrepeat=82),
            )
            for limit in (767, 768, 1023)
        ]
        check = prediction(rows, 768)
        self.assertEqual((check["changed"], check["improved"]), (2, 2))
        self.assertEqual(check["comparisons"]["best"]["within"], 2)
        self.assertEqual(prediction(rows, 1024)["comparisons"]["best"]["within"], 0)

    def test_axis_tie_break_and_two_case_swap(self):
        x = np.ones((256, 33, 33), np.uint8)
        x[125:130, 4:10, :] = 0
        x[128] = 1
        x[128, 4:7, :] = 0
        x[128, :, 4:7] = 0
        permutations = packing.orders(x)
        self.assertEqual(
            permutations["axes"][125:130].tolist(), [128, 125, 126, 127, 129]
        )
        self.assertEqual(
            permutations["swap"][125:130].tolist(), [128, 125, 127, 126, 129]
        )
        for order in permutations.values():
            self.assertCountEqual(order, range(256))

    def test_repeat_boundaries(self):
        rows = [
            dict(twice_ns={"flexrepeat": v, "flex8": 100}) for v in (89, 90, 110, 111)
        ]
        result = variation(rows, "flexrepeat")
        self.assertEqual((result["above"], result["below"]), (1, 1))
        self.assertAlmostEqual(result["median_absolute"], 10.5)
        self.assertEqual(result["signed"], 0)

    def test_reject_bad_archive(self):
        from scripts.d31.data import from_archive

        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "other.zip"
            bad.write_bytes(b"missing inputs")
            with self.assertRaises(ValueError):
                from_archive(bad)

    def test_exact_latency_limits(self):
        trials = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        trials["fixed256"]["wall_ns"] = [105] * 10
        trials["switch8"]["wall_ns"] = [110] * 10
        trials["order8"]["wall_ns"] = [90] * 10
        result = decide(trials)
        self.assertEqual(result["best"], "flex8")
        self.assertTrue(result["within"]["switch8"])
        self.assertTrue(compare(result, "order8", "best")["saved"])
        self.assertFalse(verdict([result], "switch8")["passed"])
        self.assertTrue(verdict([result], "order8")["passed"])
        trials["switch8"]["wall_ns"] = [110, 111] * 5
        trials["order8"]["wall_ns"] = [90, 91] * 5
        result = decide(trials)
        self.assertFalse(result["within"]["switch8"])
        self.assertFalse(compare(result, "order8", "best")["saved"])
        trials["switch8"]["wall_ns"] = [50] * 10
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
                    "scripts.d31.measure.dispatch",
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
        cls.packing = []
        _, seen = exclusions()

        def inputs():
            for session in SESSIONS:
                data = generate(session, seen)
                if session == "first":
                    cls.x = data[2]["S1792"][0][0]
                    cls.labels = data[3]["S1792"]
                cls.packing.extend(
                    info
                    for info, _, _ in packing.prepare(
                        session, ((name, data[2][name][0]) for name in MAIN)
                    )
                )
                yield data

        cls.study = audit(inputs())
        cls.checks = []
        for session in SESSIONS:
            check = json.loads((ROOT / f"confirm-{session}.json").read_bytes())
            data = confirm.generate(session, seen)
            confirm.validate(check, session, data)
            cls.checks.append(check)
        cls.total = len(seen)

    def test_new_s896_inputs_and_matched_timing(self):
        self.assertEqual(self.total, 418176)
        for doc in self.checks:
            blocks = doc["blocks"]
            self.assertEqual(len(blocks), 96)
            for b in blocks:
                a, b_order = b["sequence"][::2], b["sequence"][1::2]
                self.assertEqual(a.count("stable"), 5)
                self.assertTrue(all(i != j for i, j in zip(a, b_order, strict=True)))
                self.assertEqual([s["timely"] for s in b["sides"]], [2048, 128])
            stats = confirm.summarize(blocks)
            self.assertEqual(
                stats["all"]["n"], sum(v["n"] for k, v in stats.items() if k != "all")
            )
            self.assertEqual(
                stats["all"]["wins"],
                sum(
                    median(b["trials"]["axes"]["wall_ns"])
                    < median(b["trials"]["stable"]["wall_ns"])
                    for b in blocks
                ),
            )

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

    def test_device_only_diagnostic(self):
        records = [
            json.loads(line)
            for line in (ROOT / "packing.jsonl").read_text().splitlines()
        ]
        for i, (info, record) in enumerate(zip(self.packing, records, strict=True)):
            packing.check(info, record, i)
        stats = packing.summary(records)
        self.assertEqual(stats["all"]["count"], 192)
        records[0]["device_ns"]["axes"].pop()
        with self.assertRaises(ValueError):
            packing.check(self.packing[0], records[0], 0)

    def test_complete_replay(self):
        study = self.study
        for s in study["sessions"].values():
            self.assertEqual(s["calls"], 16000)
            self.assertEqual(s["predictions"], 34816000)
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
            for n, m in (
                (0, 0),
                (0, 2048),
                (64, 832),
                (64, 896),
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
