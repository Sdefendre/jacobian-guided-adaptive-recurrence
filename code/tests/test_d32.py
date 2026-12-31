"""Exercise the score boundary, CPU fallback, GPU splits and D3.2 replay."""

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
    from scripts.d32 import confirm
    from scripts.d32.data import exclusions
    from scripts.d32.design import (
        MAIN,
        BOUNDARY,
        COHORTS,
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
    from scripts.d32.dispatch import dispatch, runtime, select
    from scripts.d32.measure import assignments, check_trials, measure
    from scripts.d32.report import (
        audit,
        confirmations,
        replication,
        regenerate,
        render,
        diagnostics,
        variation,
        summary,
    )


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_confirmation_schedule(self):
        self.assertEqual(tuple(confirm.MIXES), ("S896-1", "S897-2", "S896-3", "S897-4"))
        self.assertEqual((confirm.PRIOR, confirm.PER_SESSION), (516736, 8320))
        for name, counts in confirm.MIXES.items():
            self.assertEqual(counts, MIXES[name.split("-")[0]])
        for session, direction in zip(SESSIONS, (1, -1), strict=True):
            blocks = list(confirm.schedule(session))
            self.assertEqual(len(blocks), 32)
            self.assertEqual(
                [b[2] for b in blocks], [b[2] for b in list(schedule(session))[:32]]
            )
            slots = tuple(confirm.MIXES)[::direction]
            for j, seed in enumerate(SEEDS[::direction]):
                for i in range(4):
                    self.assertEqual(blocks[4 * j + i][:2], (seed, slots[(i + j) % 4]))

    def test_registered_schedule(self):
        self.assertEqual((len(MAIN), len(SHIFT)), (12, 8))
        self.assertEqual(len(MIXES), 24)
        self.assertEqual(
            tuple(n for group in COHORTS.values() for n in group), tuple(MIXES)
        )
        self.assertEqual(len(BOUNDARY), 4)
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
        for q, broad, flex, step, guard in (
            (0, 0, 0, 0, 0),
            (0, 896, 0, 192, 0),
            (0, 1024, 0, 256, 0),
            (0, 1025, 0, 256, 256),
            (1, 767, 0, 0, 0),
            (1, 768, 0, 0, 192),
            (127, 895, 64, 64, 192),
            (128, 896, 128, 192, 192),
            (127, 1023, 64, 192, 192),
            (128, 1024, 128, 256, 256),
            (255, 1024, 192, 256, 256),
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
                (flex, 256, flex, 256, 256, step, step, guard),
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
            groups["stepaxes"][127:132].tolist(), [131, 160, 250, 127, 128]
        )
        self.assertEqual(groups["fixed256"][127], 127)
        self.assertEqual(groups["flex8"].size, 64)
        self.assertNotIn(259, groups["fixedaxes"])
        self.assertEqual(info["moved"]["stepaxes"], 124)
        np.testing.assert_array_equal(cpu["step8"], cpu["stepaxes"])

    def test_repeat_cannot_change_outcome(self):
        trials = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        trials["stepaxes"]["wall_ns"] = [98] * 10
        trials["flexrepeat"]["wall_ns"] = [50] * 10
        outcome = decide(trials)
        self.assertTrue(verdict([outcome], "stepaxes")["passed"])
        self.assertFalse(compare(outcome, "stepaxes", "repeat")["within"])
        rows = [
            dict(
                outcome,
                session="first",
                batch="S128",
                quota=dict.fromkeys(POLICIES, 128),
                moved={"stepaxes": 0, "fixedaxes": 0},
                device=dict.fromkeys(POLICIES, 1),
            )
            for _ in range(8)
        ]
        report = diagnostics(rows)
        self.assertEqual(report["winner_changes"], 8)
        self.assertEqual(report["ordering"]["stepaxes"]["changed"]["count"], 0)
        self.assertEqual(report["ordering"]["stepaxes"]["same"]["batches"], 1)

    def test_repeat_boundaries(self):
        rows = [
            dict(twice_ns={"flexrepeat": v, "flex8": 100}) for v in (89, 90, 110, 111)
        ]
        result = variation(rows, "flexrepeat")
        self.assertEqual((result["above"], result["below"]), (1, 1))
        self.assertAlmostEqual(result["median_absolute"], 10.5)
        self.assertEqual(result["signed"], 0)

    def test_reject_bad_archive(self):
        from scripts.d32.data import from_archive

        with tempfile.TemporaryDirectory() as folder:
            bad = Path(folder) / "other.zip"
            bad.write_bytes(b"missing inputs")
            with self.assertRaises(ValueError):
                from_archive(bad)

    def test_exact_latency_limits(self):
        trials = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        trials["fixedaxes"]["wall_ns"] = [105] * 10
        trials["step8"]["wall_ns"] = [110] * 10
        trials["stepaxes"]["wall_ns"] = [90] * 10
        result = decide(trials)
        self.assertEqual(result["best"], "flex8")
        self.assertTrue(result["within"]["step8"])
        self.assertTrue(compare(result, "stepaxes", "best")["saved"])
        self.assertFalse(verdict([result], "step8")["passed"])
        self.assertTrue(verdict([result], "stepaxes")["passed"])
        trials["step8"]["wall_ns"] = [110, 111] * 5
        trials["stepaxes"]["wall_ns"] = [90, 91] * 5
        result = decide(trials)
        self.assertFalse(result["within"]["step8"])
        self.assertFalse(compare(result, "stepaxes", "best")["saved"])
        trials["step8"]["wall_ns"] = [50] * 10
        self.assertFalse(verdict([result, decide(trials)], "step8")["passed"])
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
                    "scripts.d32.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    "S1792",
                    [["step8", "cpu8"]],
                    np.zeros(2048, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "step8")


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the actual disjoint panel for negative tests. A seed alone
        # can regenerate earlier fork layouts rejected by the live session.
        _, seen = exclusions()

        def inputs():
            for session, data in zip(SESSIONS, regenerate(seen), strict=True):
                if session == "first":
                    cls.x = data[2]["S1792"][0][0]
                    cls.labels = data[3]["S1792"]
                yield data

        cls.study = audit(inputs())
        cls.confirmation = confirmations(seen)
        cls.size = len(seen)

    def test_follow_up(self):
        self.assertEqual(self.size, 533376)
        self.assertEqual(
            self.confirmation, json.loads((ROOT / "confirmation.json").read_bytes())
        )
        self.assertEqual(self.confirmation["pooled"]["batches"], 8)
        for s in self.confirmation["sessions"].values():
            self.assertEqual(s["within"] + len(s["misses"]), 32)
            self.assertEqual(sum(v["count"] for v in s["ordering"].values()), 32)

    def test_distinct_decisions(self):
        rows = deepcopy(
            [
                r
                for r in self.study["sessions"]["first"]["rows"]
                if r["batch"] == "S896"
            ][:2]
        )
        for r in rows:
            r["twice_ns"].update(stepaxes=110, step8=111, flex8=112, fixedaxes=100)
            r.update(best="fixedaxes", within={"stepaxes": True})
        self.assertTrue(replication(rows)["narrow_pass"])
        self.assertFalse(replication(rows)["original_pass"])
        rows[0]["twice_ns"]["stepaxes"] = 111
        rows[0]["within"]["stepaxes"] = False
        self.assertFalse(replication(rows)["narrow_pass"])
        self.assertEqual(len(replication(rows)["misses"]), 1)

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
                t["step8"]["device_ns"][0] = -1
            elif field == "assignment":
                t["stepaxes"]["gpu_small"]["order"] = "changed"
            elif field == "work":
                t["metal"]["work"][0][10] += 1
            else:
                t["fixedrepeat"]["selection_ns"][3] = -1
            with self.assertRaises(ValueError):
                check_trials(t, b["refs"], groups, labels)

    def test_complete_replay(self):
        study = self.study
        for s in study["sessions"].values():
            self.assertEqual(s["calls"], 19200)
            self.assertEqual(s["predictions"], 41779200)
            self.assertEqual(len(s["rows"]), 192)
            for name, (expected, slalom) in BOUNDARY.items():
                info = s["inputs"][name]
                self.assertEqual(
                    (info["eligible"], info["broad"]), (expected, 128 + slalom)
                )
                self.assertEqual(info["gpu"]["stepaxes"], 192 if slalom == 895 else 256)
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
                (0, 1024),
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
