"""D2.7 assignment, paired timing and device parity checks."""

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
    from scripts.d26.dispatch import runtime
    from scripts.d27.design import (
        HYBRIDS,
        POLICIES,
        ROOT,
        ROOMS,
        SEEDS,
        SESSIONS,
        counts,
        decision,
        draw_seed,
        schedule,
    )
    from scripts.d27.dispatch import dispatch, select
    from scripts.d27.islands import COUNTS, sequence
    from scripts.d27.measure import assignments, check_trials, measure
    from scripts.d27.report import audit, render


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class MixtureTests(unittest.TestCase):
    def test_balance_and_draw_independence(self):
        draws = set()
        for rooms in ROOMS:
            a, b, c, d = counts(rooms)
            self.assertEqual((b, a + b + c + d), (rooms, 2048))
            self.assertLessEqual(max(a, c, d) - min(a, c, d), 1)
        for session in SESSIONS:
            blocks = list(schedule(session))
            self.assertCountEqual(
                [(s, n) for s, n, _ in blocks],
                [(s, n) for s in SEEDS for n in ROOMS],
            )
            for fit, n, rounds in blocks:
                draws.add(draw_seed(session, n, fit))
                for row in rounds:
                    self.assertCountEqual(row, POLICIES)
                for col in zip(*rounds, strict=True):
                    self.assertCountEqual(col, POLICIES)
                self.assertCountEqual(
                    [(a, b) for row in rounds for a, b in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )
        self.assertEqual(len(draws), 96)
        followup = list(sequence())
        self.assertCountEqual(
            [(s, n) for s, n, _, _ in followup],
            [(s, n) for s in SEEDS for n in COUNTS],
        )
        self.assertEqual(len(draws.union(d for _, _, d, _ in followup)), 144)
        self.assertEqual(
            [order for *_, order in followup],
            [order for *_, order in schedule("first")],
        )

    def test_random_order_and_stable_ties(self):
        n = 128
        x = np.random.default_rng(9).integers(0, 4, (n, 33, 33), dtype=np.uint8)
        index = np.arange(n)
        for seed in (12, 45):
            expected = assignments(x, seed)
            for k in HYBRIDS:
                keep, take = select(x, k, seed)
                np.testing.assert_array_equal(index[take], expected[k])
                np.testing.assert_array_equal(
                    index[keep], np.setdiff1d(index, expected[k])
                )
            self.assertCountEqual(expected["sort8"], expected["random8"])
            self.assertFalse(np.array_equal(expected["sort8"], expected["random8"]))
        x[:] = 1
        x[0, 0] = 3
        np.testing.assert_array_equal(select(x, "dense8", 1)[1], index[-32:])
        x[:16, 10, :] = 0
        x[16:32, :, 10] = 0
        np.testing.assert_array_equal(select(x, "span8", 1)[1], index[32:64])

    def test_margin_uses_faster_control_and_integer_medians(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["tail8"]["wall_ns"] = [120] * 8
        trials["dense8"]["wall_ns"] = [90] * 8
        result = decision(trials)["tests"]["selection"]
        self.assertEqual(result, dict(best="random8", win=True, passed=True))
        trials["dense8"]["wall_ns"] = [90, 91] * 4
        self.assertFalse(decision(trials)["tests"]["selection"]["passed"])
        trials["tail8"]["wall_ns"] = [90, 91] * 4
        self.assertFalse(decision(trials)["tests"]["selection"]["win"])
        trials["random8"]["wall_ns"][4] = 0
        with self.assertRaises(ValueError):
            decision(trials)

    def test_invalid_call_persists_and_stops(self):
        batch = tuple(
            (
                np.zeros((n, side, side), np.uint8),
                np.zeros((n, side, side), np.uint8),
                np.ones(n, np.int32),
            )
            for n, side in ((8, 33), (4, 65))
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "failure.json"
            with (
                patch(
                    "scripts.d27.measure.dispatch",
                    side_effect=ArithmeticError("failure"),
                ) as call,
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (1, {}, {"square_stay": {}}),
                    0,
                    [["metal", "cpu8"]],
                    9,
                    np.zeros(8, int),
                    path,
                )
            call.assert_called_once()
            saved = json.loads(path.read_bytes())
            self.assertEqual(saved["status"], "failed")
            self.assertEqual(saved["failure"]["policy"], "metal")

    def test_tampered_work_and_order(self):
        # All nonzero counts tie. Recreate the panel for Span8’s wall scores.
        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(b for b in doc["blocks"] if b["rooms"] == 2048)
        x = panel(33, "rooms", 2048, 127061, set())[0]
        x = x[np.random.default_rng(127064).permutation(len(x))]
        labels = np.ones(len(x), int)
        groups = assignments(x, b["draw"])
        trials = b["trials"]
        self.assertEqual(check_trials(trials, b["refs"], groups, labels), b["result"])
        for name, field in (
            ("cpu8", "work"),
            ("metal", "work"),
            ("sort8", "gpu_small"),
            ("span8", "selection_ns"),
        ):
            trials = deepcopy(b["trials"])
            row = trials[name]
            if field == "work":
                row[field][0][0] += 1
            elif field == "gpu_small":
                row[field]["order"] = "invalid"
            else:
                row[field][0] = -1
            with self.assertRaises(ValueError):
                check_trials(trials, b["refs"], groups, labels)

    def test_complete_replay(self):
        study = audit()
        for session in (*study["sessions"].values(), study["extra"]):
            self.assertEqual(session["calls"], 3072)
            self.assertEqual(session["predictions"], 6684672)
            self.assertEqual(len(session["rows"]), 48)
        self.assertEqual(render(study), (ROOT / "results.html").read_text())


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_restore_input_order_and_reject_unsafe_arrays(self):
        _, route, opts = models()[0]
        rng = np.random.default_rng(127940)
        data = []
        for n, count in ((33, 2048), (65, 128)):
            cases = [
                panel(n, f, 24, 129800 + i + n, set())[:3]
                for i, f in enumerate(("rooms", "slalom", "forks"))
            ]
            order = rng.permutation(np.arange(count) % 72)
            data.append(
                tuple(np.concatenate(col)[order] for col in zip(*cases, strict=True))
            )
        a, b = (v[0] for v in data)
        refs = targets(data)
        with self.assertRaises(ValueError):
            dispatch(None, "dense8", (a[::-1], b), route, opts["square_stay"], 1)
        with runtime() as router:
            for k in POLICIES:
                out, selected, cost = dispatch(
                    router, k, (a, b), route, opts["square_stay"], 1
                )
                self.assertTrue(correct(grade(out, data), refs))
                if k in HYBRIDS:
                    np.testing.assert_array_equal(
                        np.arange(2048)[selected], assignments(a, 1)[k]
                    )
                    self.assertGreaterEqual(cost, 0)
