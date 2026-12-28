"""On-device controls, exact decisions and replay checks for D2.6."""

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
    from scripts.d26.design import (
        ORDER,
        POLICIES,
        SEEDS,
        ROOT,
        schedule,
        decision,
        join,
    )
    from scripts.d26.dispatch import dense_indices, dispatch, runtime
    from scripts.d26.measure import assignment, check_trials, measure
    from scripts.d26.mix import NAMES, sequence, mixtures
    from scripts.d26.report import audit, render


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class DispatchTests(unittest.TestCase):
    def test_rotations_and_pairings(self):
        for session, names in {**ORDER, "mix": NAMES}.items():
            blocks = list(sequence() if session == "mix" else schedule(session))
            self.assertCountEqual(
                [(s, n) for s, n, _ in blocks], [(s, n) for s in SEEDS for n in names]
            )
            self.assertEqual(blocks[0][0], SEEDS[-1 if session == "second" else 0])
            for _, _, order in blocks:
                for row in order:
                    self.assertCountEqual(row, POLICIES)
                for col in zip(*order, strict=True):
                    self.assertCountEqual(col, POLICIES)
                self.assertCountEqual(
                    [(x, y) for row in order for x, y in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )

    def test_cpu_choice_and_exact_boundary(self):
        trials = {k: dict(wall_ns=[100] * 8) for k in POLICIES}
        trials["cpu8"]["wall_ns"] = [120] * 8
        trials["dense8"]["wall_ns"] = [90] * 8
        trials["tail8"]["wall_ns"] = [88] * 8
        row = decision(trials)
        self.assertEqual(row["winner"], "tail8")
        self.assertEqual(row["tests"]["primary"], dict(best="queue8", passed=True))
        self.assertFalse(row["tests"]["all"]["passed"])
        trials["dense8"]["wall_ns"] = [90, 91] * 4
        row = decision(trials)
        self.assertFalse(row["tests"]["primary"]["passed"])
        self.assertTrue(row["tests"]["cpu"]["passed"])
        trials["metal"]["wall_ns"][0] = 0
        with self.assertRaises(ValueError):
            decision(trials)

    def test_stable_choice_ignores_token_magnitudes(self):
        a = np.ones((16, 3, 3), np.uint8)
        a[0, 0, :] = 3
        a[15, 0, 0] = 0
        keep, gpu = dense_indices(a)
        np.testing.assert_array_equal(gpu, [11, 12, 13, 14])
        np.testing.assert_array_equal(
            np.sort(np.concatenate([keep, gpu])), np.arange(16)
        )
        masks = assignment((a, a))
        np.testing.assert_array_equal(np.flatnonzero(masks["dense8"][0]), gpu)
        np.testing.assert_array_equal(
            np.flatnonzero(masks["tail8"][0]), [12, 13, 14, 15]
        )

    def test_exploratory_inputs_hold_large_batch_fixed(self):
        def data(base):
            tags = np.arange(base, base + 2048, dtype=np.int32)
            x = (
                (np.arange(4) < (tags % 4 + 1)[:, None])
                .astype(np.uint8)
                .reshape(-1, 2, 2)
            )
            return ((x, x, tags), (x[:128], x[:128], tags[:128]))

        cases = {"F": data(0), "G": data(2048)}
        manifest, batches = mixtures(cases)
        self.assertEqual(
            [manifest[k]["families"]["rooms"] for k in NAMES], [512, 512, 0, 1024]
        )
        ordered = batches["ordered"][0][2]
        shuffled = batches["shuffled"][0][2]
        self.assertFalse(np.array_equal(ordered, shuffled))
        np.testing.assert_array_equal(ordered, np.sort(shuffled))
        for b in batches.values():
            self.assertIs(b[1], cases["F"][1])
            self.assertEqual(len(np.unique(b[0][2])), 2048)

    def test_failed_block_is_recoverable(self):
        x = np.ones((16, 5, 5), np.uint8)
        batch = [(x, x, np.ones(16, np.int32))] * 2
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "error.json"
            with (
                patch(
                    "scripts.d26.measure.dispatch",
                    side_effect=ArithmeticError("GPU error"),
                ),
                self.assertRaises(ArithmeticError),
            ):
                measure(
                    None,
                    batch,
                    (110201, {}, {"square_stay": {}}),
                    "test",
                    [["metal"]],
                    p,
                )
            failed = json.loads(p.read_bytes())
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(failed["failure"]["policy"], "metal")
            self.assertGreater(failed["failure"]["wall_ns"], 0)

    def test_noncontiguous_native_input_rejected(self):
        xs = (
            np.zeros((2048, 33, 33), np.uint8)[::-1],
            np.zeros((128, 65, 65), np.uint8),
        )
        with self.assertRaises(ValueError):
            dispatch(None, "queue8", xs, {}, dict(arm="stay", mix=1, temp=0.24))

    def test_changed_placement_digest_rejected(self):
        block = json.loads((ROOT / "first.json").read_bytes())["blocks"][0]
        # D is interleaved with the room maze second in each consecutive four.
        x = np.zeros((2048, 2, 2), np.uint8)
        x[1::4] = 1
        masks = assignment((x, x[:128]))
        self.assertEqual(
            check_trials(block["trials"], block["refs"], masks), block["result"]
        )
        block["trials"]["dense8"]["sides"][0]["assignment"] = "changed"
        with self.assertRaises(ValueError):
            check_trials(block["trials"], block["refs"], masks)

    def test_complete_replay(self):
        study = audit()
        for v in study["sessions"].values():
            self.assertEqual(v["calls"], 3072)
            self.assertEqual(v["predictions"], 8912896)
        self.assertEqual(study["exploratory"]["calls"], 2048)
        self.assertEqual(render(study), (ROOT / "results.html").read_text())


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_output_assembly_and_native_parity(self):
        _, route, opts = models()[0]
        rng = np.random.default_rng(126980)
        batch = []
        for n, count in ((33, 2048), (65, 128)):
            rooms = panel(n, "rooms", 32, 126980 + n, set())[:3]
            forks = panel(n, "forks", 32, 127080 + n, set())[:3]
            order = rng.permutation(np.arange(count) % 64)
            batch.append(
                tuple(
                    np.concatenate(pair)[order]
                    for pair in zip(rooms, forks, strict=True)
                )
            )
        with runtime() as router:
            for data in (batch, join(batch, batch)):
                xs = tuple(d[0] for d in data)
                refs = targets(data)
                for k in POLICIES:
                    out = dispatch(router, k, xs, route, opts["square_stay"])
                    self.assertTrue(correct(grade(out, data), refs))
                    if k == "cpu8":
                        cpu = out
                    if k == "queue8":
                        for a, b in zip(cpu, out, strict=True):
                            for u, v in zip(a[:3], b[:3], strict=True):
                                np.testing.assert_array_equal(u, v)
