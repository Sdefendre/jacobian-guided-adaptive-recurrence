"""On-device controls, exact decisions and replay checks for D2.6."""

from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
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
    from scripts.d23.dispatch import Answer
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
    from scripts.d26.report import audit, render, validate
    from scripts.d26.run import source_hash
    from scripts.recordings import matches_source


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

    def test_failed_requests_drain_their_shards_and_preserve_the_cause(self):
        opts = dict(arm="stay", mix=1, temp=0.24)
        for policy, cause in (
            ("share8", "metal"),
            ("share8", "submit"),
            ("queue8", "submit"),
            ("queue8", "cpu"),
            ("tail8", "metal"),
            ("dense8", "metal"),
        ):
            n = 4096 if policy == "share8" else 2048
            xs = np.ones((n, 33, 33), np.uint8), np.ones((n // 16, 65, 65), np.uint8)
            with (
                self.subTest(policy=policy, cause=cause),
                ThreadPoolExecutor(2) as pool,
                ThreadPoolExecutor(1) as caller,
            ):
                started, release, cancelled = Event(), Event(), Event()
                jobs = []
                submit = pool.submit

                def fail():
                    self.assertTrue(started.wait(5))
                    raise ArithmeticError(cause)

                def cpu(x, *args, **kwargs):
                    if cause == "cpu" and x is xs[1] and args[1] == 0:
                        fail()
                    started.set()
                    release.wait(10)
                    raise RuntimeError("sibling failed")

                def track(*args):
                    if cause == "submit" and len(jobs) == 5:
                        fail()
                    job = submit(*args)
                    jobs.append(job)
                    job.add_done_callback(
                        lambda f: cancelled.set() if f.cancelled() else None
                    )
                    return job

                base = SimpleNamespace(cpu=cpu, pools={8: pool})
                with (
                    patch.object(pool, "submit", track),
                    patch("scripts.d26.dispatch.tile_solver", return_value=cpu),
                    patch(
                        "scripts.d26.dispatch.metal_small",
                        side_effect=lambda *args: fail(),
                    ),
                ):
                    request = caller.submit(
                        dispatch, SimpleNamespace(base=base), policy, xs, {}, opts
                    )
                    try:
                        self.assertTrue(cancelled.wait(5))
                        with self.assertRaises(TimeoutError):
                            request.result(timeout=0.05)
                    finally:
                        release.set()
                    with self.assertRaisesRegex(ArithmeticError, cause):
                        request.result(timeout=5)
                    self.assertTrue(all(job.done() for job in jobs))
                self.assertEqual(pool.submit(int, "42").result(timeout=5), 42)

    @staticmethod
    def recorded_block():
        small = np.ones((16, 5, 5), np.uint8)
        small[1::4] = 0
        xs = small, small[:8]
        batch = [(x, x, np.ones(len(x), np.int32)) for x in xs]
        masks = assignment(xs)

        def solve(router, policy, inputs, route, model):
            out = []
            for (x, _, distance), mask, seconds in zip(
                batch, masks[policy], (101.4e-9, 203.4e-9), strict=True
            ):
                stats = np.zeros((len(x), 4))
                stats[:, 0] = np.arange(len(x)) + np.where(mask, 12, 8)
                out.append(Answer(x, 3 * distance, stats, seconds if mask.any() else 0))
            return out

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("scripts.d26.measure.dispatch", solve),
            patch(
                "scripts.d26.measure.perf_counter_ns",
                side_effect=range(0, 128000, 1000),
            ),
        ):
            path = Path(folder) / "block.json"
            fit = (SEEDS[0], {}, {"square_stay": {}})
            measure(None, batch, fit, "D", next(schedule("first"))[2], path)
            block = json.loads(path.read_bytes())
        return block["trials"], block["refs"], masks

    def test_commands_are_rounded_separately_and_bound_to_each_side(self):
        rows, refs, masks = self.recorded_block()
        self.assertEqual(rows["metal"]["command_ns"], [[101, 203]] * 8)
        self.assertEqual(rows["metal"]["device_ns"], [304] * 8)
        self.assertEqual(rows["queue8"]["command_ns"], [[0, 0]] * 8)
        self.assertEqual(rows["half8"]["command_ns"], [[0, 203]] * 8)
        self.assertEqual(rows["dense8"]["command_ns"], [[101, 0]] * 8)
        for policy, pair in (
            ("metal", [304]),
            ("metal", [304, 0]),
            ("metal", [101.0, 203]),
            ("metal", [101, 204]),
            ("dense8", [0, 101]),
            ("queue8", [-1, 1]),
        ):
            row = rows[policy]
            with (
                self.subTest(policy=policy, pair=pair),
                patch.dict(row, command_ns=[*row["command_ns"][:-1], pair]),
                self.assertRaisesRegex(ValueError, "per-command"),
            ):
                check_trials(rows, refs, masks)
        row = rows["metal"]
        with (
            patch.dict(row, wall_ns=[303] * 8),
            self.assertRaisesRegex(ValueError, "wall time"),
        ):
            check_trials(rows, refs, masks)
        del row["command_ns"]
        with self.assertRaisesRegex(ValueError, "Missing per-command"):
            check_trials(rows, refs, masks)

    def test_recompute_split_work_from_per_maze_controls(self):
        rows, refs, masks = self.recorded_block()
        side = rows["dense8"]["sides"][0]
        self.assertEqual(side["gpu_cases"], 4)
        for changes in (
            dict(gpu_columns=1),
            dict(gpu_columns=side["gpu_columns"] + 0.5),
            dict(gpu_cases=4.0),
            dict(metal=1),
            dict(columns=side["gpu_columns"] + 11),
            dict(gpu_columns=side["gpu_columns"] + 1),
            dict(column_digest="0" * 64),
        ):
            with (
                self.subTest(changes=changes),
                patch.dict(side, changes),
                self.assertRaises(ValueError),
            ):
                check_trials(rows, refs, masks)
        work = rows["metal"]["work"][0]
        work[0], work[1] = work[1], work[0]
        with self.assertRaisesRegex(ValueError, "per-grid work"):
            check_trials(rows, refs, masks)
        work[0] = True
        with self.assertRaisesRegex(ValueError, "control work"):
            check_trials(rows, refs, masks)
        del rows["metal"]["work"]
        with self.assertRaisesRegex(ValueError, "Missing per-grid"):
            check_trials(rows, refs, masks)

    def test_fractional_per_maze_work_preserves_failed_command_times(self):
        x = np.ones((16, 5, 5), np.uint8)
        d = np.ones(16, np.int32)
        stats = np.zeros((16, 4))
        stats[:, 0] = 8
        stats[:2, 0] = (7.5, 8.5)
        out = (Answer(x, 3 * d, stats, 101e-9), Answer(x, 3 * d, stats, 203e-9))
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("scripts.d26.measure.dispatch", return_value=out),
        ):
            path = Path(folder) / "failed.json"
            fit = (SEEDS[0], {}, {"square_stay": {}})
            with self.assertRaisesRegex(ValueError, "per-maze"):
                measure(None, [(x, x, d)] * 2, fit, "D", [["metal"]], path)
            doc = json.loads(path.read_bytes())
            self.assertEqual(doc["failure"]["stage"], "grade")
            self.assertEqual(doc["trials"]["metal"]["command_ns"], [[101, 203]])

    def test_only_published_records_can_use_the_legacy_format(self):
        raw = (ROOT / "first.json").read_bytes()
        doc = json.loads(raw)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first.json"
            path.write_bytes(raw)
            self.assertTrue(matches_source(path, doc, source_hash(), study=ROOT.name))
            self.assertFalse(matches_source(path, doc, "unknown", study=ROOT.name))
            path.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "modified historical"):
                validate("first", doc, {}, {}, folder=path.parent)
        doc["blocks"][0]["trials"]["dense8"]["sides"][0]["gpu_cases"] = 512.0
        with self.assertRaisesRegex(ValueError, "modified historical"):
            validate("first", doc, {}, {})
        doc["metadata"]["source"] = source_hash()
        with self.assertRaisesRegex(ValueError, "format version"):
            validate("first", doc, {}, {})

    def test_changed_placement_digest_rejected(self):
        block = json.loads((ROOT / "first.json").read_bytes())["blocks"][0]
        # D is interleaved with the room maze second in each consecutive four.
        x = np.zeros((2048, 2, 2), np.uint8)
        x[1::4] = 1
        masks = assignment((x, x[:128]))
        self.assertEqual(
            check_trials(block["trials"], block["refs"], masks, archived=True),
            block["result"],
        )
        row = block["trials"]["dense8"]
        with (
            patch.dict(row, device_ns=[v * 100 for v in row["wall_ns"]]),
            self.assertRaises(ValueError),
        ):
            check_trials(block["trials"], block["refs"], masks, archived=True)
        for columns in (1, row["sides"][0]["gpu_columns"] + 0.5):
            with (
                patch.dict(row["sides"][0], gpu_columns=columns),
                self.assertRaises(ValueError),
            ):
                check_trials(block["trials"], block["refs"], masks, archived=True)
        block["trials"]["dense8"]["sides"][0]["assignment"] = "changed"
        with self.assertRaises(ValueError):
            check_trials(block["trials"], block["refs"], masks, archived=True)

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
