"""Integration checks for the measured dispatcher and the independent record audit."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import json
import math
from itertools import permutations
from pathlib import Path
import shutil
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d22.data import panel
    from scripts.d22.metal import RESULT
    from scripts.d22.models import models
    from scripts.d23.dispatch import Answer, Dispatcher
    from scripts.d23.data import targets
    from scripts.d23.evaluate import correct, grade
    from scripts.d24.calibrate import read_plan
    from scripts.d24.data import ROOT, CELLS, read_record
    from scripts.d24.direct import Direct
    from scripts.d24.measure import checkpoints, measure, order
    from scripts.d24.evaluate import N_CALLS, positions, schedules, summary
    from scripts.d24.report import render, audit, check_block, replay_summary
    from scripts.d24.router import FIXED, POLICIES, Router, runtime


def cpu(x, route, **kwargs):
    return x.astype(np.int32), x[:, 0, 0].astype(np.int32), np.ones((len(x), 4)), None


def gpu(x, route, **kwargs):
    m, t, _, _ = cpu(x, route)
    return m, t, np.zeros(len(x), RESULT), 0.001, None


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class RoutingTests(unittest.TestCase):
    def test_direct_counts_and_budget(self):
        solve = Direct(lambda policy, *args: policy)
        for w in (1, 8):
            self.assertEqual(
                solve("adaptive", ([0] * 512, [0] * 128), w, None, None), "forward"
            )
            self.assertEqual(
                solve("adaptive", ([0] * 128, [0] * 512), w, None, None),
                "reverse" if w == 1 else "half",
            )

    def test_checkpoint_preserves_failed_attempt_without_panel_cache(self):
        x = np.ones((2, 5, 5), np.uint8)
        batch = [(x, x, np.ones(2, np.int32))] * 2
        fit = (110201, {}, {"square_stay": {}})

        def fail(*args):
            raise ArithmeticError("device failed")

        calls = 0

        def unstable(*args):
            nonlocal calls
            calls += 1
            t = np.full(2, 2 + calls, np.int32)
            return "cpu", (Answer(x, t, np.zeros((2, 4))),) * 2

        with tempfile.TemporaryDirectory() as folder:
            cache = checkpoints(Path(folder) / "test.json", None)
            for index, (solve, rotations, error, stage) in enumerate(
                [
                    (fail, [["cpu"]], ArithmeticError, "dispatch"),
                    (unstable, [["cpu"], ["cpu"]], ArithmeticError, "compare"),
                    (unstable, [["cpu"]], ValueError, "validate"),
                ]
            ):
                dest = cache / f"{index}.json"
                with self.assertRaises(error):
                    measure(solve, batch, fit, "primary-1", rotations, checkpoint=dest)
                record = json.loads(dest.read_bytes())
                self.assertEqual(record["status"], "failed")
                self.assertEqual(record["failure"]["stage"], stage)
                if index == 0:
                    self.assertGreater(record["failure"]["wall_ns"], 0)
                elif index == 1:
                    row = record["trials"]["cpu"]
                    self.assertEqual(len(row["wall_ns"]), 2)
                    self.assertNotEqual(
                        row["sides"][0]["ticks"], record["failure"]["sides"][0]["ticks"]
                    )
                else:
                    self.assertEqual(len(record["trials"]["cpu"]["wall_ns"]), 1)

    def test_live_selection_and_reassembly(self):
        small, large = (
            np.broadcast_to(
                (np.arange(n) % 251).astype(np.uint8)[:, None, None], (n, d, d)
            )
            for n, d in ((2048, 33), (512, 65))
        )
        table = dict(zip(CELLS, (*FIXED, "half"), strict=True))
        model = dict(mix=1.0, temp=0.24, arm="stay")
        with ExitStack() as stack:
            pools = {n: stack.enter_context(ThreadPoolExecutor(n)) for n in (2, 8)}
            base = Dispatcher(cpu, {33: gpu, 65: gpu}, pools)
            router = Router(base, table)
            for cell, ((a, b), w) in CELLS.items():
                grids = small[:a], large[:b]
                tag, outputs = router("adaptive", grids, w, {}, model)
                self.assertEqual(tag, table[cell])
                self.assertEqual(
                    [y.device > 0 for y in outputs],
                    [tag in ("metal", "forward"), tag in ("metal", "reverse", "half")],
                )
                for x, r in zip(grids, outputs, strict=True):
                    np.testing.assert_array_equal(r.marks, x)
                    np.testing.assert_array_equal(r.ticks, x[:, 0, 0])
                if tag == "half":
                    self.assertTrue((outputs[1].stats[: b // 2] == 1).all())
                    self.assertTrue((outputs[1].stats[b // 2 :] == 0).all())
            with self.assertRaises(ValueError):
                router("adaptive", (small[:16], large[:16]), 8, {}, model)
            with self.assertRaises(ValueError):
                router("cpu", grids, 2, {}, model)
            with self.assertRaises(ValueError):
                router("half", (small[:16], large[:17]), 1, {}, model)
            with self.assertRaises(ValueError):
                Router(base, {"primary-1": "adaptive"})

    def test_balanced_trials_and_cost_denominator(self):
        calls = 0
        sessions = list(schedules())
        self.assertEqual(len(set(sessions)), 16)
        for i, c in sessions:
            visits = list(positions(i, c))
            self.assertEqual(len(set((p, k) for p, k, _ in visits)), 12)
            for _, _, rows in visits:
                calls += len(rows)
                for col in zip(*rows):
                    self.assertCountEqual(col, POLICIES)
                self.assertCountEqual(
                    [(a, b) for row in rows for a, b in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )
        self.assertEqual(calls, N_CALLS)
        self.assertEqual(calls, 1152)

    def test_each_cell_rotates_across_fits(self):
        for condition in ("ordinary", "competing"):
            for panel in ("A", "B"):
                starts = {k: [] for k in CELLS}
                first_cells = []
                for i in range(8):
                    visits = [
                        (k, rows)
                        for p, k, rows in positions(i, condition)
                        if p == panel
                    ]
                    first_cells.append(visits[0][0])
                    for k, rows in visits:
                        starts[k].append(rows[0][0])
                self.assertCountEqual(first_cells[:6], CELLS)
                for cell, policies in starts.items():
                    with self.subTest(condition=condition, panel=panel, cell=cell):
                        self.assertCountEqual(policies[:6], POLICIES)
                        self.assertEqual(policies[6:], policies[:2])

    def test_individual_command_timings(self):
        x = np.ones((4, 5, 5), np.uint8)
        batch = [(x, x, np.ones(4, np.int32))] * 2
        fit = (110201, {}, {"square_stay": {}})
        times = {
            "cpu": [0, 0],
            "metal": [101, 203],
            "forward": [101, 0],
            "reverse": [0, 203],
            "half": [0, 203],
        }

        def solve(policy, *args):
            tag = "metal" if policy == "adaptive" else policy
            stats = np.zeros((4, 4))
            stats[:, 0] = 8
            return tag, tuple(
                Answer(x, np.full(4, 3, np.int32), stats, ns / 1e9) for ns in times[tag]
            )

        rotations = order(0)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch(
                "scripts.d24.measure.perf_counter_ns", side_effect=range(0, 72000, 1000)
            ),
        ):
            dest = Path(folder) / "record.json"
            measure(solve, batch, fit, "primary-1", rotations, "metal", checkpoint=dest)
            block = json.loads(dest.read_bytes())

        def check(row):
            check_block(row, "primary-1", 110201, rotations, block["refs"], "metal")

        check(block)
        for trial in block["trials"].values():
            expected = times[trial["choice"]]
            self.assertEqual(trial["command_ns"], [expected] * 6)
            self.assertEqual(trial["device_ns"], [sum(expected)] * 6)

        for policy, pair in [
            ("metal", [304, 0]),
            ("metal", [101, 204]),
            ("metal", [101]),
            ("adaptive", [101.0, 203]),
            ("forward", [0, 101]),
            ("cpu", [1, -1]),
        ]:
            with self.subTest(policy=policy, pair=pair), self.assertRaises(ValueError):
                bad = deepcopy(block)
                bad["trials"][policy]["command_ns"][0] = pair
                check(bad)
        bad = deepcopy(block)
        del bad["trials"]["metal"]["command_ns"]
        with self.assertRaises(ValueError):
            check(bad)
        bad = deepcopy(block)
        trial = bad["trials"]["half"]
        trial["command_ns"][0][1] = trial["device_ns"][0] = 100 * trial["wall_ns"][0]
        with self.assertRaises(ValueError):
            check(bad)

    def test_reject_impossible_archive_telemetry(self):
        doc, _ = read_record(ROOT, "direct")
        block = doc["runs"][0]["blocks"]["primary-1"]

        def check(row):
            check_block(
                row,
                "primary-1",
                110201,
                block["order"],
                block["refs"],
                "forward",
                archived=True,
            )

        check(block)
        half = block["trials"]["half"]
        side = half["sides"][1]
        self.assertEqual(side["gpu_cases"], 64)
        bad = deepcopy(block)
        bad["trials"]["half"]["device_ns"][0] = 100 * half["wall_ns"][0]
        with self.assertRaises(ValueError):
            check(bad)
        for key, value in [
            ("gpu_columns", 1),
            ("gpu_columns", side["columns"] - 1),
            ("gpu_columns", side["gpu_columns"] + 0.5),
            ("columns", float(side["columns"])),
            ("gpu_cases", 64.0),
            ("columns", 10 * side["columns"]),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                bad = deepcopy(block)
                bad["trials"]["half"]["sides"][1][key] = value
                check(bad)

    def test_metal_error_drains_cpu_tasks_before_return(self):
        grids = tuple(np.ones((16, n, n), np.uint8) for n in (33, 65))
        opts = dict(mix=1.0, temp=0.24, arm="stay")
        with ExitStack() as stack:
            caller = stack.enter_context(ThreadPoolExecutor(1))
            pools = {n: stack.enter_context(ThreadPoolExecutor(n)) for n in (2, 8)}
            for workers in (1, 8):
                for policy in ("forward", "reverse", "half"):
                    with self.subTest(policy=policy, workers=workers):
                        started, failed, release, finished = (Event() for _ in range(4))

                        def blocked_cpu(*args, **kwargs):
                            started.set()
                            release.wait(5)
                            finished.set()
                            raise RuntimeError("CPU sibling failed")

                        def failed_gpu(*args, **kwargs):
                            self.assertTrue(started.wait(5))
                            failed.set()
                            raise ArithmeticError("Metal failed")

                        base = Dispatcher(
                            blocked_cpu, {33: failed_gpu, 65: failed_gpu}, pools
                        )
                        request = caller.submit(
                            Router(base, {}), policy, grids, workers, {}, opts
                        )
                        try:
                            self.assertTrue(failed.wait(5))
                            with self.assertRaises(TimeoutError):
                                request.result(timeout=0.05)
                        finally:
                            release.set()
                        with self.assertRaisesRegex(ArithmeticError, "Metal failed"):
                            request.result(timeout=5)
                        self.assertTrue(finished.is_set())

    def test_legacy_format_requires_original_record(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "direct.json"
            dest.write_bytes((ROOT / dest.name).read_bytes())
            read_record(dest.parent, "direct")
            dest.write_bytes(dest.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                read_record(dest.parent, "direct")

    def test_archive_uses_original_addition_order(self):
        blocks = {cell: dict(ms=dict.fromkeys(POLICIES, 0.1)) for cell in CELLS}
        with self.assertRaisesRegex(ValueError, "Incomplete cycle"):
            replay_summary({}, 0, archived=True)
        # Exercise the difference even when CI runs on Python 3.11.
        with patch("scripts.d24.evaluate.sum", math.fsum, create=True):
            archived = replay_summary(blocks, 0, archived=True)
            current = replay_summary(blocks, 0, archived=False)
        for field in ("charged_ms", "lower_ms"):
            self.assertEqual(archived[field], 0.6)
            self.assertEqual(current[field], math.fsum([0.1] * len(CELLS)))

    def test_calibration_cost_and_hindsight_controls(self):
        blocks = {}
        for k, (_, w) in CELLS.items():
            ms = dict.fromkeys(POLICIES, 20.0)
            ms["adaptive"] = 9.0
            ms["cpu" if w == 8 else "forward"] = 10.0
            blocks[k] = dict(ms=ms)
        initial = summary(blocks, 0)
        self.assertEqual(initial["budget_ms"], 60.0)
        self.assertEqual(initial["ms"][initial["best"]], 90.0)
        self.assertTrue(all(initial["decisions"].values()))
        charged = summary(blocks, N_CALLS * 1_000_000)
        self.assertEqual(charged["charged_ms"], 60.0)
        self.assertTrue(charged["decisions"]["mixed"])
        self.assertFalse(charged["decisions"]["budget"])
        self.assertFalse(charged["decisions"]["eight"])
        blocks.pop("burst-1")
        with self.assertRaises(ValueError):
            summary(blocks, 0)

    def test_reject_stale_results(self):
        plan, _ = read_plan()
        doc = json.loads((ROOT / "results.json").read_bytes())
        row = doc["runs"][0]["blocks"]["A"]["primary-1"]

        def check():
            check_block(
                row,
                "primary-1",
                110201,
                row["order"],
                row["refs"],
                plan["table"]["primary-1"],
                archived=True,
            )

        check()
        adaptive = row["trials"]["adaptive"]
        adaptive["choice"] = "adaptive"
        with self.assertRaises(ValueError):
            check()
        adaptive["choice"] = plan["table"]["primary-1"]
        adaptive["sides"][0]["ticks"] = "wrong"
        with self.assertRaises(ValueError):
            check()

    def test_all_panels_and_charges(self):
        data = audit()
        html = render(data)
        self.assertIn("Archived A/B run", html)
        self.assertEqual(html, (ROOT / "results.html").read_text())
        self.assertNotIn("Archived A/B run", render(dict(data, archived=False)))


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_full_outputs_for_every_assignment(self):
        _, route, opts = models()[0]
        batch = [panel(n, "rooms", 32, 124900 + n, set())[:3] for n in (33, 65)]
        x = tuple(e[0] for e in batch)
        refs = targets(batch)
        with runtime({}) as solve:
            for w in (1, 8):
                for k in FIXED:
                    tag, y = solve(k, x, w, route, opts["square_stay"])
                    self.assertEqual(tag, k)
                    self.assertTrue(correct(grade(y, batch), refs))
