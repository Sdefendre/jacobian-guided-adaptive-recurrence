"""Prospective scheduling, boundary checks and complete D2.5 audit."""

from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import json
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
    from scripts.d23.data import targets
    from scripts.d23.dispatch import Answer, Dispatcher
    from scripts.d23.evaluate import grade, correct
    from scripts.d24.router import Router, runtime
    from scripts.d25.design import (
        ROOT,
        SEEDS,
        POLICIES,
        COUNTS,
        decisions,
        schedule,
        threshold,
    )
    from scripts.d25.dispatch import dispatch
    from scripts.d25.measure import measure, check_trials
    from scripts.d25.report import audit, read_record, render, validate
    from scripts.d25.run import settle


@unittest.skipIf(torch is None, "requires NumPy and PyTorch")
class ReplicationTests(unittest.TestCase):
    def test_session_order_and_balanced_predecessors(self):
        for name, first, last in [("D", 110201, 110208), ("E", 110208, 110201)]:
            seq = list(schedule(name))
            self.assertEqual((seq[0][0], seq[-1][0]), (first, last))
            self.assertCountEqual(
                [(s, n) for s, n, _ in seq], [(s, n) for s in SEEDS for n in COUNTS]
            )
            for _, _, order in seq:
                for row in order:
                    self.assertCountEqual(row, POLICIES)
                for position in zip(*order, strict=True):
                    self.assertCountEqual(position, POLICIES)
                self.assertCountEqual(
                    [(a, b) for row in order for a, b in zip(row, row[1:])],
                    permutations(POLICIES, 2),
                )

    def test_exact_margin_and_separate_comparators(self):
        rows = {k: dict(wall_ns=[100] * 10) for k in POLICIES}
        rows["forward"]["wall_ns"] = [90] * 10
        rows["sequential"]["wall_ns"] = [99] * 10
        rows["forward8"]["wall_ns"] = [80] * 10
        rows["share8"]["wall_ns"] = [72] * 10
        tests = decisions(rows)["tests"]
        self.assertTrue(tests["primary"]["passed"])
        self.assertFalse(tests["strict"]["passed"])
        self.assertFalse(tests["overlap"]["passed"])
        self.assertTrue(tests["share"]["passed"])
        self.assertEqual(tests["share"]["best"], "forward8")
        rows["forward"]["wall_ns"] = [90, 91] * 5
        self.assertFalse(decisions(rows)["tests"]["primary"]["passed"])
        rows["cpu"]["wall_ns"].pop()
        with self.assertRaises(ValueError):
            decisions(rows)

    def test_threshold_requires_unbroken_success(self):
        groups = {
            n: [dict(tests={"primary": {"passed": True}}) for _ in range(16)]
            for n in COUNTS
        }
        self.assertEqual(threshold(groups), 128)
        groups[512][-1]["tests"]["primary"]["passed"] = False
        self.assertEqual(threshold(groups), 1024)
        groups[2048][0]["tests"]["primary"]["passed"] = False
        self.assertIsNone(threshold(groups))

    def test_settle_keeps_busy_samples_and_times_out(self):
        for values, count in (([40, 20, 20, 20], 4), ([50] * 19, 19)):
            with (
                patch("scripts.d25.run.monotonic", side_effect=[0, *range(0, 95, 5)]),
                patch("scripts.d25.run.sleep"),
                patch(
                    "scripts.d25.run.os.getloadavg",
                    side_effect=[(v, 0, 0) for v in values],
                ),
            ):
                trace = settle()
            self.assertEqual(len(trace), count)
            self.assertEqual([v for _, v in trace], values)

    def test_share8_uses_each_input_once_and_keeps_order(self):
        opts = dict(arm="stay", mix=1, temp=0.24)

        def cpu(x, route, **kw):
            return (
                x.astype(np.int32),
                x[:, 0, 0].astype(np.int32),
                np.ones((len(x), 4)),
                None,
            )

        def gpu(x, route, **kw):
            return (
                x.astype(np.int32),
                x[:, 0, 0].astype(np.int32),
                np.zeros(len(x), RESULT),
                0.001,
                None,
            )

        with ThreadPoolExecutor(8) as pool:
            router = Router(Dispatcher(cpu, {33: gpu}, {8: pool}), {})
            for n in COUNTS:
                inputs = tuple(
                    np.broadcast_to(
                        (np.arange(m) % 251).astype(np.uint8)[:, None, None], (m, d, d)
                    )
                    for m, d in ((n, 33), (128, 65))
                )
                a, b = dispatch(router, "share8", inputs, {}, opts)
                for x, r in zip(inputs, (a, b), strict=True):
                    np.testing.assert_array_equal(r.marks, x)
                    np.testing.assert_array_equal(r.ticks, x[:, 0, 0])
                self.assertTrue((a.stats[: n // 2] == 1).all())
                self.assertTrue((a.stats[n // 2 :] == 0).all())
                self.assertTrue((b.stats == 1).all())
                self.assertEqual((a.device, b.device), (0.001, 0))
            with self.assertRaises(ValueError):
                dispatch(router, "share8", (inputs[0][:37], inputs[1]), {}, opts)

    def test_share8_drains_cpu_jobs_after_metal_or_submission_error(self):
        inputs = tuple(np.ones((128, n, n), np.uint8) for n in (33, 65))
        opts = dict(arm="stay", mix=1, temp=0.24)

        for failure in ("metal", "submit"):
            with (
                self.subTest(failure=failure),
                ThreadPoolExecutor(8) as pool,
                ThreadPoolExecutor(1) as caller,
            ):
                started, release, cancelled = Event(), Event(), Event()
                jobs = []

                def cpu(*args, **kwargs):
                    started.set()
                    release.wait(10)
                    raise RuntimeError("sibling error")

                def reject(*args, **kwargs):
                    self.assertTrue(started.wait(5))
                    raise ArithmeticError(failure)

                submit = pool.submit

                def track(*args):
                    if failure == "submit" and len(jobs) == 10:
                        reject()
                    job = submit(*args)
                    jobs.append(job)
                    job.add_done_callback(
                        lambda f: cancelled.set() if f.cancelled() else None
                    )
                    return job

                router = Router(Dispatcher(cpu, {33: reject}, {8: pool}), {})
                with patch.object(pool, "submit", track):
                    request = caller.submit(
                        dispatch, router, "share8", inputs, {}, opts
                    )
                    try:
                        self.assertTrue(cancelled.wait(5))
                        self.assertEqual(len(jobs), 16 if failure == "metal" else 10)
                        with self.assertRaises(TimeoutError):
                            request.result(timeout=0.05)
                    finally:
                        release.set()
                    with self.assertRaisesRegex(ArithmeticError, failure):
                        request.result(timeout=5)
                    self.assertTrue(all(job.done() for job in jobs))
                self.assertEqual(pool.submit(int, "42").result(timeout=5), 42)

    @staticmethod
    def sample_call():
        x = np.ones((128, 5, 5), np.uint8)
        d = np.ones(128, np.int32)
        fit = (SEEDS[0], {}, {"square_stay": {}})
        stats = np.zeros((128, 4))
        stats[:, 0] = 8
        return [(x, x, d)] * 2, fit, Answer(x, 3 * d, stats)

    def test_records_and_checks_each_command(self):
        batch, fit, answer = self.sample_call()

        def solve(router, policy, xs, route, model):
            small = policy in ("metal", "forward", "forward8", "sequential", "share8")
            large = policy in ("metal", "reverse", "half", "half8")
            # Rounding the sum instead of each command would give 305 ns.
            return (
                answer._replace(device=101.4e-9 * small),
                answer._replace(device=203.4e-9 * large),
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.d25.measure.dispatch", solve),
            patch(
                "scripts.d25.measure.perf_counter_ns",
                side_effect=range(0, 200000, 1000),
            ),
        ):
            path = Path(tmp) / "block.json"
            measure(None, batch, fit, next(schedule("D"))[2], path)
            block = json.loads(path.read_bytes())
        rows = block["trials"]
        self.assertEqual(rows["metal"]["command_ns"], [[101, 203]] * 10)
        self.assertEqual(rows["metal"]["device_ns"], [304] * 10)
        self.assertEqual(rows["share8"]["command_ns"], [[101, 0]] * 10)
        self.assertEqual(rows["half"]["command_ns"], [[0, 203]] * 10)
        self.assertEqual(rows["cpu"]["command_ns"], [[0, 0]] * 10)
        for policy, pair in (
            ("metal", [304]),
            ("metal", [304, 0]),
            ("metal", [101, 204]),
            ("metal", [101.0, 203]),
            ("share8", [0, 101]),
            ("cpu", [-1, 1]),
        ):
            row = rows[policy]
            with (
                self.subTest(policy=policy, pair=pair),
                patch.dict(row, command_ns=[*row["command_ns"][:-1], pair]),
                self.assertRaisesRegex(ValueError, "per-command"),
            ):
                check_trials(rows, block["refs"])
        rows["metal"]["command_ns"].pop()
        with self.assertRaisesRegex(ValueError, "Missing per-command"):
            check_trials(rows, block["refs"])

    def test_reject_fractional_work_even_with_integer_total(self):
        batch, fit, answer = self.sample_call()
        answer.stats[:2, 0] = (7.5, 8.5)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.d25.measure.dispatch", return_value=(answer, answer)),
        ):
            path = Path(tmp) / "bad.json"
            with self.assertRaisesRegex(ValueError, "per-maze"):
                measure(None, batch, fit, [["cpu"]], path)
            self.assertEqual(json.loads(path.read_bytes())["failure"]["stage"], "grade")

    def test_failure_checkpoint_preserves_previous_call(self):
        batch, fit, answer = self.sample_call()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.json"
            with (
                patch(
                    "scripts.d25.measure.dispatch",
                    side_effect=[(answer, answer), ArithmeticError("broken device")],
                ),
                self.assertRaises(ArithmeticError),
            ):
                measure(None, batch, fit, [["cpu", "metal"]], path)
            doc = json.loads(path.read_bytes())
            self.assertEqual(doc["status"], "failed")
            self.assertEqual(len(doc["trials"]["cpu"]["wall_ns"]), 1)
            self.assertEqual(doc["trials"]["cpu"]["command_ns"], [[0, 0]])
            self.assertEqual(doc["failure"]["policy"], "metal")
            self.assertGreater(doc["failure"]["wall_ns"], 0)

    def test_reject_inconsistent_timing_or_device(self):
        b = json.loads((ROOT / "D.json").read_bytes())["blocks"][0]
        rows = b["trials"]
        self.assertEqual(check_trials(rows, b["refs"], archived=True), b["result"])
        with self.assertRaisesRegex(ValueError, "Missing per-command"):
            check_trials(rows, b["refs"])
        row = rows["share8"]
        for ns in (0, 100 * row["wall_ns"][0], True, 1.5):
            with (
                self.subTest(ns=ns),
                patch.dict(row, device_ns=[ns, *row["device_ns"][1:]]),
                self.assertRaises(ValueError),
            ):
                check_trials(rows, b["refs"], archived=True)
        side = row["sides"][0]
        for changes in (
            dict(gpu_cases=65),
            dict(gpu_cases=64.0),
            dict(gpu_columns=1),
            dict(gpu_columns=side["gpu_columns"] + 0.5),
            dict(columns=side["gpu_columns"] + 63),
            dict(columns=side["columns"] + 0.5),
            dict(metal=1),
            dict(columns=rows["cpu"]["sides"][0]["columns"] + side["gpu_columns"]),
            dict(
                gpu_columns=rows["metal"]["sides"][0]["columns"],
                columns=rows["metal"]["sides"][0]["columns"] + 64,
            ),
        ):
            with (
                self.subTest(changes=changes),
                patch.dict(side, changes),
                self.assertRaises(ValueError),
            ):
                check_trials(rows, b["refs"], archived=True)

    def test_only_original_files_can_use_aggregate_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "D.json"
            path.write_bytes((ROOT / "D.json").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "modified legacy"):
                read_record(folder, "D")
            doc = json.loads(path.read_bytes())
            doc["metadata"]["format_version"] = 2
            path.write_text(json.dumps(doc))
            doc, archived = read_record(folder, "D")
            self.assertFalse(archived)
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                validate("D", doc, (doc["panels"], None))

    def test_audit_both_sessions(self):
        data = audit()
        self.assertEqual(render(data), (ROOT / "results.html").read_text())
        for session in data["sessions"].values():
            self.assertEqual(session["calls"], 4000)
            self.assertEqual(session["predictions"], 3686400)


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_all_strategies_live(self):
        _, route, opts = models()[0]
        data = [panel(n, "rooms", 128, 125900 + n, set())[:3] for n in (33, 65)]
        xs = tuple(d[0] for d in data)
        with runtime({}) as router:
            for k in POLICIES:
                out = dispatch(router, k, xs, route, opts["square_stay"])
                self.assertTrue(correct(grade(out, data), targets(data)))
