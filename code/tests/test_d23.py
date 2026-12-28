"""Exercise dispatch, live kernels, repeated timing design and saved evidence."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from itertools import permutations
import shutil
import sys
from threading import Barrier
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d22.data import panel
    from scripts.d22.metal import RESULT
    from scripts.d22.models import models
    from scripts.d23.data import ROOT, SHAPES, request, targets
    from scripts.d23.dispatch import Dispatcher, POLICIES, runtime
    from scripts.d23.evaluate import decisions, orders, schedule, grade, correct
    from scripts.d23.report import audit, render
    from scripts.d23.validation import verify_block
    from scripts.d23.repeat import original, verify_repeat


def inputs():
    return tuple(
        np.full((16, n, n), 1, np.uint8) * np.arange(16, dtype=np.uint8)[:, None, None]
        for n in (33, 65)
    )


def fake_cpu(x, route, **kwargs):
    return x.astype(np.int32), x[:, 0, 0].astype(np.int32), np.ones((len(x), 4)), None


def fake_gpu(x, route, **kwargs):
    m, t, _, _ = fake_cpu(x, route)
    return m, t, np.zeros(len(x), RESULT), 0.01, None


@unittest.skipIf(torch is None, "requires PyTorch and NumPy")
class HybridTests(unittest.TestCase):
    def setUp(self):
        self.opts = dict(arm="stay", mix=1.0, temp=0.24)

    def test_balanced_order(self):
        blocks = list(schedule())
        self.assertEqual(len(blocks), 80)
        self.assertEqual(len(set(blocks)), 80)
        for i in range(8):
            a = orders(i, "B", "primary")
            for col in zip(*a):
                self.assertCountEqual(col, POLICIES)
            self.assertCountEqual(
                [(u, v) for row in a for u, v in zip(row, row[1:])],
                permutations(POLICIES, 2),
            )
        for shape in SHAPES:
            for j in range(8):
                column = [r[j] for i in range(8) for r in orders(i, "A", shape)]
                self.assertCountEqual(column, list(POLICIES) * (len(column) // 8))

    def test_same_cases_different_order(self):
        ids = np.arange(512)
        batches = {n: (ids, ids, ids) for n in (33, 65)}
        a = request(batches, "primary")
        b = request(batches, "grouped")
        for n, first, second in zip((512, 128), a, b):
            np.testing.assert_array_equal(first[0], np.arange(n))
            np.testing.assert_array_equal(
                second[0], np.arange(n).reshape(-1, 4).T.ravel()
            )
            self.assertCountEqual(first[0], second[0])

    def test_policies_preserve_rows_and_device_assignment(self):
        x = inputs()
        with ExitStack() as stack:
            pools = {w: stack.enter_context(ThreadPoolExecutor(w)) for w in (2, 8)}
            solve = Dispatcher(fake_cpu, {33: fake_gpu, 65: fake_gpu}, pools)
            for k in POLICIES:
                z = solve(k, x, {}, self.opts)
                for v, y in zip(z, x):
                    np.testing.assert_array_equal(v.marks, y)
                    np.testing.assert_array_equal(v.ticks, np.arange(16))
                self.assertEqual(
                    z[0].device > 0, k in ("gpu", "split", "overlap", "overlap8")
                )
                self.assertEqual(z[1].device > 0, k == "gpu")
            with self.assertRaises(ValueError):
                solve("cpu8", (x[0][1:], x[1]), {}, self.opts)
            with self.assertRaises(ValueError):
                solve("gpu", x[::-1], {}, self.opts)
            with self.assertRaises(ValueError):
                solve("split", x, {}, dict(self.opts, arm="jgar"))

    def test_overlap_is_concurrent_and_propagates_errors(self):
        barrier = Barrier(2, timeout=5)

        def cpu(*args, **kwargs):
            barrier.wait()
            raise ArithmeticError("CPU failed")

        def gpu(*args, **kwargs):
            barrier.wait()
            return fake_gpu(*args, **kwargs)

        with ThreadPoolExecutor(2) as pool:
            solve = Dispatcher(cpu, {33: gpu}, {2: pool})
            with self.assertRaisesRegex(ArithmeticError, "CPU failed"):
                solve("overlap", inputs(), {}, self.opts)

    def test_require_fastest_baseline_and_correctness(self):
        ms = dict.fromkeys(POLICIES, 10.0)
        ms.update(split=9.0, overlap=8.0, overlap8=4.5, cpu8=5.0)
        self.assertTrue(all(decisions(ms, True).values()))
        ms["cpu8"] = 4.99
        self.assertFalse(decisions(ms, True)["gpu_contribution"])
        ms["gpu"] = 9.99
        self.assertFalse(decisions(ms, True)["split"])
        self.assertFalse(any(decisions(ms, False).values()))

    def test_reject_incomplete_and_stale_records(self):
        block = json.loads((ROOT / "results.json").read_bytes())["results"][0]

        def check():
            verify_block(block, 110201, 0, "A", "primary", block["refs"])

        check()
        side = block["trials"]["split"]["sides"][1]
        side["timely"] -= 1
        with self.assertRaises(ValueError):
            check()
        side["timely"] += 1
        block["trials"]["pair"]["wall_ns"].pop()
        with self.assertRaises(ValueError):
            check()

    def test_regenerate_and_check_all_saved_results(self):
        data = audit()
        self.assertEqual(render(data), (ROOT / "results.html").read_text())

    def test_reversed_retest_is_paired(self):
        base = original()
        doc = json.loads((ROOT / "repeat.json").read_bytes())
        verify_repeat(doc, base)
        doc["results"].reverse()
        with self.assertRaises(ValueError):
            verify_repeat(doc, base)


@unittest.skipUnless(
    torch is not None and sys.platform == "darwin" and shutil.which("clang++"),
    "requires Apple Metal, clang++, NumPy and PyTorch",
)
class NativeTests(unittest.TestCase):
    def test_real_concurrent_solver(self):
        _, route, opts = models()[0]
        batch = [panel(n, "slalom", 16, 123010 + n, set())[:3] for n in (33, 65)]
        x = tuple(r[0] for r in batch)
        refs = targets(batch)
        with runtime(16) as solve:
            for policy in POLICIES:
                result = solve(policy, x, route, opts["square_stay"])
                self.assertTrue(correct(grade(result, batch), refs))
            result[0].ticks[0] += 1
            self.assertFalse(correct(grade(result, batch), refs))
