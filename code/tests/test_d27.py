"""D2.7 assignment, paired timing and device parity checks."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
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
    from scripts.d27.islands import COUNTS, main_exclusions, sequence
    from scripts.d27.measure import assignments, check_trials, measure
    from scripts.d27.report import audit, render
    from scripts.d27.run import source_hash, verify_recording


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

    def test_failed_hybrids_cancel_and_drain_without_masking_the_cause(self):
        opts = dict(arm="stay", mix=1, temp=0.24)
        xs = np.ones((2048, 33, 33), np.uint8), np.ones((128, 65, 65), np.uint8)
        for policy, cause in zip(
            HYBRIDS,
            ("large submit", "small submit", "cpu", "selection", "metal"),
            strict=True,
        ):
            with (
                self.subTest(policy=policy, cause=cause),
                ThreadPoolExecutor(2) as pool,
                ThreadPoolExecutor(1) as caller,
            ):
                started, release, cancelled = Event(), Event(), Event()
                jobs = []
                submit = pool.submit

                def fail(*args):
                    self.assertTrue(started.wait(5))
                    raise ArithmeticError(cause)

                def cpu(x, out, i, j):
                    if cause == "cpu" and x is xs[1] and i == 0:
                        fail()
                    started.set()
                    release.wait(10)
                    raise RuntimeError("sibling failed")

                def track(*args):
                    if (cause, len(jobs)) in (
                        ("large submit", 5),
                        ("small submit", 10),
                    ):
                        fail()
                    job = submit(*args)
                    jobs.append(job)
                    job.add_done_callback(
                        lambda f: cancelled.set() if f.cancelled() else None
                    )
                    return job

                router = SimpleNamespace(base=SimpleNamespace(cpu=cpu, pools={8: pool}))
                with (
                    patch.object(pool, "submit", track),
                    patch("scripts.d27.dispatch.tile_solver", return_value=cpu),
                    patch(
                        "scripts.d27.dispatch.select",
                        fail if cause == "selection" else select,
                    ),
                    patch(
                        "scripts.d27.dispatch.metal_small",
                        fail if cause == "metal" else lambda *args: None,
                    ),
                ):
                    request = caller.submit(dispatch, router, policy, xs, {}, opts, 42)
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

    def test_follow_up_accepts_only_consistent_main_session_manifests(self):
        saved = {s: (ROOT / f"{s}.json").read_bytes() for s in SESSIONS}
        originals = {s: json.loads(raw) for s, raw in saved.items()}

        def generate(session, seen):
            doc = originals[session]
            return doc["panels"], doc["inputs"], {}, {}

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("scripts.d27.islands.generate_session", generate),
        ):
            folder = Path(tmp)
            for name, raw in saved.items():
                (folder / f"{name}.json").write_bytes(raw)
            main_exclusions(set(), folder)
            first = folder / "first.json"
            first.write_bytes(saved["first"] + b"\n")
            with self.assertRaisesRegex(ValueError, "Changed source"):
                main_exclusions(set(), folder)

            fresh = deepcopy(originals)
            for doc in fresh.values():
                doc["metadata"].update(source=source_hash(), format_version=2)
            first.write_text(json.dumps(fresh["first"]))
            with self.assertRaisesRegex(ValueError, "different scoring code"):
                main_exclusions(set(), folder)
            (folder / "second.json").write_text(json.dumps(fresh["second"]))
            main_exclusions(set(), folder)
            for field, value in (("inputs", {}), ("panels", {})):
                with patch.dict(fresh["first"], {field: value}):
                    first.write_text(json.dumps(fresh["first"]))
                    with self.assertRaises(ValueError):
                        main_exclusions(set(), folder)

    def test_legacy_timing_requires_an_exact_published_record(self):
        doc = json.loads((ROOT / "first.json").read_bytes())
        args = ("first", doc, doc["panels"], doc["inputs"])
        self.assertTrue(verify_recording(*args))
        doc["blocks"][0]["trials"]["metal"]["device_ns"][0] += 1
        with self.assertRaisesRegex(ValueError, "Changed source"):
            verify_recording(*args)
        doc["metadata"]["source"] = source_hash()
        with self.assertRaisesRegex(ValueError, "format version"):
            verify_recording(*args)

    @staticmethod
    def synthetic_block(path, *, fractional=False):
        xs = (np.ones((16, 33, 33), np.uint8), np.ones((4, 65, 65), np.uint8))
        batch = [(x, x, np.ones(len(x), np.int32)) for x in xs]
        draw = 127531
        groups = assignments(xs[0], draw)
        labels = np.zeros(len(xs[0]), int)

        def solve(router, k, inputs, route, model, seed):
            out = []
            for i, x in enumerate(inputs):
                stats = np.zeros((len(x), 4))
                stats[:, 0] = 8
                if fractional and k == "span8" and i == 0:
                    stats[0, 0] = 8.5
                gpu = k == "metal" or (i == 0 and k in HYBRIDS)
                seconds = (101.4e-9, 203.4e-9)[i] if gpu else 0
                out.append(Answer(x, np.full(len(x), 3), stats, seconds))
            return out, groups[k], 80 if k in HYBRIDS else 0

        with (
            patch("scripts.d27.measure.dispatch", solve),
            patch(
                "scripts.d27.measure.perf_counter_ns",
                side_effect=range(0, 128000, 1000),
            ),
        ):
            fit = (SEEDS[0], {}, {"square_stay": {}})
            measure(
                None, batch, fit, 512, next(schedule("first"))[2], draw, labels, path
            )
        block = json.loads(path.read_bytes())
        return block["trials"], block["refs"], groups, labels

    def test_per_side_command_times_and_synchronous_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.synthetic_block(Path(tmp) / "block.json")
        rows = args[0]
        self.assertEqual(rows["metal"]["command_ns"], [[101, 203]] * 8)
        self.assertEqual(rows["metal"]["device_ns"], [304] * 8)
        self.assertEqual(rows["span8"]["command_ns"], [[101, 0]] * 8)
        self.assertEqual(rows["queue8"]["command_ns"], [[0, 0]] * 8)
        for policy, changes in (
            ("metal", dict(command_ns=None)),
            ("metal", dict(command_ns=[[304, 0]] * 8)),
            ("metal", dict(command_ns=[[101.0, 203]] * 8)),
            ("metal", dict(device_ns=[305] * 8)),
            ("span8", dict(command_ns=[[0, 101]] * 8)),
            ("span8", dict(command_ns=[[100000, 0]] * 8, device_ns=[100000] * 8)),
            ("span8", dict(selection_ns=[900] * 8)),
            ("queue8", dict(command_ns=[[1, 0]] * 8, device_ns=[1] * 8)),
        ):
            with (
                self.subTest(policy=policy, changes=changes),
                patch.dict(rows[policy], changes),
                self.assertRaises(ValueError),
            ):
                check_trials(*args)

    def test_fractional_work_fails_before_conversion_and_is_checkpointed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "block.json"
            with self.assertRaisesRegex(ValueError, "per-maze"):
                self.synthetic_block(path, fractional=True)
            doc = json.loads(path.read_bytes())
            self.assertEqual(doc["status"], "failed")
            self.assertEqual(doc["failure"]["policy"], "span8")
            self.assertEqual(doc["failure"]["stage"], "grade")
            self.assertEqual(doc["trials"]["span8"]["command_ns"], [[101, 0]])

    def test_tampered_work_and_order(self):
        # All nonzero counts tie. Recreate the panel for Span8’s wall scores.
        doc = json.loads((ROOT / "first.json").read_bytes())
        b = next(b for b in doc["blocks"] if b["rooms"] == 2048)
        x = panel(33, "rooms", 2048, 127061, set())[0]
        x = x[np.random.default_rng(127064).permutation(len(x))]
        labels = np.ones(len(x), int)
        groups = assignments(x, b["draw"])
        trials = b["trials"]
        args = (trials, b["refs"], groups, labels)
        self.assertEqual(check_trials(*args, archived=True), b["result"])
        with self.assertRaisesRegex(ValueError, "Missing per-command"):
            check_trials(*args)
        with (
            patch.dict(
                trials["span8"], device_ns=[100 * t for t in trials["span8"]["wall_ns"]]
            ),
            self.assertRaises(ValueError),
        ):
            check_trials(*args, archived=True)
        side = trials["span8"]["sides"][0]
        for field in ("gpu_cases", "gpu_columns", "columns", "metal"):
            with (
                patch.dict(side, {field: float(side[field])}),
                self.assertRaises(ValueError),
            ):
                check_trials(*args, archived=True)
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
                check_trials(trials, b["refs"], groups, labels, archived=True)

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
