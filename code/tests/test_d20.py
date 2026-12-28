"""Check the sparse kernel against dense transport and the paper's autograd probes."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from jgar.probes import directional_contraction_jvp, residual_jacobian_jvp
    from scripts.d17.data import training
    from scripts.d20 import adjacent, report
    from scripts.d20.engine import Engine, ARMS
    from scripts.d20.adjacent import intervention
    from scripts.d20.evaluate import EXPECTED, decision, totals, verify
    from scripts.d20.fit import ROOT, fit, parents, rewards
    from scripts.d20.report import study, STUDIES


def dense(x, r, temp):
    """Build a full transition matrix directly from the previous grid each tick."""
    size = x.shape[0]
    q = {tuple(np.argwhere(x == 3)[0]): 0}
    h = torch.tensor((x == 2).reshape(1, -1), dtype=torch.float64)
    prev = 0.0
    records = []
    marks = h.clone().long()
    eye = torch.eye(x.size, dtype=torch.float64)

    def neighbors(u):
        for d, (a, b) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            v = u[0] + a, u[1] + b
            if x[v]:
                yield d, v

    def index(u):
        return size * u[0] + u[1]

    for tick in range(2, 21):
        p = eye.clone()
        for u, i in q.items():
            ids = [index(u)]
            scores = [0.0]
            for d, v in neighbors(u):
                if v in q:
                    ids.append(index(v))
                    scores.append(r["scores"][i][q[v]] + r["bearing"][d])
            p[index(u), ids] = (torch.tensor(scores, dtype=h.dtype) / temp).softmax(0)

        def step(mass):
            return mass @ p

        y = step(h)
        delta = y - h
        jf = directional_contraction_jvp(step, h, delta)
        jg, _ = residual_jacobian_jvp(step, h, delta)
        look = (step(y) - y).norm() / delta.norm().clamp_min(1e-6)
        records.append(
            [
                float(y.norm() - 1),
                float(delta.norm()),
                prev,
                jf.item(),
                jg.item(),
                float(look),
                float(1 - y @ p.diagonal()),
            ]
        )
        prev = float(delta.norm())
        h = y
        marks[(marks == 0) & (h > 0.5)] = tick
        old = q.copy()
        for u in zip(*np.nonzero(x)):
            if u not in old:
                prior = {old[v] for _, v in neighbors(u) if v in old}
                if prior:
                    assert len(prior) == 1
                    q[u] = r["write"][prior.pop()]
    return marks.numpy().reshape(x.shape), np.array(records)


@unittest.skipUnless(
    torch is not None and shutil.which("c++"), "Requires PyTorch, NumPy and C++"
)
class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.engine = Engine(folder.name)
        cls.routes = [r["route"] for r in parents()]
        cls.rows = training(77600, set(), 4)

    def test_against_autograd(self):
        x = self.rows[:, 0].reshape(-1, 11, 11)
        for i, r in enumerate(self.routes):
            for temp in (0.08, 0.20, 0.85):
                marks, _, stats, trace = self.engine(x[i : i + 1], r, temp=temp)
                ref, features = dense(x[i], r, temp)
                np.testing.assert_array_equal(marks[0], ref)
                np.testing.assert_allclose(trace[0], features, rtol=2e-6, atol=2e-8)
                self.assertLess(stats[0, 3], 1e-12)

    def test_online_gates_and_rewards(self):
        x = self.rows[:, 0].reshape(-1, 11, 11)
        r = self.routes[0]
        m, _, _, log = self.engine(x, r, temp=0.2)
        c = rewards(m, self.rows[:, 1]).numpy()
        for j, t in enumerate(range(2, 21)):
            mask = (m > 0) & (m <= t)
            np.testing.assert_array_equal(
                c[:, j], (mask.reshape(len(m), -1) == self.rows[:, 1]).all(1)
            )
        for name, k in zip(ARMS, (3, None, None, 4, 5, 6)):
            probe = (
                log[:, :, k]
                if k
                else (
                    log[:, :, 1] ** 2 if name == "residual_only" else np.zeros_like(c)
                )
            )
            z = log[:, :, 1] - probe - 0.3
            expected = np.where((z > 0).any(1), (z > 0).argmax(1) + 2, 0)
            got, ticks, stats, _ = self.engine(
                x, r, temp=0.2, arm=name, weights=[0, 1, 0, -1, -0.3]
            )
            np.testing.assert_array_equal(ticks[ticks <= 20], expected[ticks <= 20])
            for i, t in enumerate(ticks):
                if t > 20:
                    self.assertEqual(expected[i], 0)
                elif t:
                    np.testing.assert_array_equal(got[i], np.where(m[i] <= t, m[i], 0))
            if name in ("residual_only", "random_probe", "stay"):
                self.assertEqual(stats[:, 1].sum(), 0)

    def test_training_counts_a_delayed_first_correct_mask_as_late(self):
        # Both deadlines are tick 3. The eastward move transfers just 41%
        # of the mass then, whereas the westward move clears the threshold.
        x = np.zeros((2, 11, 11), dtype=np.uint8)
        x[0, 2, 1:3] = [2, 3]
        x[1, 2, 1:3] = [3, 2]
        route = dict(
            source=3,
            write=[1, 2, 0],
            scores=[[-2.0] * 3, [-0.03, -2.0, -2.0], [-2.0] * 3],
            bearing=[0.0, 0.0, 0.6, 0.0],
        )
        rows = np.stack([x, x >= 2], axis=1).reshape(2, 2, -1)
        run = fit(self.engine, rows, dict(route=route, seed=101901), 110201)
        gate = run["arms"]["jgar"]
        marks, ticks, _, _ = self.engine(x, route, arm="jgar", weights=gate["weights"])
        np.testing.assert_array_equal(marks[x == 3], [4, 3])
        np.testing.assert_array_equal(ticks, [4, 3])
        self.assertEqual(gate["exact"], 2)
        self.assertEqual(gate["earliest"], 1)

    def test_invalid_inputs_and_timeout(self):
        x = self.rows[:1, 0].reshape(-1, 11, 11).copy()
        r = self.routes[0]
        _, ticks, _, _ = self.engine(x, r, arm="jgar", weights=[0] * 5)
        self.assertEqual(ticks[0], 0)
        x[0, 0, 0] = 1
        with self.assertRaises(ValueError):
            self.engine(x, r)
        with self.assertRaises(ValueError):
            self.engine(x, r, arm="stay", weights=[1] * 4)

    def test_intervention_preserves_layout_start_and_tied_class(self):
        before = np.tile(self.rows, (500, 1, 1))
        after = intervention(before, 123)
        np.testing.assert_array_equal(before[:, 0] > 0, after[:, 0] > 0)
        np.testing.assert_array_equal(before[:, 0] == 2, after[:, 0] == 2)
        np.testing.assert_array_equal(before[2000:], after[2000:])
        changed = (before != after).any((1, 2))
        self.assertEqual(int(changed.sum()), 250)
        for x, y in after[changed]:
            grid = x.reshape(11, 11)
            a, b = (np.argwhere(grid == v)[0] for v in (2, 3))
            self.assertEqual(abs(a - b).sum(), 1)
            np.testing.assert_array_equal(y, x >= 2)

    def test_causal_motion_window_changes_only_history(self):
        x = self.rows[:, 0].reshape(-1, 11, 11)
        r = self.routes[0]
        _, _, _, base = self.engine(x, r)
        _, _, _, alternate = self.engine(x, r, window=True)
        expected = base.copy()
        expected[:, :, 2] = np.maximum(base[:, :, 1], base[:, :, 2])
        np.testing.assert_array_equal(alternate, expected)
        # A gate reading only the history channel fires on movement onset
        # in the windowed run, one step later with the original lag.
        opts = dict(arm="residual_only", weights=[0, 0, 1, 0, -0.5])
        _, t, _, _ = self.engine(x, r, **opts)
        _, s, _, _ = self.engine(x, r, window=True, **opts)
        np.testing.assert_array_equal(s, 2 + (base[:, :, 1] > 0.5).argmax(1))
        np.testing.assert_array_equal(t, s + 1)

    def test_distinguish_timing_from_unique_efficiency(self):
        fit = {"arms": {"jgar": {"earliest": 4000}}}
        a = {
            arm: dict(earliest=864 if arm in ("jgar", "stay") else 0, seconds=1.0)
            for arm in ARMS
        }
        self.assertEqual(
            decision(fit, a), dict(transfer=True, timing=True, efficiency=False)
        )
        a["jgar"]["seconds"] = 0.89
        self.assertTrue(decision(fit, a)["efficiency"])
        a["residual_only"]["earliest"] = 778
        self.assertFalse(decision(fit, a)["timing"])
        a["jgar"]["earliest"] = 863
        self.assertFalse(any(decision(fit, a).values()))
        with self.assertRaises(ValueError):
            totals({}, "main")

    def test_frozen_gate_history_must_match_evaluator(self):
        for prefix in STUDIES:
            raw = (ROOT / f"{prefix}fits.json").read_bytes()
            window = prefix == "window-"
            self.assertEqual(len(verify(raw, window=window)), 8)
            with self.assertRaisesRegex(ValueError, "Gate feature mismatch"):
                verify(raw, window=not window)

    def test_follow_up_scores_the_original_and_window_gates_on_one_move(self):
        # Keep the real frozen weights, scoring loop, and native transport.
        # Only replace the panel generator with two one-move routes.
        def pair(goal):
            grid = np.zeros((1, 5, 5), dtype=np.uint8)
            grid[0, 2, 1:4] = [1, 2, 1]
            grid[0, 2, goal] = 3
            return grid, grid >= 2, np.ones(1, dtype=np.int32)

        args = SimpleNamespace(fits=ROOT / "window-fits.json", window=True)
        original = verify((ROOT / "fits.json").read_bytes())
        samples = {}, {"5_dfs": pair(1)}, {"5_dfs": pair(3)}
        with (
            patch.dict(EXPECTED, {"5_dfs": 1}, clear=True),
            patch.object(adjacent, "samples", return_value=samples),
        ):
            result = adjacent.evaluate(args, original, self.engine)
        for run in result["runs"]:
            for mode, tick in (
                ("original", 4),
                ("original_adjacent", 4),
                ("main", 3),
                ("adjacent", 3),
                ("warm", 3),
            ):
                with self.subTest(seed=run["seed"], mode=mode):
                    scores = run[mode + "_totals"]["jgar"]
                    self.assertEqual(scores["exact"], 1)
                    self.assertEqual(scores["rounds"], tick)
                    self.assertEqual(scores["earliest"], int(tick == 3))
            self.assertTrue(run["delay_reproduced"])

    def test_report_checks_both_baseline_references(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(report, "ROOT", Path(folder)),
        ):
            shutil.copy(ROOT / "fits.json", folder)
            for source in ("fits", "transfer"):
                with self.subTest(source=source):
                    fits = json.loads((ROOT / "window-fits.json").read_bytes())
                    record = json.loads((ROOT / "window-transfer.json").read_bytes())
                    stale = fits if source == "fits" else record
                    stale["original_sha256"] = "0" * 64
                    raw = json.dumps(fits).encode()
                    record["fits_sha256"] = hashlib.sha256(raw).hexdigest()
                    (report.ROOT / "window-fits.json").write_bytes(raw)
                    (report.ROOT / "window-transfer.json").write_text(
                        json.dumps(record)
                    )
                    with self.assertRaises(ValueError):
                        study("window-")

    def test_report_requires_panel_metadata_and_consistent_delay_evidence(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(report, "ROOT", Path(folder)),
        ):
            for name in ("fits.json", "adjacent-fits.json"):
                shutil.copy(ROOT / name, folder)
            raw = (ROOT / "adjacent-transfer.json").read_bytes()
            for defect in (
                "missing",
                "lengths",
                "digest",
                "adjacent_digest",
                "flag",
                "ticks",
                "ticks_and_flag",
            ):
                with self.subTest(defect=defect):
                    record = json.loads(raw)
                    panel = record["panels"]["21_dfs"]
                    run = record["runs"][0]
                    if defect == "missing":
                        del record["panels"]["21_dfs"]
                    elif defect == "lengths":
                        panel["lengths"].pop()
                    elif defect == "flag":
                        run["delay_reproduced"] = False
                    elif defect in ("ticks", "ticks_and_flag"):
                        run["original_adjacent"]["21_dfs"]["jgar"]["tick_digest"] = (
                            "0" * 64
                        )
                        if defect == "ticks_and_flag":
                            run["delay_reproduced"] = False
                    else:
                        del panel[defect]
                    (report.ROOT / "adjacent-transfer.json").write_text(
                        json.dumps(record)
                    )
                    with self.assertRaises(ValueError):
                        study("adjacent-")

    def test_report_keeps_a_genuine_failure_to_reproduce_visible(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(report, "ROOT", Path(folder)),
        ):
            for name in ("fits.json", "window-fits.json"):
                shutil.copy(ROOT / name, folder)
            record = json.loads((ROOT / "window-transfer.json").read_bytes())
            run = record["runs"][0]
            # An on-time baseline would invalidate the claimed one-tick delay.
            run["original_adjacent"] = run["adjacent"]
            run["original_adjacent_totals"] = run["adjacent_totals"]
            run["delay_reproduced"] = False
            (report.ROOT / "window-transfer.json").write_text(json.dumps(record))
            with self.assertWarnsRegex(UserWarning, "did not reproduce"):
                rows = study("window-")
            self.assertEqual(rows[0]["original_adjacent"][0][:3], [864, 864, 864])

    def test_published_scores_and_decisions(self):
        first, added, window = (study(k) for k in STUDIES)
        for a, b, c in zip(first, added, window, strict=True):
            self.assertEqual(a["main"][0][:3], [864, 864, 860])
            self.assertEqual(b["adjacent"][0][:3], [864, 864, 0])
            self.assertEqual(c["original_adjacent"][0][:3], [864, 864, 0])
            self.assertEqual(c["adjacent"][0][:3], [864, 864, 864])
            self.assertEqual(c["main"][0][:3], [864, 864, 864])
            for i in (1, 2):
                self.assertEqual(c["main"][i][:3], [864, 864, 0])
            for i in (3, 4, 5):
                self.assertEqual(c["main"][i][:4], c["main"][0][:4])
