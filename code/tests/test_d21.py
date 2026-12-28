"""Check D2.1 against an independent dense reference with PyTorch JVPs."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import numpy as np
except ImportError:
    torch = None
else:
    from jgar.probes import directional_contraction_jvp, residual_jacobian_jvp
    from scripts.d16.data import digest, distances
    from scripts.d17.data import training
    from scripts.d18.data import panel
    from scripts.d20.fit import parents
    from scripts.d21 import evaluate, repeat, report
    from scripts.d21.engine import Engine, MIX
    from scripts.d21.certificate import route_bounds, feature_bounds
    from scripts.d21.evaluate import strip, verify
    from scripts.d21.fit import ROOT, training_scores
    from scripts.d21.report import render


def dense(grid, r, mix, temp):
    # Build the old symbol field directly from distances, independent of the queue.
    goal = tuple(np.argwhere(grid == 3)[0])
    dist = distances(grid.tolist(), goal)
    symbols = [0]
    for _ in range(max(dist.values())):
        symbols.append(r["write"][symbols[-1]])
    h = torch.tensor(grid == 2, dtype=torch.float64).reshape(1, -1)
    marks = h.long()
    hist = []
    prev = 0.0
    for t in range(2, 21):
        p = torch.eye(grid.size, dtype=h.dtype)
        for (i, j), d in dist.items():
            if d > t - 2:
                continue
            a = i * grid.shape[1] + j
            cells = [a]
            scores = [0.0]
            for k, v in enumerate(((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))):
                if dist.get(v, t) > t - 2:
                    continue
                cells.append(v[0] * grid.shape[1] + v[1])
                scores.append(
                    r["scores"][symbols[d]][symbols[dist[v]]] + r["bearing"][k]
                )
            p[a, cells] = (torch.tensor(scores, dtype=h.dtype) / temp).softmax(0)

        def step(mass):
            z = mass @ p
            return (1 - mix) * z + mix * z.square() / z.square().sum()

        y = step(h)
        delta = y - h
        jf = directional_contraction_jvp(step, h, delta)
        jg, _ = residual_jacobian_jvp(step, h, delta)
        look = (step(y) - y).norm() / delta.norm().clamp_min(1e-6)
        move = 1 - y @ p.diagonal()
        hist.append(
            [
                float(y.norm() - 1),
                float(delta.norm()),
                max(prev, float(delta.norm())),
                jf.item(),
                jg.item(),
                look.item(),
                move.item(),
            ]
        )
        marks[(marks == 0) & (y > 0.5)] = t
        h = y
        prev = float(delta.norm())
    return np.array(hist), marks.numpy().reshape(grid.shape)


@unittest.skipUnless(
    torch is not None and shutil.which("c++"),
    "Requires NumPy, Torch and a C++17 compiler",
)
class NonlinearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.engine = Engine(folder.name)
        cls.routes = [r["route"] for r in parents()]
        cls.grid = training(71002, set(), 4)[:, 0].reshape(-1, 11, 11)

    def test_dense_reference(self):
        for i, r in enumerate(self.routes):
            x = self.grid[i : i + 1]
            for mix in MIX.values():
                temp = 0.24 if i % 2 else 0.65
                trace, marks = dense(x[0], r, mix, temp)
                m, _, stats, log = self.engine(x, r, mix, temp=temp)
                np.testing.assert_allclose(log[0], trace, atol=3e-8, rtol=2e-6)
                np.testing.assert_array_equal(m[0], marks)
                self.assertLess(stats[0, 3], 1e-12)
                if not mix:
                    np.testing.assert_allclose(log[:, :, 3], log[:, :, 5], atol=2e-9)

    def test_isolated_deadlines(self):
        r = self.routes[0]
        marks, _, _, trace = self.engine(self.grid, r, 0.85)
        ds = np.arange(4, 20, 2)
        got, ticks, _, _ = self.engine(self.grid, r, 0.85, arm="deadline", deadlines=ds)
        np.testing.assert_array_equal(ticks, ds)
        np.testing.assert_array_equal(
            got, np.where(marks <= ds[:, None, None], marks, 0)
        )
        _, ticks, _, _ = self.engine(self.grid, r, 0.85, arm="fixed")
        expected = (trace[:, :, 1] > 0.5) & (trace[:, :, 6] < 0.5)
        self.assertTrue(expected.any(1).all())
        np.testing.assert_array_equal(ticks, expected.argmax(1) + 2)
        with self.assertRaises(ValueError):
            self.engine(self.grid, r, 0.85, arm="fixed", deadlines=ds)
        with self.assertRaises(ValueError):
            self.engine(self.grid, r, 0.85, arm="deadline", deadlines=ds + 0.5)

    def test_narrow_diagnostic_deadlines(self):
        d = np.array([127, 128, 144], dtype=np.uint8)
        x = np.zeros((3, 3, 147), dtype=np.uint8)
        x[:, 1, 1:-1] = 1
        x[:, 1, 1] = 2
        y = np.zeros_like(x)
        for i, moves in enumerate(d.tolist()):
            x[i, 1, moves + 1] = 3
            y[i, 1, 1 : moves + 2] = 1
        row = evaluate.score(
            self.engine, (x, y, d), self.routes[0], {"mix": 1}, "deadline", 0.24, 0
        )
        self.assertEqual(row["earliest"], 3)
        self.assertEqual(row["tick_digest"], digest(np.array([255, 257, 289], "<i4")))

    def test_cached_distances_for_native_and_nonlinear_scoring(self):
        x, y, d = panel(121201, set(), "dfs", 64, 21)
        self.assertEqual(int(d.max()), 144)
        meta = json.loads((ROOT / "transfer.json").read_bytes())["panels"]
        models = verify((ROOT / "fits.json").read_bytes())[0]["models"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(repeat.EXPECTED, {"21_dfs": 64}, clear=True),
        ):
            cache = Path(tmp)
            native = repeat.Native(cache)
            for dtype in (np.int32, np.uint8):
                np.savez(cache / "21_dfs.npz", x=x, y=y, d=d.astype(dtype))
                batch = repeat.test_set(cache, meta)["21_dfs"]
                linear = repeat.linear.score(
                    native,
                    batch,
                    self.routes[0],
                    models["linear"],
                    "stay",
                    0.24,
                    0,
                    window=True,
                )
                full = evaluate.score(
                    self.engine,
                    batch,
                    self.routes[0],
                    models["square"],
                    "stay",
                    0.24,
                    0,
                )
                for row in (linear, full):
                    self.assertEqual(
                        (row["exact"], row["earliest"], row["late"]), (64, 64, 0)
                    )
                    self.assertEqual(
                        row["tick_digest"], digest((2 * d + 1).astype("<i4"))
                    )
            for bad in (
                d.astype(float),
                d[:, None],
                d[:-1],
                d * 0,
                d + 361,
                np.full(64, 2**63, dtype=np.uint64),
            ):
                with self.subTest(dtype=bad.dtype, shape=bad.shape):
                    np.savez(cache / "21_dfs.npz", x=x, y=y, d=bad)
                    with self.assertRaisesRegex(ValueError, "distances"):
                        repeat.test_set(cache, meta)

    def test_online_features(self):
        r = self.routes[3]
        for mix in MIX.values():
            _, _, _, trace = self.engine(self.grid, r, mix, temp=0.5)
            for name, j in [
                ("jgar", 3),
                ("residual_jvp", 4),
                ("lookahead", 5),
                ("stay", 6),
            ]:
                expected = trace[:, :, 1] + trace[:, :, j] > 0.65
                _, ticks, stats, _ = self.engine(
                    self.grid, r, mix, arm=name, weights=[0, 1, 0, 1, -0.65], temp=0.5
                )
                self.assertTrue(expected.any(1).all())
                np.testing.assert_array_equal(ticks, expected.argmax(1) + 2)
                self.assertEqual(bool(stats[:, 1].sum()), name != "stay")

    def test_strip_separation_and_invalid_bound(self):
        x, y, d = strip()
        for r in self.routes:
            for mix in MIX.values():
                m, t, _, _ = self.engine(x, r, mix, arm="deadline", deadlines=2 * d + 1)
                self.assertEqual(t.item(), 4099)
                self.assertEqual(bool(m[0, -2, 2]), mix > 0)
                self.assertEqual(np.array_equal(m > 0, y), mix > 0)
        with self.assertRaises(ValueError):
            route_bounds(dict(self.routes[0], bearing=[0] * 4))
        with self.assertRaises(ValueError):
            feature_bounds(0)

    def test_records_and_probes(self):
        raw = (ROOT / "fits.json").read_bytes()
        fits = verify(raw)
        for f in fits:
            self.assertLess(f["models"]["linear"]["max_feature_gap"], 1e-8)
            self.assertGreater(f["models"]["skip"]["max_feature_gap"], 0.5)
        bad = json.loads(raw)
        bad["runs"][0]["models"]["skip"]["mix"] = 1
        with self.assertRaises(ValueError):
            verify(json.dumps(bad))
        self.assertEqual(render(), (ROOT / "results.html").read_text())

    def test_late_first_correct_mask(self):
        scores = torch.tensor([[-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]])
        target = torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
        self.assertEqual(training_scores(scores, target, torch.tensor([3, 3])), (2, 1))

    def test_certified_gates_on_all_three_by_three_interiors(self):
        # All ordered, connected endpoint pairs. Disconnected unused cells
        # are allowed. Construct labels by descending distances from the goal.
        xs, ys, ts = [], [], []
        for layout in range(512):
            floor = np.array([(layout >> i) & 1 for i in range(9)], np.uint8)
            grid = np.pad(floor.reshape(3, 3), 1)
            for goal in zip(*np.nonzero(grid)):
                dist = distances(grid.tolist(), goal)
                for start, d in dist.items():
                    if d == 0:
                        continue
                    x = grid.copy()
                    x[start], x[goal] = 2, 3
                    y = np.zeros_like(x)
                    y[goal] = 1
                    i, j = start
                    while (i, j) != goal:
                        y[i, j] = 1
                        i, j = next(
                            v
                            for v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                            if dist.get(v) == dist[i, j] - 1
                        )
                    xs.append(x)
                    ys.append(y)
                    ts.append(2 * d + 1)
        x, y, t = np.stack(xs), np.stack(ys), np.array(ts)
        self.assertEqual(len(x), 6792)
        fits = verify((ROOT / "fits.json").read_bytes())
        for r, f in zip(self.routes, fits, strict=True):
            for name in ("skip", "square"):
                model = f["models"][name]
                methods = ["fixed", "stay", "lookahead"]
                if name == "skip":
                    methods.append("jgar")
                for a in methods:
                    w = None if a == "fixed" else model["arms"][a]["weights"]
                    m, ticks, _, _ = self.engine(x, r, model["mix"], arm=a, weights=w)
                    np.testing.assert_array_equal(m > 0, y)
                    np.testing.assert_array_equal(ticks, t)


@unittest.skipUnless(torch is not None, "Requires NumPy and Torch")
class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fits = verify((ROOT / "fits.json").read_bytes())
        cls.scores = json.loads((ROOT / "transfer.json").read_bytes())
        cls.retest = json.loads((ROOT / "repeat.json").read_bytes())

    def check_rejected(self):
        with self.assertRaises(ValueError):
            report.checked_rows(self.fits, self.scores, self.retest)

    def test_frozen_adjacent_goal_overlap(self):
        # Only originally adjacent goals can be sampled again.
        unchanged = {}
        for j, (k, n) in enumerate(evaluate.EXPECTED.items()):
            info = self.scores["panels"][k]
            if 1 not in info["lengths"]:
                continue
            side, kind = k.split("_")
            x, y, _ = panel(121201 + j, set(), kind, n, int(side))
            self.assertEqual(digest(np.stack([x, y], 1)), info["digest"])
            pairs, indices = evaluate.adjacent_pairs(
                x, np.random.default_rng(122201 + j)
            )
            self.assertEqual(digest(pairs), info["adjacent_digest"])
            if indices:
                unchanged[k] = indices
            if k == "21_dfs":
                # The first repeated goal has an alternative. The other is forced.
                for i, degree in [(2, 2), (42, 1)]:
                    a, b = np.argwhere(x[i] == 2)[0]
                    neighbors = x[i, [a - 1, a + 1, a, a], [b, b, b - 1, b + 1]]
                    self.assertEqual(np.count_nonzero(neighbors), degree)
        self.assertEqual(unchanged, {"21_dfs": [2, 42], "101_prim": [55]})
        self.assertEqual(unchanged, evaluate.UNCHANGED_GOALS)
        self.assertIn(
            "861 goals changed and 3 stayed the same",
            (ROOT / "results.html").read_text(),
        )

    def test_reject_incomplete_or_changed_panel_metadata(self):
        info = self.scores["panels"]["21_dfs"]
        with patch.dict(info):
            del info["adjacent_digest"]
            self.check_rejected()
        for change in (
            {"digest": None},
            {"adjacent_digest": "0" * 64},
            {"lengths": [12000] + info["lengths"][1:]},
            {"lengths": [True] + info["lengths"][1:]},
        ):
            with self.subTest(change=change), patch.dict(info, change):
                self.check_rejected()

    def test_reject_contradictory_scores_even_with_matching_totals(self):
        run = self.scores["runs"][0]
        panels = run["scores"]["skip"]["main"]
        total = run["totals"]["skip"]
        for change in (
            {"exact": 0},
            {"timeouts": 1},
            {"mask": 63},
            {"rounds": 0},
            {"extra_calls": 1},
            {"seconds": float("inf")},
        ):
            with (
                self.subTest(change=change),
                patch.dict(panels["21_dfs"]["jgar"], change),
                patch.dict(total),
            ):
                total["main"] = evaluate.totals("main", panels)
                self.check_rejected()

    def test_reject_changed_stop_digests(self):
        scores = self.scores["runs"][0]["scores"]
        for name, group, arm in [
            ("skip", "main", "jgar"),
            ("skip", "adjacent", "deadline"),
            ("square", "main", "jgar"),
            ("square", "warm", "jgar"),
        ]:
            row = scores[name][group]["21_dfs"][arm]
            with (
                self.subTest(name=name, group=group),
                patch.dict(row, tick_digest="0" * 64),
            ):
                self.check_rejected()

    def test_reject_impossible_trials_and_cool_strip(self):
        run = self.retest["runs"][0]
        trial = run["trials"][0]
        for row, change in [
            (trial["square_stay"], {"exact": 0}),
            (trial["native_cool"], {"rounds": 0}),
            (trial["native_linear"], {"seconds": -1.0}),
            (run["cool_strip"], {"mask": 0, "exact": 0}),
            (run["cool_strip"], {"tick_digest": "0" * 64}),
        ]:
            with self.subTest(change=change), patch.dict(row, change):
                self.check_rejected()
