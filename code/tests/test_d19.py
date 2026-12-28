"""Independent synchronous simulation, training likelihood and stop semantics."""

import hashlib
import json
import math
import shutil
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from jgar.maze import _bfs_shortest_path
    from scripts.d17.data import training
    from scripts.d19.engine import Engine
    from scripts.d19.evaluate import (
        EXPECTED,
        ROOT,
        certificate,
        decision,
        metrics,
        verify,
    )
    from scripts.d19.gate import local, objective, histories, clock_stop, table
    from scripts.d19.stress import cases


def reference(x, r):
    def neighbors(p):
        for i, delta in enumerate([(-1, 0), (1, 0), (0, -1), (0, 1)]):
            v = p[0] + delta[0], p[1] + delta[1]
            if 0 <= v[0] < len(x) and 0 <= v[1] < len(x) and x[v]:
                yield i, v

    q = {tuple(np.argwhere(x == r["source"])[0]): 0}
    p = tuple(np.argwhere(x == 5 - r["source"])[0])
    for _ in range(20):
        cells = list(neighbors(p))
        seen = {q[v] for _, v in cells if v in q}
        yield [(q.get(p, -1) + 1) * 8 + sum(1 << j for j in seen), p[0] * len(x) + p[1]]
        prev = q.copy()
        choices = [(0, p)]
        if p in prev:
            for d, v in cells:
                if v in prev:
                    choices.append((r["scores"][prev[p]][prev[v]] + r["bearing"][d], v))
        p = max(choices, key=lambda row: row[0])[1]
        for u in zip(*np.nonzero(x)):
            if u not in prev:
                sources = {prev[v] for _, v in neighbors(u) if v in prev}
                if sources:
                    assert len(sources) == 1
                    q[u] = r["write"][sources.pop()]


@unittest.skipUnless(torch is not None, "Requires PyTorch and NumPy")
class GateTests(unittest.TestCase):
    def test_timeout_and_pooled_threshold(self):
        y = np.ones((4, 3, 3), np.uint8)
        out = metrics(y, np.full(4, 2), y, np.array([0, 4, 5, 6]))
        self.assertEqual(
            [
                out[k]
                for k in ("mask", "exact", "earliest", "early", "late", "timeouts")
            ],
            [4, 3, 1, 1, 1, 1],
        )
        self.assertEqual(out["rounds"], 19 + 4 + 5 + 6)
        train = {"local": {"exact": 4000}}
        fresh = {
            k: dict(local=dict(n=n, earliest=n, rounds=80), d18=dict(rounds=100))
            for k, n in EXPECTED.items()
        }
        self.assertTrue(decision(train, fresh)["passed"])
        fresh["101_dfs"]["local"]["rounds"] += 1
        self.assertFalse(decision(train, fresh)["passed"])
        fresh["101_dfs"]["local"]["rounds"] -= 1
        fresh["201_tied"]["local"]["earliest"] -= 1
        self.assertFalse(decision(train, fresh)["passed"])
        fresh.pop("201_tied")
        with self.assertRaises(ValueError):
            decision(train, fresh)

    def test_marginal_probability(self):
        z = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
        c = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
        loss = objective(z, c, torch.tensor([2, 1]))
        expected = (
            -(
                2 * math.log(0.25 * math.exp(-0.25) + 0.125 * math.exp(-0.5))
                + math.log(1e-30)
            )
            / 3
        )
        self.assertAlmostEqual(loss.item(), expected)
        loss.backward()
        self.assertGreater(z.grad[0, 0], 0)
        self.assertLess(z.grad[0, 1], 0)

    def test_features(self):
        self.assertEqual(local().shape, (32, 8))
        self.assertEqual(local()[13].tolist(), [0, 1, 0, 0, 1, 0, 1, 1])
        self.assertEqual(clock_stop([0] * 8, 21), 0)
        self.assertEqual(clock_stop([1, 0, 0, 0, 0, 0, 0, -0.99], 21), 2)


@unittest.skipUnless(
    torch is not None and shutil.which("c++"), "Requires C++ and PyTorch"
)
class StepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.engine = Engine(folder.name)
        cls.route = dict(
            source=3,
            write=[1, 2, 0],
            scores=[[0, -3, 3], [3, 0, -3], [-3, 3, 0]],
            bearing=[0] * 4,
        )

    def test_frozen_gates_and_scale_fixtures(self):
        raw = (ROOT / "fits.json").read_bytes()
        fits = verify(raw)
        for name in ("transfer", "stress"):
            record = json.loads((ROOT / f"{name}.json").read_text())
            self.assertEqual(record["fits_sha256"], hashlib.sha256(raw).hexdigest())
        for fit in fits:
            cert = certificate(fit)
            self.assertEqual(cert["strict"], 11)
            self.assertEqual(cert["route"]["strict"], 210)
        for n in (5, 7, 11, 31):
            for k, x, y in cases(n):
                start, goal = (tuple(np.argwhere(x == v)[0]) for v in (2, 3))
                path = _bfs_shortest_path(x.tolist(), start, goal)
                ref = np.zeros_like(x)
                for cell in path:
                    ref[cell] = 1
                np.testing.assert_array_equal(y, ref)
                for fit in fits:
                    pred, t = self.engine(
                        x[None], fit["route"], gate=table(fit["local"]["weights"])
                    )
                    np.testing.assert_array_equal(pred[0], ref)
                    self.assertEqual(t[0], 2 * len(path) - 1)

    def test_old_grid_only(self):
        x = training(77131, set(), 4)[:, 0].reshape(-1, 11, 11).copy()
        x[0, 0:2, 0] = 1
        x[1] = 0
        x[1, 0, 0], x[1, -1, -1] = 2, 3
        rng = np.random.default_rng(401)
        for _ in range(5):
            r = dict(
                source=int(rng.choice([2, 3])),
                write=rng.integers(0, 3, 3),
                scores=rng.normal(size=(3, 3)),
                bearing=rng.normal(size=4),
            )
            log = self.engine(x, r, trace=True)
            for g, observed in zip(x, log):
                np.testing.assert_array_equal(observed, list(reference(g, r)))

    def test_stop_and_timeout_are_distinct(self):
        x = np.zeros((1, 5, 5), np.uint8)
        x[0, 1, 1:4] = [2, 1, 3]
        trace = self.engine(x, self.route, trace=True)
        _, c, _ = histories(trace, (x > 0).reshape(1, -1))
        self.assertEqual(c[0].tolist(), [0] * 4 + [1] * 16)
        for kwargs, t in [
            ({}, 0),
            ({"stop_at": -1}, 5),
            ({"stop_at": 10}, 10),
            ({"gate": np.arange(32) == 10}, 5),
        ]:
            y, ticks = self.engine(x, self.route, **kwargs)
            self.assertEqual(ticks[0], t)
            np.testing.assert_array_equal(y, x > 0)
        x[0, 2, 1] = 2
        with self.assertRaises(ValueError):
            self.engine(x, self.route)
        with self.assertRaises(ValueError):
            self.engine(x, self.route, trace=True, stop_at=1)
