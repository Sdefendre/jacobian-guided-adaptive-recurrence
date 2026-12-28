"""Check D2.1 against an independent dense reference with PyTorch JVPs."""

import shutil
import tempfile
import unittest

try:
    import torch
    import numpy as np
except ImportError:
    torch = None
else:
    from jgar.probes import directional_contraction_jvp, residual_jacobian_jvp
    from scripts.d16.data import distances
    from scripts.d17.data import training
    from scripts.d20.fit import parents
    from scripts.d21.engine import Engine, MIX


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
