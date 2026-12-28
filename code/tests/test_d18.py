"""Packed scorer, neighbor moves and oracle decode for D1.8."""

import shutil
import tempfile
import unittest

try:
    import numpy as np
except ImportError:
    np = None
else:
    from scripts.d18.data import ORACLE, training
    from scripts.d18.engine import Engine
    from scripts.d18.evaluate import known_stop
    from scripts.d18.search import climb, draw, neighbors, pack, random_search, unpack
    from scripts.d17.rules import decode, trace


@unittest.skipUnless(np is not None and shutil.which("c++"), "Requires NumPy and C++17")
class D18Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        cls.engine = Engine(cls.directory.name)
        cls.rows = training(222, set(), 8)

    def test_packed_matches_numpy(self):
        x = self.rows[:, 0].reshape(-1, 11, 11)
        y = self.rows[:, 1].reshape(-1, 11, 11)
        rng = np.random.default_rng(18)
        codes = [ORACLE, *[draw(rng).tolist() for _ in range(6)]]
        packed = self.engine.score(self.rows, np.array(codes, np.int32))
        for code, hits in zip(codes, packed):
            decode(code)
            predicted = list(trace(x, code, 32))[-1][0]
            self.assertEqual(int(hits), int((predicted == y).all((1, 2)).sum()))

    def test_oracle_fits_split(self):
        hits = int(self.engine.score(self.rows, np.array(ORACLE, np.int32))[0])
        self.assertEqual(hits, len(self.rows))

    def test_neighbors_cover_one_field(self):
        code = pack(*ORACLE[1:])
        seen = neighbors(code)
        self.assertEqual(len(seen), len({tuple(row) for row in seen}))
        kinds = []
        for row in seen:
            decode(row)
            delta = [int(a != b) for a, b in zip(row, code)]
            self.assertEqual(sum(delta), 1)
            kinds.append(unpack(row))
        self.assertEqual(sum(k["source"] != ORACLE[1] for k in kinds), 1)
        self.assertEqual(sum(k["mark"] != ORACLE[2] for k in kinds), 1)
        self.assertEqual(sum(k["writer"] != ORACLE[3] for k in kinds), 9)
        self.assertEqual(sum(k["allowed"] != ORACLE[4] for k in kinds), 9)
        self.assertEqual(sum(k["order"] != ORACLE[5] for k in kinds), 24)

    def test_short_searches_run(self):
        random_hit = random_search(self.engine, self.rows, 7, budget=32)
        climb_hit = climb(self.engine, self.rows, 7, budget=32)
        self.assertEqual(random_hit["n"], len(self.rows))
        self.assertLessEqual(random_hit["evaluations"], 32)
        self.assertGreaterEqual(climb_hit["hits"], 0)
        self.assertLessEqual(climb_hit["evaluations"], 32)

    def test_no_restart_past_budget(self):
        class Plateau:
            def score(self, rows, codes):
                return np.zeros(len(np.atleast_2d(codes)), dtype=int)

        for cap in (1, 2, 45, 46, 47):
            self.assertEqual(climb(Plateau(), self.rows, 7, cap)["evaluations"], cap)

    def test_survivor_stop(self):
        writer30 = [1, 1, 0, -1, -1, 0]
        writer39 = [1, 1, -1, -1, 0, 1]
        self.assertEqual(known_stop(ORACLE), writer30)
        self.assertEqual(known_stop([3, 3, 2, 30, 141, 1]), writer30)
        self.assertEqual(known_stop([3, 3, 2, 39, 98, 1]), writer39)
        self.assertEqual(known_stop([3, 3, 2, 39, 99, 1]), writer39)
        self.assertIsNone(known_stop([3, 2, 3, 0, 0, 0]))


try:
    import torch
except ImportError:
    torch = None
else:
    from scripts.d18.ste import StraightThroughRule, decode as decode_ste, load_oracle


@unittest.skipUnless(np is not None and torch is not None, "Requires NumPy and PyTorch")
class D18TorchTests(unittest.TestCase):
    def test_oracle_decode(self):
        model = StraightThroughRule()
        load_oracle(model)
        np.testing.assert_array_equal(decode_ste(model), ORACLE)

    def test_tables_receive_gradients(self):
        torch.manual_seed(0)
        model = StraightThroughRule()
        x = torch.zeros(1, 11, 11)
        x[0, 1:-1, 1:-1] = 1
        x[0, 1, 1] = 2
        x[0, 1, 3] = 3
        y = torch.zeros(1, 11, 11)
        y[0, 1, 1:4] = 1
        load_oracle(model, scale=1.5)
        q, p = model.init_state(1, 11, 11, torch.device("cpu"))
        walk = (x > 0).float()
        loss = 0.0
        for _ in range(8):
            q, p = model.step(q, p, x, temp=1.0)
            mark = p[:, 0] * (1 - 2e-6) + 1e-6
            loss = loss + (-(y * mark.log() + (1 - y) * (1 - mark).log()) * walk).sum()
        loss.backward()
        self.assertGreater(float(model.permit_logits.grad.abs().sum()), 0)
        self.assertGreater(float(model.write_logits.grad.abs().sum()), 0)
        self.assertGreater(float(model.sym_seed_logit.grad.abs().sum()), 0)
