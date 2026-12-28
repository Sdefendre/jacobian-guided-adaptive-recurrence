"""Check gradient paths, serialization and independent synchronous execution."""

import json
import shutil
import tempfile
import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d17.data import training
    from scripts.d18.audit import gradient
    from scripts.d18.flow import ROOT, Flow, restore
    from scripts.d18.flow_eval import Router, interventions, passed
    from scripts.d18.inspect_flow import margins


def synchronous(x, r):
    """Slow reference. Cells read the preceding grid, with no frontier queue."""
    dirs = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def neighbors(p):
        for i, (a, b) in enumerate(dirs):
            u = (p[0] + a, p[1] + b)
            if 0 <= u[0] < len(x) and 0 <= u[1] < len(x) and x[u]:
                yield i, u

    q = {tuple(np.argwhere(x == r["source"])[0]): 0}
    t = 1
    while True:
        prev = q.copy()
        for u in zip(*np.nonzero(x)):
            if u not in prev:
                labels = {prev[v] for _, v in neighbors(u) if v in prev}
                if labels:
                    assert len(labels) == 1
                    q[u] = r["write"][labels.pop()]
        t += 1
        if q == prev:
            break
    p = tuple(np.argwhere(x == 5 - r["source"])[0])
    mask = np.zeros_like(x)
    hops = 0
    while not mask[p]:
        mask[p] = 1
        hops += 1
        choices = [(p, 0)]
        for i, v in neighbors(p):
            if p in q and v in q:
                choices.append((v, r["scores"][q[p]][q[v]] + r["bearing"][i]))
        p = max(choices, key=lambda item: item[1])[0]
    return mask, [t, hops]


@unittest.skipUnless(torch is not None, "Requires NumPy and PyTorch")
class FlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training(33301, set(), 32)

    def test_gradient_at_initialization(self):
        cold = gradient(self.rows)
        self.assertEqual(cold["write_logits"], 0)
        self.assertEqual(cold["permit_logits"], 0)
        self.assertGreater(cold["mark_seed_logit"], 0)
        for sample in (True, False):
            torch.manual_seed(303)
            model = Flow()
            x, y = torch.from_numpy(self.rows).unbind(1)
            model.objective(x, y.float(), 1.0, sample)[0].backward()
            for w in (model.writer.weight, model.pairs[0].weight, model.bearing):
                self.assertTrue(torch.isfinite(w.grad).all())
                self.assertGreater(w.grad.abs().sum().item(), 0)

    def test_roundtrip_and_border(self):
        torch.manual_seed(11)
        m = Flow()
        model = restore(
            dict(weights={k: v.tolist() for k, v in m.state_dict().items()})
        )
        x = torch.from_numpy(self.rows[:5, 0]).clone()
        torch.testing.assert_close(model.soft(x, 10), m.soft(x, 10))
        x[0, 0] = 1
        with self.assertRaises(ValueError):
            model.soft(x, 10)

    @unittest.skipUnless(shutil.which("c++"), "Requires C++17")
    def test_execution(self):
        rng = np.random.default_rng(447)
        with tempfile.TemporaryDirectory() as d:
            router = Router(d)
            x = self.rows[:8, 0].reshape(-1, 11, 11).copy()
            x[0, 0] = 1
            x[1] = 0
            x[1, 0, 0], x[1, -1, -1] = 2, 3
            for _ in range(8):
                r = dict(
                    source=int(rng.choice([2, 3])),
                    write=rng.integers(3, size=3).tolist(),
                    scores=rng.normal(size=(3, 3)),
                    bearing=rng.normal(size=4),
                )
                mask, t = router(x, r)
                for grid, m, times in zip(x, mask, t):
                    ref, expected = synchronous(grid, r)
                    np.testing.assert_array_equal(m, ref)
                    np.testing.assert_array_equal(times, expected)

    def test_require_both_length_cutoffs_and_all_panels(self):
        row = dict(
            train=dict(exact=4000),
            fresh={
                f"{n}_{kind}": dict(gt8=[19, 20], gt16=[10, 10], exact=64, n=64)
                if n != 101
                else dict(exact=128, n=128)
                for n in (21, 31, 101)
                for kind in ("dfs", "prim", "tied")
            },
        )
        self.assertTrue(passed(row))
        row["fresh"]["21_prim"]["gt16"] = [9, 10]
        self.assertFalse(passed(row))
        row["fresh"]["21_prim"]["gt16"] = [10, 10]
        row["fresh"]["21_prim"]["gt8"] = [18, 20]
        self.assertFalse(passed(row))
        row["fresh"]["21_prim"]["gt8"] = [19, 20]
        row["fresh"].pop("31_dfs")
        self.assertFalse(passed(row))

    def test_frozen_policy_on_every_local_configuration(self):
        fits = json.loads((ROOT / "flow.json").read_text())["runs"]
        results = json.loads((ROOT / "flow-transfer.json").read_text())["runs"]
        self.assertEqual(len(fits), 16)
        for fit, result in zip(fits, results, strict=True):
            sampled = fit["arm"] == "sampled"
            self.assertEqual(passed(result), result["passed"])
            self.assertEqual(result["passed"], sampled)
            r = restore(fit).readout()
            if sampled:
                # 3 residues × (3^4 - 2^4) neighborhoods with a closer cell,
                # plus 2^4 - 1 nonempty neighborhoods at the goal.
                cert = margins(r)
                self.assertEqual(cert["strict"], 210)
                self.assertGreater(cert["min_gap"], 0)
                self.assertLess(margins(interventions(r)["reverse"])["min_gap"], 0)
            else:
                self.assertIsNone(margins(r))
