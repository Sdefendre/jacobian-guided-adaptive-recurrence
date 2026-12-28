"""Check the D1.8 continuous extension without generating transfer panels."""

import unittest

try:
    import numpy as np
    import torch
except ImportError:
    torch = None
else:
    from scripts.d17.data import training
    from scripts.d18.soft_writer import SoftWriter
    from scripts.d18.audit import gradient


@unittest.skipUnless(torch is not None, "Requires NumPy and PyTorch")
class SoftWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training(77221, set(), 32)

    def test_blank_rule_has_no_writer_or_routing_gradients(self):
        magnitudes = gradient(self.rows)
        self.assertGreater(magnitudes.pop("mark_seed_logit"), 0)
        self.assertTrue(all(g == 0 for g in magnitudes.values()))

    def test_terminal_mask_reaches_every_parameter_group(self):
        torch.manual_seed(5)
        model = SoftWriter()
        x, y = torch.from_numpy(self.rows).unbind(1)
        # No balance penalty. Test the terminal mask signal alone.
        peak = model(x, noise=1.0, temperature=1.0)
        (peak - y).square().mean().backward()
        for name, param in model.named_parameters():
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            self.assertGreater(param.grad.abs().sum().item(), 0, name)
        self.assertFalse(peak[x == 0].any())

    def test_invalid_border(self):
        with self.assertRaises(ValueError):
            SoftWriter()(torch.ones(1, 25))

    def test_native_matches_dense_wave_and_probability_flow(self):
        import shutil
        import tempfile
        from scripts.d18.soft_evaluate import Engine

        if not shutil.which("c++"):
            self.skipTest("C++17 required")
        x = self.rows[:12, 0].copy()
        model = SoftWriter().eval()
        torch.manual_seed(8)
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            engine = Engine(tmp)
            # Diffuse and concentrated policies exercise both implementations.
            counts = []
            for scale in (0.01, 3.0):
                for parameter in model.parameters():
                    parameter.normal_(std=scale)
                weights = {k: p.tolist() for k, p in model.state_dict().items()}
                for mode in ("soft", "hard"):
                    masks, certified = engine(x.reshape(-1, 11, 11), weights, mode)
                    if mode == "soft":
                        counts.append(certified)
                    expected = model(
                        torch.from_numpy(x), steps=121, hard=mode == "hard"
                    )
                    np.testing.assert_array_equal(
                        masks.reshape(x.shape), expected.numpy() > 0.5
                    )
            self.assertLess(counts[0], len(x))
            self.assertGreater(counts[1], 0)
            with self.assertRaises(ValueError):
                engine(np.ones((1, 5, 5)), weights, "soft")

    def test_frozen_readouts_on_corridor_and_open_grid(self):
        import json
        import shutil
        import tempfile
        from scripts.d18.soft_evaluate import Engine, ROOT

        if not shutil.which("c++"):
            self.skipTest("C++17 required")
        # A 4,998-move corridor and a dense grid where many shortest paths tie.
        x = np.zeros((2, 101, 101), dtype=np.uint8)
        x[0, 1:100:2, 1:100] = 1
        x[0, 2:100:4, 99] = 1
        x[0, 4:100:4, 1] = 1
        x[1, 1:100, 1:100] = 1
        x[:, 1, 1] = 2
        x[0, 99, 1] = x[1, 99, 99] = 3
        expected = np.zeros_like(x)
        expected[0] = x[0] != 0
        self.assertEqual(expected[0].sum(), 4999)
        # South precedes east in the reference BFS.
        expected[1, 1:100, 1] = expected[1, 99, 1:100] = 1
        fits = json.loads((ROOT / "fits.json").read_bytes())["runs"]
        with tempfile.TemporaryDirectory() as tmp:
            engine = Engine(tmp)
            for fit in fits:
                if fit["arm"] == "noisy":
                    for mode in ("soft", "hard"):
                        masks, _ = engine(x, fit["weights"], mode)
                        np.testing.assert_array_equal(masks, expected)

    def test_results_are_bound_to_the_paired_checkpoints(self):
        import hashlib
        import json
        from scripts.d18.soft_evaluate import ROOT, MODES, SEEDS, ARMS, passed

        raw = (ROOT / "fits.json").read_bytes()
        fits = json.loads(raw)["runs"]
        study = json.loads((ROOT / "results.json").read_bytes())
        self.assertEqual(study["fits_sha256"], hashlib.sha256(raw).hexdigest())
        for rows in (fits, study["runs"]):
            self.assertEqual(
                [(r["seed"], r["arm"]) for r in rows],
                [(s, a) for s in SEEDS for a in ARMS],
            )
        for a, b in zip(fits[::2], fits[1::2]):
            self.assertEqual(a["sha256"], b["sha256"])
        for run in study["runs"]:
            for mode in MODES:
                scores = run[mode]
                self.assertEqual(
                    scores["passed"], passed(scores["train"], scores["panels"])
                )
                self.assertEqual(sum(p["n"] for p in scores["panels"].values()), 768)
                if run["arm"] == "noisy":
                    self.assertEqual(
                        sum(p["exact"] for p in scores["panels"].values()), 768
                    )

    def test_decision_requires_both_cutoffs_on_each_panel(self):
        from scripts.d18.soft_evaluate import KINDS, passed

        train = dict(exact=4000, n=4000)
        panels = {
            f"{s}_{k}": dict(
                n=128, exact=128, gt8=dict(n=50, exact=49), gt16=dict(n=30, exact=29)
            )
            for s in (21, 31, 101)
            for k in KINDS
        }
        self.assertTrue(passed(train, panels))
        self.assertFalse(passed(dict(exact=3999, n=4000), panels))
        panels["31_tied"]["gt16"] = dict(n=30, exact=27)
        self.assertFalse(passed(train, panels))
        panels["31_tied"]["gt16"] = dict(n=0, exact=0)
        self.assertFalse(passed(train, panels))


class CertificateTests(unittest.TestCase):
    def test_frozen_weights_and_interventions(self):
        import copy
        import json
        from scripts.d18.soft_certificate import ROOT, certify

        fits = json.loads((ROOT / "fits.json").read_bytes())["runs"]
        selected = [r for r in fits if r["arm"] == "noisy"]
        self.assertEqual([r["seed"] for r in selected], list(range(97201, 97209)))
        for run in selected:
            w = copy.deepcopy(run["weights"])
            self.assertTrue(certify(w))
            self.assertFalse(certify(dict(w, compass=w["compass"][::-1])))
            self.assertFalse(certify(dict(w, pairs=[[0] * 3] * 3)))
            w["writer"][0] = [1, 1, 1]
            self.assertFalse(certify(w))
