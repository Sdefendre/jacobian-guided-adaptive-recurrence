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
    from scripts.d18.ste import StraightThroughRule


@unittest.skipUnless(torch is not None, "Requires NumPy and PyTorch")
class SoftWriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training(77221, set(), 32)

    def test_blank_rule_has_no_writer_or_routing_gradients(self):
        # Reproduce the original loss at its actual initialization, with
        # the first minibatch length and temperature, on development inputs.
        x, y = torch.from_numpy(self.rows).reshape(-1, 2, 11, 11).unbind(1)
        model = StraightThroughRule()
        q, p = model.init_state(len(x), 11, 11, "cpu")
        loss = 0
        walk = (x > 0).float()
        for _ in range(23):
            q, p = model.step(q, p, x, temp=1.0)
            mark = p[:, 0] * (1 - 2e-6) + 1e-6
            cell = -(y * mark.log() + (1 - y) * (1 - mark).log())
            loss = loss + (cell * walk).sum() / walk.sum() / 23
        loss.backward()
        for name, param in model.named_parameters():
            if name == "mark_seed_logit":
                self.assertGreater(param.grad.abs().sum().item(), 0)
            else:
                self.assertEqual(param.grad.abs().sum().item(), 0, name)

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
