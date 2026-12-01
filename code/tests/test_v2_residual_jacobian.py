"""Unit tests for v0.2 Residual-Operator Jacobian (J_G) probes and controller types."""

from __future__ import annotations

import unittest

try:
    import torch
    from jgar.lm import JGARLMConfig, JGARLanguageModel, compute_lm_loss
    from jgar.maze import JGARGridMazeConfig, JGARGridMazeModel, compute_maze_loss, generate_maze_dataset
    from jgar.probes import residual_jacobian_fd, residual_jacobian_jvp

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestV2ResidualJacobian(unittest.TestCase):
    def test_residual_jacobian_matches_analytic_jg(self):
        torch.manual_seed(0)
        # F(h) = h + G(h) where G(h) = h @ A^T + b  =>  J_G = A, J_F = I + A
        a_mat = torch.randn(6, 6) * 0.35
        bias = torch.randn(6)
        step_fn = lambda h: h + (h @ a_mat.T + bias)

        h = torch.randn(4, 6)
        h_next = step_fn(h)
        delta_h = h_next - h

        kg_jvp, rg_jvp = residual_jacobian_jvp(step_fn, h, delta_h)
        kg_fd, rg_fd = residual_jacobian_fd(step_fn, h, h_next, delta_h, step_size=1e-3)

        u_hat = delta_h / delta_h.norm(dim=1, keepdim=True)
        wg_true = u_hat @ a_mat.T
        kg_true = wg_true.norm(dim=1)
        rg_true = (u_hat * wg_true).sum(dim=1)

        self.assertTrue(torch.allclose(kg_jvp, kg_true, atol=1e-5))
        self.assertTrue(torch.allclose(rg_jvp, rg_true, atol=1e-5))
        self.assertTrue(torch.allclose(kg_fd, kg_true, atol=1e-2))
        self.assertTrue(torch.allclose(rg_fd, rg_true, atol=1e-2))

    def test_v2_controllers_strict_causality_and_grad_flow(self):
        torch.manual_seed(0)
        for ctrl_type in ("diag_only", "gated"):
            for mode in ("residual_only", "random_probe", "jgar_v2_dir", "jgar_v2_fd"):
                cfg = JGARLMConfig(
                    vocab_size=32,
                    d_model=24,
                    n_heads=4,
                    d_ff=48,
                    max_seq_len=12,
                    n_prelude_layers=1,
                    n_recurrent_layers=1,
                    max_steps=3,
                    mode=mode,
                    controller_type=ctrl_type,
                )
                model = JGARLanguageModel(cfg)
                model.eval()
                x1 = torch.randint(0, 32, (2, 10))
                x2 = x1.clone()
                x2[:, 6:] = (x2[:, 6:] + 5) % 32
                if mode != "random_probe":
                    o1 = model(x1)
                    o2 = model(x2)
                    self.assertTrue(torch.allclose(o1.final_logits[:, :6], o2.final_logits[:, :6], atol=1e-5))
                    self.assertTrue(torch.allclose(o1.expected_steps[:, :6], o2.expected_steps[:, :6], atol=1e-5))

                model.train()
                out = model(x1)
                losses = compute_lm_loss(out, x1, cfg)
                losses["loss"].backward()
                self.assertTrue(torch.isfinite(losses["loss"]).item())

    def test_v2_maze_diag_only_and_gated(self):
        torch.manual_seed(0)
        ds = generate_maze_dataset(4, grid_size=7, min_path_len=2, max_path_len=8, seed=3)
        grids = torch.tensor([ex["grid"] for ex in ds], dtype=torch.long)
        masks = torch.tensor([ex["path_mask"] for ex in ds], dtype=torch.long)
        for ctrl_type in ("diag_only", "gated"):
            for mode in ("residual_only", "jgar_v2_dir", "jgar_v2_fd"):
                cfg = JGARGridMazeConfig(
                    grid_size=7, d_model=24, n_heads=4, d_ff=48, max_steps=3, mode=mode, controller_type=ctrl_type
                )
                model = JGARGridMazeModel(cfg)
                out = model(grids)
                losses = compute_maze_loss(out, masks, cfg)
                losses["loss"].backward()
                self.assertTrue(torch.isfinite(losses["loss"]).item())


if __name__ == "__main__":
    unittest.main()
