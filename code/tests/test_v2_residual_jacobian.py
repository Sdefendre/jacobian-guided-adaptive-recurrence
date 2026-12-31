"""Unit tests for v0.2 Residual-Operator Jacobian (J_G) probes and controller types."""

from __future__ import annotations

import unittest

try:
    import torch
    from jgar.lm import CausalRecurrentCore, JGARLMConfig, JGARLanguageModel, compute_lm_loss
    from jgar.maze import JGARGridMazeConfig, JGARGridMazeModel, compute_maze_loss, generate_maze_dataset
    from jgar.model import JGARConfig, JGARTransformer, RecurrentTransformerBlock
    from jgar.probes import residual_jacobian_direct_fd, residual_jacobian_fd, residual_jacobian_jvp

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

    def test_fd_probes_match_exact_jvp_under_training_dropout(self):
        """The perturbed pass must reuse the step's dropout masks, or mask noise / eta swamps kappa."""
        ds = generate_maze_dataset(4, grid_size=7, min_path_len=2, max_path_len=8, seed=3)
        grids = torch.tensor([ex["grid"] for ex in ds], dtype=torch.long)
        size = dict(d_model=32, n_heads=4, d_ff=64, max_steps=3, dropout=0.1)

        def kappas(kind, mode):
            torch.manual_seed(0)
            if kind == "maze":
                model = JGARGridMazeModel(JGARGridMazeConfig(grid_size=7, mode=mode, **size))
            else:
                model = JGARTransformer(JGARConfig(vocab_size=4, max_seq_len=49, mode=mode, **size))
            return torch.stack(model.train()(grids).diagnostics["kappa"])

        for kind in ("transformer", "maze"):
            for exact, fd in (("jgar_dir", "jgar_fd"), ("jgar_v2_dir", "jgar_v2_fd")):
                self.assertLess((kappas(kind, fd) - kappas(kind, exact)).abs().max().item(), 1e-2, (kind, fd))

    def test_unknown_mode_is_rejected_instead_of_running_residual_only(self):
        for name in ("jgar_v2_df", "all"):
            with self.assertRaisesRegex(ValueError, "Unknown mode"):
                JGARTransformer(JGARConfig(d_model=24, n_heads=4, d_ff=48, mode=name))
            with self.assertRaisesRegex(ValueError, "Unknown mode"):
                JGARGridMazeModel(JGARGridMazeConfig(grid_size=7, d_model=24, n_heads=4, d_ff=48, mode=name))
        with self.assertRaisesRegex(ValueError, "Unknown controller_type"):
            JGARTransformer(JGARConfig(d_model=24, n_heads=4, d_ff=48, controller_type="gate"))

    def test_direct_g_fd_eliminates_fp32_cancellation_floor(self):
        """Verify direct-G FD matches exact JVP to <1e-4 even when ||h||>>1 and kappa_G<0.01."""
        torch.manual_seed(0)
        blk = RecurrentTransformerBlock(d_model=64, n_heads=4, d_ff=128).eval()
        with torch.no_grad():
            blk.out_proj.weight.mul_(0.05)
            blk.ffn[2].weight.mul_(0.05)

        u = torch.randn(4, 49, 64)
        h = torch.randn(4, 49, 64) * 3.0  # large state norm (||h|| ~ 168)
        step_fn = lambda s: blk(s, u)
        res_fn = lambda s: blk.residual_update(s, u)

        g0 = res_fn(h)
        # Ensure h + residual_update(h, u) matches forward(h, u) identically up to fp32 ulp
        self.assertTrue(torch.allclose(h + g0, step_fn(h), atol=1e-5))

        kg_jvp, rg_jvp = residual_jacobian_jvp(step_fn, h, g0)
        kg_dir_fd, rg_dir_fd = residual_jacobian_direct_fd(res_fn, h, g0, step_size=5e-4)

        self.assertLess((kg_dir_fd - kg_jvp).abs().max().item(), 1e-4)
        self.assertLess((rg_dir_fd - rg_jvp).abs().max().item(), 1e-4)

    def test_causal_core_residual_update_matches_forward_and_per_token_direct_fd(self):
        torch.manual_seed(0)
        core = CausalRecurrentCore(d_model=32, n_heads=4, d_ff=64, n_layers=2, max_seq_len=16).eval()
        u = torch.randn(2, 12, 32)
        h = torch.randn(2, 12, 32) * 2.0
        step_fn = lambda s: core(s, u)
        res_fn = lambda s: core.residual_update(s, u)

        g0 = res_fn(h)
        self.assertTrue(torch.allclose(h + g0, step_fn(h), atol=1e-5))

        kg_jvp, rg_jvp = residual_jacobian_jvp(step_fn, h, g0, per_token=True)
        kg_dir_fd, rg_dir_fd = residual_jacobian_direct_fd(res_fn, h, g0, step_size=5e-4, per_token=True)

        self.assertLess((kg_dir_fd - kg_jvp).abs().max().item(), 5e-3)
        self.assertLess((rg_dir_fd - rg_jvp).abs().max().item(), 5e-3)

    def test_round2_maze_analyzer_student_t_and_holm(self):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from analyze_tier2_maze_round2 import holm_bonferroni, paired_test, student_t_two_sided_p

        # Exact textbook check: two-sided p at t_{0.975, 14} = 2.144787 is 0.05
        self.assertAlmostEqual(student_t_two_sided_p(2.1447866879, 14), 0.05, places=4)
        self.assertAlmostEqual(student_t_two_sided_p(0.0, 14), 1.0, places=6)

        # Holm-Bonferroni check
        hb = holm_bonferroni({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.20}, alpha=0.05)
        self.assertEqual(hb, {"a": True, "b": False, "c": False, "d": False})

        # Paired test verdict check (+ and - directions, incl. target_delta null sub-labeling)
        res = paired_test([95.0, 96.0, 94.0, 95.5, 96.5], [91.0, 92.0, 90.0, 91.5, 92.5], [3, 4, 5, 6, 7], target_delta=1.5)
        self.assertEqual(res["verdict"], "supported")
        self.assertEqual(res["wins"], 5)

        res_neg_null = paired_test(
            [11.20, 11.22, 11.19, 11.21, 11.20],
            [11.21, 11.20, 11.20, 11.20, 11.21],
            [3, 4, 5, 6, 7],
            direction="-",
            target_delta=0.10,
        )
        self.assertEqual(res_neg_null["verdict"], "not resolved — null within target margin")

        res_neg_sup = paired_test(
            [-0.25, -0.30, -0.22, -0.28, -0.26],
            [0.01, -0.01, 0.00, 0.02, -0.01],
            [3, 4, 5, 6, 7],
            direction="-",
            target_delta=0.10,
        )
        self.assertEqual(res_neg_sup["verdict"], "supported")
        self.assertEqual(res_neg_sup["wins"], 5)

        # Ensure Tier 3 analyzer imports cleanly without matplotlib loaded at module import time
        import analyze_tier3_lm_round2  # noqa: F401


if __name__ == "__main__":
    unittest.main()
