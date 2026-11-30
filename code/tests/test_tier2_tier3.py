"""Unit tests for Tier 2 (Grid Maze) and Tier 3 (Per-Token Causal LM)."""

from __future__ import annotations

import unittest

from jgar.maze import GOAL, START, WALL, _bfs_shortest_path, generate_maze_dataset

try:
    import torch
    from jgar.lm import JGARLMConfig, JGARLanguageModel, compute_lm_loss
    from jgar.maze import JGARGridMazeConfig, JGARGridMazeModel, compute_maze_loss
    from scripts.train_tier2_maze import format_maze_markdown, run_maze_experiment
    from scripts.train_tier3_lm import format_lm_markdown, load_lm_tokens, run_lm_experiment

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestMazeGenerator(unittest.TestCase):
    def test_maze_bfs_exactness_and_depth_filter(self):
        ds = generate_maze_dataset(num_samples=25, grid_size=7, min_path_len=3, max_path_len=10, seed=42)
        self.assertEqual(len(ds), 25)
        for ex in ds:
            h, w = ex["height"], ex["width"]
            self.assertEqual((h, w), (7, 7))
            self.assertEqual(len(ex["grid"]), 49)
            self.assertEqual(len(ex["path_mask"]), 49)
            self.assertGreaterEqual(ex["depth"], 3)
            self.assertLessEqual(ex["depth"], 10)

            grid_2d = [ex["grid"][r * w : (r + 1) * w] for r in range(h)]
            starts = [(r, c) for r in range(h) for c in range(w) if grid_2d[r][c] == START]
            goals = [(r, c) for r in range(h) for c in range(w) if grid_2d[r][c] == GOAL]
            self.assertEqual(len(starts), 1)
            self.assertEqual(len(goals), 1)

            path = _bfs_shortest_path(grid_2d, starts[0], goals[0])
            self.assertIsNotNone(path)
            assert path is not None
            self.assertEqual(len(path) - 1, ex["depth"])
            # Mask has exactly len(path) active cells and never marks walls
            self.assertEqual(sum(ex["path_mask"]), len(path))
            for idx, m in enumerate(ex["path_mask"]):
                if m == 1:
                    self.assertNotEqual(ex["grid"][idx], WALL)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestTier2AndTier3PyTorch(unittest.TestCase):
    def test_maze_model_modes_and_wavefront(self):
        torch.manual_seed(0)
        ds = generate_maze_dataset(num_samples=4, grid_size=7, min_path_len=2, max_path_len=8, seed=1)
        grids = torch.tensor([ex["grid"] for ex in ds], dtype=torch.long)
        masks = torch.tensor([ex["path_mask"] for ex in ds], dtype=torch.long)

        for mode in ("fixed", "pondernet", "residual_only", "random_probe", "jgar_dir", "jgar_fd", "jgar_full"):
            cfg = JGARGridMazeConfig(grid_size=7, d_model=24, n_heads=4, d_ff=48, max_steps=3, mode=mode)
            model = JGARGridMazeModel(cfg)
            out = model(grids, record_per_cell_sensitivity=(mode in ("jgar_dir", "jgar_fd")))
            losses = compute_maze_loss(out, masks, cfg, kl_weight_override=0.01)
            losses["loss"].backward()
            self.assertTrue(torch.isfinite(losses["loss"]).item(), f"Non-finite maze loss for {mode}")
            self.assertEqual(out.final_logits.shape, (4, 49, 2))
            if mode in ("jgar_dir", "jgar_fd"):
                self.assertEqual(len(out.per_cell_kappa), 3)
                self.assertEqual(out.per_cell_kappa[0].shape, (4, 49))

    def test_lm_strict_causality_with_jvp_and_fd_probes(self):
        """Critical scientific check: per-token JVP/FD diagnostics must NOT leak future tokens!"""
        torch.manual_seed(0)
        for mode in ("jgar_dir", "jgar_fd", "residual_only", "pondernet", "fixed"):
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
            )
            model = JGARLanguageModel(cfg)
            model.eval()

            x1 = torch.randint(0, 32, (2, 10))
            x2 = x1.clone()
            # Mutate future tokens [6..9] and confirm outputs/halting at positions [0..5] are IDENTICAL
            x2[:, 6:] = (x2[:, 6:] + 7) % 32

            out1 = model(x1)
            out2 = model(x2)
            self.assertTrue(
                torch.allclose(out1.final_logits[:, :6], out2.final_logits[:, :6], atol=1e-5),
                f"Causality leak in logits for mode={mode}",
            )
            self.assertTrue(
                torch.allclose(out1.expected_steps[:, :6], out2.expected_steps[:, :6], atol=1e-5),
                f"Causality leak in halting depth for mode={mode}",
            )

    def test_tier2_and_tier3_cli_smoke(self):
        # Fast Tier 2 maze smoke run
        maze_res = run_maze_experiment(
            mode="jgar_fd",
            seed=0,
            grid_size=7,
            id_min_path=2,
            id_max_path=6,
            ood_min_path=7,
            ood_max_path=10,
            train_size=12,
            eval_size=6,
            epochs=2,
            kl_warmup_epochs=1,
            batch_size=6,
            d_model=16,
            n_heads=2,
            max_steps=3,
            ood_max_steps=4,
            device_str="cpu",
        )
        self.assertIn("`jgar_fd`", format_maze_markdown([maze_res]))
        self.assertIsNotNone(maze_res["sample_wavefront"])

        # Fast Tier 3 synthetic LM smoke run
        tr, va, vocab, tok = load_lm_tokens("synthetic", max_train_tokens=2048, max_val_tokens=512)
        lm_res = run_lm_experiment(
            mode="jgar_dir",
            seed=0,
            train_stream=tr,
            val_stream=va,
            vocab_size=vocab,
            tokenizer=tok,
            dataset_name="synthetic",
            d_model=24,
            n_heads=4,
            d_ff=48,
            seq_len=16,
            n_prelude_layers=1,
            n_recurrent_layers=1,
            max_steps=3,
            train_steps=3,
            kl_warmup_steps=1,
            eval_batches=2,
            batch_size=4,
            device_str="cpu",
        )
        self.assertIn("`jgar_dir`", format_lm_markdown([lm_res]))
        self.assertGreater(lm_res["val"]["perplexity"], 1.0)


if __name__ == "__main__":
    unittest.main()
