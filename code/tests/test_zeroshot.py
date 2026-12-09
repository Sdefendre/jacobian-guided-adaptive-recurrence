"""Unit tests for Track A Zero-Shot Test-Time Stopping (pure-Python + PyTorch)."""

from __future__ import annotations

import math
import unittest

from jgar.zeroshot import (
    compute_frontier_auc,
    effective_core_passes_for_step,
    interpolate_frontier,
    stopping_steps_pure_python,
)

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestZeroShotPurePython(unittest.TestCase):
    def test_stopping_steps_and_inf_gating(self) -> None:
        scores = [
            [0.8, 0.4, 0.2, 0.1],
            [float("inf"), float("inf"), 0.3, 0.1],  # gated out at steps 1-2
            [0.9, 0.8, 0.7, 0.6],                    # never below 0.35 -> forced T=4
        ]
        self.assertEqual(stopping_steps_pure_python(scores, 0.35), [3, 3, 4])
        self.assertEqual(stopping_steps_pure_python(scores, 0.85), [1, 3, 2])
        self.assertEqual(stopping_steps_pure_python(scores, 0.05), [4, 4, 4])

    def test_effective_core_passes_accounting(self) -> None:
        # No probe (cadence=0): cost equals executed step
        self.assertEqual(effective_core_passes_for_step(1, 8, probe_cadence=0), 1.0)
        self.assertEqual(effective_core_passes_for_step(8, 8, probe_cadence=0), 8.0)
        # Cadence m=1: probe on steps 1..T-1, never on forced final step T
        self.assertEqual(effective_core_passes_for_step(1, 8, probe_cadence=1), 2.0)
        self.assertEqual(effective_core_passes_for_step(4, 8, probe_cadence=1), 8.0)
        self.assertEqual(effective_core_passes_for_step(7, 8, probe_cadence=1), 14.0)
        self.assertEqual(effective_core_passes_for_step(8, 8, probe_cadence=1), 15.0)
        # Cadence m=2: probes on 0-indexed steps {0, 2, 4, 6} for T=8
        self.assertEqual(effective_core_passes_for_step(1, 8, probe_cadence=2), 2.0)  # probed at t=0
        self.assertEqual(effective_core_passes_for_step(2, 8, probe_cadence=2), 3.0)  # probed at t=0 only
        self.assertEqual(effective_core_passes_for_step(3, 8, probe_cadence=2), 5.0)  # probed at t=0,2
        self.assertEqual(effective_core_passes_for_step(8, 8, probe_cadence=2), 12.0) # probed at t=0,2,4,6

    def test_interpolate_frontier_and_auc_exact(self) -> None:
        curve = [
            {"mean_steps": 1.0, "metric": 0.2},
            {"mean_steps": 3.0, "metric": 0.6},
            {"mean_steps": 5.0, "metric": 1.0},
        ]
        # Exact linear function y = 0.2 * x
        self.assertAlmostEqual(interpolate_frontier(curve, 2.0), 0.4, places=9)
        self.assertAlmostEqual(interpolate_frontier(curve, 4.0), 0.8, places=9)
        self.assertIsNone(interpolate_frontier(curve, 0.5))
        self.assertIsNone(interpolate_frontier(curve, 5.5))
        # Normalized trapezoidal AUC of y = 0.2*x over [2.0, 4.0] is 0.6
        self.assertAlmostEqual(compute_frontier_auc(curve, 2.0, 4.0), 0.6, places=9)
        self.assertIsNone(compute_frontier_auc(curve, 0.5, 4.0))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestZeroShotPyTorch(unittest.TestCase):
    def test_vectorized_pareto_matches_pure_python_with_inf(self) -> None:
        from jgar.zeroshot import evaluate_rule_pareto_curve

        scores = torch.tensor(
            [
                [0.9, 0.4, 0.2, 0.1],
                [float("inf"), 0.8, 0.3, 0.1],
                [0.5, 0.3, 0.2, 0.1],
                [0.95, 0.9, 0.85, 0.8],
            ],
            dtype=torch.float64,
        )
        vals = torch.tensor(
            [
                [0.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float64,
        )
        diff = torch.tensor([2.0, 3.0, 1.0, 4.0], dtype=torch.float64)
        res = evaluate_rule_pareto_curve(
            scores, vals, difficulty=diff, probe_cadence=1, target_budgets=(2.5,), auc_range=(2.0, 3.5), num_quantiles=25
        )
        # Verify every curve point matches pure-Python stopping_steps_pure_python
        scores_py = scores.tolist()
        vals_py = vals.tolist()
        for pt in res["curve"]:
            tau = pt["threshold"]
            st = stopping_steps_pure_python(scores_py, tau)
            exp_steps = sum(st) / len(st)
            exp_val = sum(vals_py[i][s - 1] for i, s in enumerate(st)) / len(st)
            exp_passes = sum(effective_core_passes_for_step(s, 4, probe_cadence=1) for s in st) / len(st)
            self.assertAlmostEqual(pt["mean_steps"], exp_steps, places=5)
            self.assertAlmostEqual(pt["metric"], exp_val, places=5)
            self.assertAlmostEqual(pt["mean_core_passes"], exp_passes, places=5)

    def test_maze_anytime_and_traces_smoke(self) -> None:
        from jgar.zeroshot import collect_maze_step_traces, train_anytime_maze_backbone

        model, meta = train_anytime_maze_backbone(
            seed=0,
            grid_size=5,
            id_min_path=2,
            id_max_path=4,
            ood_min_path=5,
            ood_max_path=6,
            train_size=16,
            eval_size=8,
            epochs=1,
            batch_size=8,
            d_model=32,
            n_heads=2,
            max_steps=4,
        )
        traces = collect_maze_step_traces(model, meta["id_x"], meta["id_y"], eval_steps=4, batch_size=8, seed=0)
        for key in (
            "exact",
            "cell_acc",
            "delta",
            "max_cell_delta",
            "entropy",
            "max_cell_entropy",
            "logit_kl",
            "kappa_g",
            "rayleigh_g",
            "kappa_g_contractive",
            "kappa_g_smooth_rho",
            "max_cell_kappa_g",
            "kappa_g_rel",
            "random_exit",
            "oracle",
        ):
            self.assertEqual(tuple(traces[key].shape), (8, 4))

    def test_lm_anytime_and_causal_state_freeze_identity(self) -> None:
        from jgar.zeroshot import (
            collect_lm_step_traces,
            evaluate_lm_causal_state_freeze,
            train_anytime_lm_backbone,
        )

        torch.manual_seed(0)
        stream = torch.randint(0, 32, (2048,), dtype=torch.long)
        model, _ = train_anytime_lm_backbone(
            seed=0,
            train_stream=stream,
            vocab_size=32,
            d_model=32,
            n_heads=2,
            d_ff=64,
            seq_len=32,
            n_prelude_layers=1,
            n_recurrent_layers=1,
            max_steps=4,
            train_steps=2,
            batch_size=4,
        )
        traces = collect_lm_step_traces(model, stream, eval_batches=2, batch_size=4, seq_len=32, seed=0)
        self.assertEqual(tuple(traces["nll"].shape), (2 * 4 * 32, 4))

        # When threshold = -1e9 (never halt early), state-freeze must match final-step NLL exactly
        sf = evaluate_lm_causal_state_freeze(
            model, stream, rule="kappa_g", threshold=-1e9, eval_batches=2, batch_size=4, seq_len=32
        )
        self.assertAlmostEqual(sf["mean_steps"], 4.0, places=5)
        self.assertAlmostEqual(sf["nll"], float(traces["nll"][:, -1].mean().item()), places=5)

        # Also smoke-test intermediate threshold where some tokens genuinely freeze early
        med_tau = float(traces["kappa_g"][:, 1].median().item())
        sf_mid = evaluate_lm_causal_state_freeze(
            model, stream, rule="kappa_g", threshold=med_tau, eval_batches=2, batch_size=4, seq_len=32
        )
        self.assertGreater(sf_mid["mean_steps"], 1.0)
        self.assertLess(sf_mid["mean_steps"], 4.0)
        self.assertTrue(math.isfinite(sf_mid["perplexity"]))


if __name__ == "__main__":
    unittest.main()
