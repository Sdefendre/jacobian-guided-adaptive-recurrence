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

    def test_analyze_track_a_imports_without_matplotlib_and_computes_paired_tests(self) -> None:
        from scripts.analyze_track_a_zeroshot import compute_track_a_tests

        def _mk_rule(auc_s: float, m3: float, rho3: float = 0.2, auc_p: float = 0.8) -> dict:
            return {
                "auc_steps": auc_s,
                "auc_core_passes": auc_p,
                "auc_core_passes_m2": auc_p + 0.02,
                "at_budget": {"3.0": {"metric_at_steps": m3, "difficulty_spearman": rho3}},
                "curve": [{"mean_steps": 2.0, "metric": m3}, {"mean_steps": 5.0, "metric": m3}],
            }

        maze_rows = []
        lm_rows = []
        for s in range(1, 6):
            jitter = 0.002 * s
            maze_rows.append(
                {
                    "seed": s,
                    "id_rules": {
                        "fixed_step": _mk_rule(0.90 + jitter, 0.90 + jitter, 0.0),
                        "delta": _mk_rule(0.88 + jitter, 0.87 + jitter, -0.2),
                        "kappa_g": _mk_rule(0.91 + jitter, 0.90 + jitter, 0.1),
                        "max_cell_entropy": _mk_rule(0.94 + jitter, 0.94 + jitter, 0.5),
                        "entropy": _mk_rule(0.93 + jitter, 0.93 + jitter, 0.5),
                        "logit_kl": _mk_rule(0.92 + jitter, 0.92 + jitter, 0.4),
                        "max_cell_kappa_g": _mk_rule(0.91 + jitter, 0.90 + jitter, 0.1),
                        "kappa_g_smooth_rho": _mk_rule(0.91 + jitter, 0.90 + jitter, 0.1),
                    },
                }
            )
            lm_rows.append(
                {
                    "seed": s,
                    "rules": {
                        "fixed_step": _mk_rule(2.250 + jitter, 2.250 + jitter, 0.0, 2.250),
                        "delta": _mk_rule(2.255 + jitter, 2.255 + jitter, 0.1, 2.255),
                        "kappa_g": _mk_rule(2.245 + jitter, 2.245 + jitter, 0.0, 2.290),
                        "entropy": _mk_rule(2.290 + jitter, 2.290 + jitter, 0.5, 2.290),
                        "logit_kl": _mk_rule(2.244 + jitter, 2.244 + jitter, 0.1, 2.244),
                    },
                    "causal_state_freeze_at_3": {
                        "kappa_g": {"mean_steps": 3.0, "nll": 2.245 + jitter, "perplexity": math.exp(2.245 + jitter)}
                    },
                }
            )
        summary = compute_track_a_tests(maze_rows, lm_rows)
        self.assertEqual(summary["maze_seeds"], [1, 2, 3, 4, 5])
        self.assertEqual(summary["maze_primary"]["M1_kappa_vs_delta_T3"]["verdict"], "supported")
        self.assertEqual(summary["lm_primary"]["L3_kappa_vs_entropy_nll_auc"]["verdict"], "supported")
        self.assertIn("kappa_g", summary["lm_state_freeze_audit"])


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

    def test_track_a_resume_rejects_seeds_from_other_settings(self) -> None:
        import contextlib
        import io
        import json
        import tempfile
        from pathlib import Path

        from scripts.run_track_a_zeroshot import main

        def run(path: Path, seeds: str, epochs: int, steps: int = 8) -> None:
            with contextlib.redirect_stdout(io.StringIO()):
                main(
                    ["--benchmark", "maze", "--seeds", seeds, "--device", "cpu", "--train-size", "8", "--eval-size", "4"]
                    + ["--maze-epochs", str(epochs), "--maze-max-steps", str(steps), "--maze-output-json", str(path)]
                )

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "maze.json"
            run(path, "1", epochs=1)
            pilot = path.read_text()
            with self.assertRaisesRegex(ValueError, "epochs: saved 1, requested 2"):
                run(path, "1,2", epochs=2)
            self.assertEqual(path.read_text(), pilot)
            run(path, "1,2", epochs=1)
            self.assertEqual([r["seed"] for r in json.loads(path.read_text())], [1, 2])

            # Published rows carry no settings, but do record max_steps
            from scripts.run_track_a_zeroshot import load_resumable

            path.write_text(json.dumps([{"seed": 1, "max_steps": 8}]))
            self.assertEqual(len(load_resumable(path, {"max_steps": 8, "epochs": 25})), 1)
            with self.assertRaisesRegex(ValueError, "max_steps: saved 8, requested 6"):
                load_resumable(path, {"max_steps": 6})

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

    def test_lm_state_freeze_skips_forced_step_probes(self) -> None:
        from unittest.mock import patch

        from jgar.lm import JGARLanguageModel, JGARLMConfig
        from jgar.zeroshot import evaluate_lm_causal_state_freeze

        cfg = JGARLMConfig(
            vocab_size=8, d_model=8, n_heads=2, d_ff=16, max_seq_len=4,
            n_prelude_layers=0, n_recurrent_layers=1, mode="fixed",
        )
        model = JGARLanguageModel(cfg).eval()
        core = model.core
        stream = torch.arange(5)

        def run(rule: str, threshold: float):
            return evaluate_lm_causal_state_freeze(
                model, stream, rule, threshold, eval_batches=1, batch_size=1, seq_len=4
            )

        for depth in (1, 3):
            cfg.max_steps = depth
            expected = run("delta", -1.0)
            for rule in ("kappa_g", "kappa_g_rel", "abs_rayleigh_g"):
                with self.subTest(rule=rule, depth=depth):
                    with patch.object(core, "residual_update", wraps=core.residual_update) as calls:
                        self.assertEqual(run(rule, -1.0), expected)
                    self.assertEqual(calls.call_count, effective_core_passes_for_step(depth, depth, 1))

        # The first step still needs a probe if it can change the decision.
        cfg.max_steps = 3
        with patch.object(core, "residual_update", wraps=core.residual_update) as calls:
            self.assertEqual(run("kappa_g", math.inf)["mean_steps"], 1.0)
        self.assertEqual(calls.call_count, 2)

        cfg.max_steps = 1
        for rule in ("entropy", "logit_kl"):
            with patch.object(model.lm_head, "forward", wraps=model.lm_head.forward) as readout:
                self.assertEqual(run(rule, -1.0)["mean_steps"], 1.0)
            self.assertEqual(readout.call_count, 1)
        with self.assertRaisesRegex(ValueError, "Unsupported state-freeze rule"):
            run("typo", 0.0)


if __name__ == "__main__":
    unittest.main()
