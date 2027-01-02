"""Unit tests for the CUDA confirmatory runner, Tier 1 gated mode, and statistical analyzer.

Pure-Python math/statistics/counterbalance tests run with stdlib only (no PyTorch).
PyTorch tests execute fast on CPU in CI and verify exact Jacobian vs JVP vs direct-G FD
agreement, Track E state parity, and Tier 1 v0.2 gated logging.
"""

from __future__ import annotations

import collections
import json
import tempfile
import unittest
from pathlib import Path

from scripts import analyze_cuda_confirmatory as analyzer
from scripts import run_cuda_systems_bench as sys_bench
from scripts.train_tier1 import run_single_experiment

try:
    import torch

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestCudaConfirmatoryPurePython(unittest.TestCase):
    def test_cyclic_order_latin_square_balance(self):
        cfgs = sys_bench.DT_CONFIGS
        n = len(cfgs)
        orders = [sys_bench.cyclic_order(cfgs, "test-tag", r) for r in range(2 * n)]
        for order in orders:
            self.assertCountEqual(order, cfgs)
        for pos in range(n):
            counts = collections.Counter(order[pos] for order in orders)
            self.assertEqual(set(counts.values()), {2})

    def test_empirical_breakeven_matches_eq12(self):
        # 8 base steps at 1ms each = 8ms; 4 probes (cadence 2) adding 1.5ms each = 14ms
        # => c_probe = 1.5, alpha = 0.75, break-even = 1 / 1.75 = 4/7
        res = sys_bench.empirical_breakeven(base_ms=8.0, probe_ms=14.0, total_steps=8, n_probes=4, cadence=2)
        self.assertAlmostEqual(res["c_probe_emp"], 1.5, places=6)
        self.assertAlmostEqual(res["alpha_emp"], 0.75, places=6)
        self.assertAlmostEqual(res["breakeven_ratio_emp"], 1.0 / 1.75, places=6)

    def test_bootstrap_and_exact_wilcoxon_and_paired_stats(self):
        # Exact textbook Wilcoxon check: 6 strictly positive diffs -> W=0, two-sided p = 2 / 2^6 = 1/32
        w, p = analyzer.wilcoxon_signed_rank_p([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        self.assertEqual(w, 0.0)
        self.assertAlmostEqual(p, 2.0 / 64.0, places=9)

        # Symmetric zero-mean differences -> p = 1.0
        _, p_sym = analyzer.wilcoxon_signed_rank_p([1.0, -1.0, 2.0, -2.0])
        self.assertAlmostEqual(p_sym, 1.0, places=9)

        # Deterministic bootstrap CI
        ci1 = analyzer.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=2000, seed=7)
        ci2 = analyzer.bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], n_resamples=2000, seed=7)
        self.assertEqual(ci1, ci2)
        self.assertLess(ci1[0], 3.0)
        self.assertGreater(ci1[1], 3.0)

        # Full paired test with clear positive effect
        pt = analyzer.paired_full_test(
            [90.0, 92.0, 91.0, 93.0, 94.0, 95.0],
            [80.0, 81.0, 82.0, 83.0, 82.0, 84.0],
            seeds=[15, 16, 17, 18, 19, 20],
            direction="+",
            target_delta=5.0,
        )
        self.assertEqual(pt["verdict"], "supported")
        self.assertEqual(pt["wins"], 6)
        self.assertLess(pt["p_t_two_sided"], 0.001)
        self.assertAlmostEqual(pt["p_wilcoxon_two_sided"], 2.0 / 64.0, places=9)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestCudaConfirmatoryPyTorch(unittest.TestCase):
    def test_train_tier1_gated_v2_and_rayleigh_logging(self):
        res = run_single_experiment(
            task="pointer_chase",
            mode="jgar_v2_fd",
            seed=15,
            epochs=1,
            train_size=16,
            eval_size=8,
            batch_size=8,
            lr=1e-3,
            d_model=16,
            n_heads=2,
            max_steps=3,
            ood_max_steps=4,
            probe_cadence=1,
            hutchinson_probes=1,
            detach_diagnostics=True,
            kl_beta=0.05,
            prior_lambda=0.35,
            device_str="cpu",
            controller_type="gated",
        )
        self.assertEqual(res["controller_type"], "gated")
        self.assertEqual(len(res["id"]["trajectory_kappa"]), 3)
        self.assertEqual(len(res["id"]["trajectory_rayleigh"]), 3)
        self.assertIsNone(res["peak_cuda_memory_mb"])

    def test_systems_bench_smoke_cpu_and_exact_jacobian_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke"
            rc = sys_bench.main(["--out", str(out_dir), "--device", "cpu", "--smoke"])
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "systems_summary.json").read_text())
            self.assertIn("study_2a_dt_scaling", summary)
            self.assertIn("study_2a_exact_jacobian", summary)
            self.assertIn("study_2b_track_e_cuda", summary)
            self.assertTrue(summary["study_2b_track_e_cuda"]["all_parity_ok"])

            # Verify exact materialized Jacobian agrees with exact JVP to < 1e-4 and direct-G FD to < 1e-2
            jac_row = summary["study_2a_exact_jacobian"][0]
            self.assertEqual(jac_row["status"], "ok")
            self.assertLess(jac_row["kappa_jvp_vs_jac_abs_err"], 1e-4)
            self.assertLess(jac_row["rho_jvp_vs_jac_abs_err"], 1e-4)
            self.assertLess(jac_row["kappa_fd_vs_jac_abs_err"], 1e-2)

            # Verify analyzer renders end-to-end report cleanly on synthetic rows + systems JSON
            def _mk_row(mode: str, seed: int, acc: float, rho: float, steps: float):
                by_d = {str(k): {"count": 10.0, "accuracy": acc, "mean_steps": steps} for k in (1, 2, 3, 4)}
                split = {
                    "accuracy": acc,
                    "mean_steps": steps,
                    "depth_spearman": rho,
                    "eval_ms_per_example": 0.1,
                    "by_depth": by_d,
                    "trajectory_delta": [0.5, 0.2, 0.1],
                    "trajectory_kappa": [1.0, 0.5, 0.2],
                    "trajectory_rayleigh": [-0.3, -0.1, -0.05],
                }
                return {
                    "mode": mode,
                    "controller_type": "gated" if mode not in ("fixed", "pondernet") else "concat",
                    "seed": seed,
                    "params": 50000,
                    "train_seconds": 1.0,
                    "peak_cuda_memory_mb": None,
                    "config": {"controller_type": "gated"},
                    "id": split,
                    "ood": split,
                }

            fake_rows = []
            for s in (15, 16, 17):
                for m, acc in (
                    ("fixed", 0.8),
                    ("pondernet", 0.7),
                    ("residual_only", 0.75),
                    ("random_probe", 0.72),
                    ("jgar_dir", 0.73),
                    ("jgar_v2_dir", 0.76),
                    ("jgar_v2_fd", 0.77),
                ):
                    fake_rows.append(_mk_row(m, s, acc + 0.01 * (s - 15), 0.5, 4.0))
            t1_path = Path(tmp) / "t1.json"
            t1_path.write_text(json.dumps(fake_rows))
            out_md = Path(tmp) / "RESULTS.md"
            out_tests = Path(tmp) / "tests.json"
            rc2 = analyzer.main(
                [
                    "--tier1-json",
                    str(t1_path),
                    "--systems-json",
                    str(out_dir / "systems_summary.json"),
                    "--out-md",
                    str(out_md),
                    "--out-tests-json",
                    str(out_tests),
                ]
            )
            self.assertEqual(rc2, 0)
            md_text = out_md.read_text()
            self.assertIn("Study 1: Tier 1 `pointer_chase`", md_text)
            self.assertIn("Study 2: NVIDIA RTX 4090 CUDA Systems", md_text)


if __name__ == "__main__":
    unittest.main()
