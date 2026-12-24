"""Unit tests for JGAR Tier 1 benchmarks and mathematical JVP identities."""

from __future__ import annotations

import math
import random
import unittest

from jgar.tasks import (
    generate_carry_addition_dataset,
    generate_parity_dataset,
    generate_pointer_chasing_dataset,
)
from scripts.train_tier1 import (
    build_task_splits,
    format_markdown_table,
    kl_beta_schedule,
    run_single_experiment,
    spearman_rank_corr,
)

try:
    import torch
    from jgar.model import JGARConfig, JGARTransformer, compute_jgar_loss
    from jgar.probes import (
        amortized_power_iteration_step,
        directional_contraction_jvp,
        finite_difference_jvp,
        hutchinson_frobenius_jvp,
    )

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestSyntheticTasks(unittest.TestCase):
    def test_parity_exactness_and_depth(self):
        ds = generate_parity_dataset(num_samples=50, seq_len=16, min_active_bits=2, max_active_bits=12, seed=7)
        self.assertEqual(len(ds), 50)
        for ex in ds:
            self.assertEqual(len(ex["tokens"]), 16)
            active = [t for t in ex["tokens"] if t != 0]
            self.assertEqual(len(active), ex["depth"])
            expected_parity = sum(t - 1 for t in active) % 2
            self.assertEqual(ex["label"], expected_parity)

    def test_carry_addition_stratification(self):
        ds = generate_carry_addition_dataset(num_samples=60, num_digits=6, target_carry_min=0, target_carry_max=6, seed=11)
        self.assertEqual(len(ds), 60)
        seen_depths = set()
        for ex in ds:
            toks = ex["tokens"]
            self.assertEqual(len(toks), 13)
            self.assertEqual(toks[6], 10)
            a_val = int("".join(str(d) for d in toks[:6]))
            b_val = int("".join(str(d) for d in toks[7:]))
            self.assertEqual(ex["label"], int(a_val + b_val >= 10**6))
            self.assertGreaterEqual(ex["depth"], 0)
            self.assertLessEqual(ex["depth"], 6)
            seen_depths.add(ex["depth"])
        self.assertGreaterEqual(len(seen_depths), 4)

    def test_pointer_chasing_exactness(self):
        ds = generate_pointer_chasing_dataset(num_samples=40, num_nodes=12, min_hops=1, max_hops=6, seed=13)
        for ex in ds:
            perm = ex["tokens"][:12]
            sep = ex["tokens"][12]
            start = ex["tokens"][13]
            hops = ex["tokens"][14] - 12
            self.assertEqual(sep, 12)
            self.assertEqual(hops, ex["depth"])
            cur = start
            for _ in range(hops):
                cur = perm[cur]
            self.assertEqual(ex["label"], cur)


class TestPurePythonMathIdentities(unittest.TestCase):
    """Verify Proposition 1 & Hutchinson Frobenius identity without external libraries."""

    def test_hutchinson_unbiasedness_on_known_matrix(self):
        # J = diag(0.5, 1.2, 0.8, 0.3) -> ||J||_F^2 = 0.25 + 1.44 + 0.64 + 0.09 = 2.42
        diag = [0.5, 1.2, 0.8, 0.3]
        true_frob_sq = sum(x * x for x in diag)
        rng = random.Random(1234)
        k_samples = 4000
        est = 0.0
        for _ in range(k_samples):
            v = [1.0 if rng.random() < 0.5 else -1.0 for _ in diag]
            jv = [d * vi for d, vi in zip(diag, v)]
            est += sum(x * x for x in jv)
        est /= k_samples
        # For a diagonal matrix, Rademacher Hutchinson is actually EXACT!
        self.assertAlmostEqual(est, true_frob_sq, places=6)

    def test_directional_contraction_on_linear_contraction(self):
        # Linear map F(h) = A h + b with A = diag(0.6, 0.6, 0.6) -> kappa == 0.6
        alpha = 0.6
        h = [2.0, -1.0, 0.5]
        h_next = [alpha * x + 1.0 for x in h]
        delta_h = [hn - hi for hn, hi in zip(h_next, h)]
        norm_dh = math.sqrt(sum(d * d for d in delta_h))
        u_hat = [d / norm_dh for d in delta_h]
        # Exact JVP = A * u_hat
        jvp_vec = [alpha * u for u in u_hat]
        kappa = math.sqrt(sum(x * x for x in jvp_vec))
        self.assertAlmostEqual(kappa, alpha, places=6)

    def test_spearman_rank_corr_and_splits(self):
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [10, 20, 30, 40]), 1.0, places=6)
        self.assertAlmostEqual(spearman_rank_corr([1, 2, 3, 4], [40, 30, 20, 10]), -1.0, places=6)
        self.assertEqual(spearman_rank_corr([1, 1, 1], [1, 2, 3]), 0.0)
        for task in ("parity", "carry_add", "pointer_chase"):
            tr, idev, oodev, vocab, ncls, seq_len = build_task_splits(task, 20, 10, seed=0)
            self.assertEqual(len(tr), 20)
            self.assertEqual(len(idev), 10)
            self.assertEqual(len(oodev), 10)
            self.assertGreater(vocab, 0)
            self.assertGreater(ncls, 1)
            self.assertEqual(len(tr[0]["tokens"]), seq_len)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TestPyTorchJGAR(unittest.TestCase):
    def test_jvp_matches_analytic_jacobian(self):
        torch.manual_seed(0)
        mat = torch.randn(8, 8)
        bias = torch.randn(8)
        step_fn = lambda h: h @ mat.T + bias

        h = torch.randn(3, 8)
        delta_h = step_fn(h) - h
        kappa = directional_contraction_jvp(step_fn, h, delta_h)

        # Analytic check: || mat @ u_hat ||_2
        u_hat = delta_h / delta_h.norm(dim=1, keepdim=True)
        expected = (u_hat @ mat.T).norm(dim=1)
        self.assertTrue(torch.allclose(kappa, expected, atol=1e-5))

        # Finite-difference proxy check
        kappa_fd = finite_difference_jvp(step_fn, h, step_fn(h), delta_h, step_size=1e-3)
        self.assertTrue(torch.allclose(kappa_fd, expected, atol=1e-2))

        # Hutchinson RMS singular value check (high K)
        nu_est = hutchinson_frobenius_jvp(step_fn, h, num_probes=64)
        true_rms = math.sqrt((mat.pow(2).sum().item()) / 8.0)
        self.assertAlmostEqual(nu_est.mean().item(), true_rms, delta=0.2)

        # Amortized power iteration check
        q = torch.randn_like(h)
        for _ in range(15):
            sigma, q = amortized_power_iteration_step(step_fn, h, q)
        true_smax = torch.linalg.matrix_norm(mat, ord=2).item()
        self.assertAlmostEqual(sigma.mean().item(), true_smax, delta=0.05)

    def test_all_controller_modes_forward_and_backward(self):
        torch.manual_seed(42)
        modes = [
            "jgar_dir",
            "jgar_hutch",
            "jgar_full",
            "jgar_fd",
            "residual_only",
            "random_probe",
            "pondernet",
            "fixed",
        ]
        tokens = torch.randint(0, 16, (2, 10))
        targets = torch.randint(0, 2, (2,))
        for mode in modes:
            cfg = JGARConfig(
                vocab_size=16,
                num_classes=2,
                d_model=32,
                n_heads=4,
                d_ff=64,
                max_seq_len=16,
                max_steps=4,
                mode=mode,
                probe_cadence=2,
            )
            model = JGARTransformer(cfg)
            out = model(tokens)
            losses = compute_jgar_loss(out, targets, cfg)
            losses["loss"].backward()
            self.assertTrue(torch.isfinite(losses["loss"]).item(), f"Non-finite loss for {mode}")
            self.assertEqual(out.final_logits.shape, (2, 2))

    def test_tier1_training_harness_smoke(self):
        rows = []
        for mode in ("residual_only", "jgar_dir"):
            res = run_single_experiment(
                task="carry_add",
                mode=mode,
                seed=0,
                epochs=1,
                train_size=16,
                eval_size=8,
                batch_size=8,
                lr=1e-3,
                d_model=16,
                n_heads=2,
                max_steps=3,
                ood_max_steps=4,
                probe_cadence=2,
                hutchinson_probes=1,
                detach_diagnostics=True,
                kl_beta=0.01,
                prior_lambda=0.3,
                device_str="cpu",
            )
            rows.append(res)
            self.assertGreaterEqual(res["id"]["accuracy"], 0.0)
            self.assertLessEqual(res["id"]["accuracy"], 1.0)
            self.assertEqual(len(res["id"]["trajectory_kappa"]), 3)
        md = format_markdown_table(rows)
        self.assertIn("`jgar_dir`", md)
        self.assertIn("`residual_only`", md)

    def test_kl_weight_override_matches_default(self):
        torch.manual_seed(0)
        cfg = JGARConfig(vocab_size=6, num_classes=3, d_model=16, n_heads=2, d_ff=32, max_seq_len=5, max_steps=3, mode="jgar_dir", kl_beta=0.05)
        model = JGARTransformer(cfg)
        out = model(torch.randint(0, 6, (4, 5)))
        targets = torch.randint(0, 3, (4,))
        base = compute_jgar_loss(out, targets, cfg)
        same = compute_jgar_loss(out, targets, cfg, kl_weight_override=0.05)
        zero = compute_jgar_loss(out, targets, cfg, kl_weight_override=0.0)
        self.assertTrue(torch.allclose(base["loss"], same["loss"]))
        self.assertTrue(torch.allclose(zero["loss"], zero["task_loss"]))

    def test_tier1_kl_warmup_harness_smoke(self):
        res = run_single_experiment(
            task="pointer_chase", mode="jgar_fd", seed=0, epochs=2, train_size=16, eval_size=8, batch_size=8,
            lr=1e-3, d_model=16, n_heads=2, max_steps=3, ood_max_steps=4, probe_cadence=1, hutchinson_probes=1,
            detach_diagnostics=True, kl_beta=0.05, prior_lambda=0.35, device_str="cpu", kl_warmup_epochs=2.0,
        )
        log = res["train_log"]
        self.assertEqual(len(log), 2)
        self.assertEqual(log[0]["kl_beta_start"], 0.0)
        self.assertAlmostEqual(log[1]["kl_beta_end"], 0.05 * 3.0 / 4.0)
        self.assertTrue(res["kl_schedule"]["enabled"])


    def test_task_loss_objectives(self):
        import torch.nn.functional as F

        torch.manual_seed(0)
        base = dict(vocab_size=6, num_classes=3, d_model=16, n_heads=2, d_ff=32, max_seq_len=5, max_steps=3, kl_beta=0.0)
        tokens = torch.randint(0, 6, (4, 5))
        targets = torch.randint(0, 3, (4,))
        for mode in ("pondernet", "jgar_dir", "fixed"):
            losses = {}
            for obj in ("halt", "uniform", "mix"):
                torch.manual_seed(1)
                cfg = JGARConfig(mode=mode, task_loss=obj, uniform_weight=0.5, **base)
                out = JGARTransformer(cfg)(tokens)
                losses[obj] = compute_jgar_loss(out, targets, cfg)
                ce = F.cross_entropy(
                    out.step_logits.reshape(-1, 3), targets.unsqueeze(1).expand(4, 3).reshape(-1), reduction="none"
                ).view(4, 3)
                halt = (out.halting_probs * ce).sum(1).mean()
                uni = ce.mean()
                self.assertTrue(torch.allclose(losses[obj]["halt_task_loss"], halt))
                self.assertTrue(torch.allclose(losses[obj]["uniform_task_loss"], uni))
                if mode == "fixed" or obj == "halt":
                    expected = halt
                elif obj == "uniform":
                    expected = uni
                else:
                    expected = halt + 0.5 * uni
                self.assertTrue(torch.allclose(losses[obj]["task_loss"], expected), (mode, obj))
            if mode == "fixed":  # fixed ignores the task-loss flag
                self.assertTrue(torch.allclose(losses["halt"]["loss"], losses["uniform"]["loss"]))

    def test_tier1_step_accuracy_diagnostic(self):
        res = run_single_experiment(
            task="pointer_chase", mode="pondernet", seed=0, epochs=1, train_size=16, eval_size=8, batch_size=8,
            lr=1e-3, d_model=16, n_heads=2, max_steps=3, ood_max_steps=4, probe_cadence=1, hutchinson_probes=1,
            detach_diagnostics=True, kl_beta=0.05, prior_lambda=0.35, device_str="cpu", task_loss="mix",
        )
        self.assertEqual(len(res["id"]["step_accuracy"]), 3)
        self.assertEqual(len(res["ood"]["step_accuracy"]), 4)
        for d in res["id"]["by_depth"].values():
            self.assertEqual(len(d["step_accuracy"]), 3)
        self.assertEqual(res["task_loss"]["type"], "mix")
        self.assertIn("uniform_task_loss", res["train_log"][0])

    def test_early_stop_final_step_preserves_probability_mass(self):
        torch.manual_seed(0)
        cfg = JGARConfig(
            vocab_size=16,
            num_classes=2,
            d_model=16,
            n_heads=2,
            d_ff=32,
            max_seq_len=8,
            max_steps=3,
            mode="jgar_dir",
            halting_threshold=0.5,
        )
        model = JGARTransformer(cfg).eval()
        with torch.no_grad():
            for p in model.controller.parameters():
                p.zero_()
            # Trigger halting threshold only on the final step t == t_max - 1 via step_frac channel.
            model.controller.net[0].weight[0, -1] = 10.0
            model.controller.net[0].bias[0] = -6.5
            model.controller.net[2].weight[0, 0] = 1.0
            model.controller.net[2].bias[0] = -1.5

        tokens = torch.randint(0, 16, (2, 8))
        out_early = model(tokens, early_stop=True)
        out_full = model(tokens, early_stop=False)
        self.assertTrue(torch.allclose(out_early.halting_probs.sum(dim=1), torch.ones(2), atol=1e-6))
        self.assertTrue(torch.allclose(out_early.halting_probs, out_full.halting_probs, atol=1e-6))
        self.assertTrue((out_early.expected_steps <= cfg.max_steps + 1e-6).all().item())


    def test_jacobian_stability_penalty_backpropagates_to_block(self):
        torch.manual_seed(0)
        tokens = torch.randint(0, 16, (2, 8))
        targets = torch.randint(0, 2, (2,))
        cfg = JGARConfig(
            vocab_size=16,
            num_classes=2,
            d_model=16,
            n_heads=2,
            d_ff=32,
            max_seq_len=8,
            max_steps=4,
            mode="jgar_hutch",
            probe_cadence=2,
            jac_gamma=0.5,
            jac_max_nu=0.0,
        )
        model = JGARTransformer(cfg)
        out = model(tokens)
        losses = compute_jgar_loss(out, targets, cfg)
        self.assertTrue(losses["jac_loss"].requires_grad)
        losses["jac_loss"].backward()
        block_grad_norm = sum(
            p.grad.abs().sum().item() for p in model.block.parameters() if p.grad is not None
        )
        self.assertGreater(block_grad_norm, 0.0)

        # Full composite loss backward also succeeds and zero jac_gamma keeps nu_f detached.
        model.zero_grad()
        out2 = model(tokens)
        compute_jgar_loss(out2, targets, cfg)["loss"].backward()

        cfg_no_jac = JGARConfig(
            vocab_size=16, num_classes=2, d_model=16, n_heads=2, d_ff=32, max_seq_len=8, max_steps=3, mode="jgar_hutch", jac_gamma=0.0
        )
        out_no_jac = JGARTransformer(cfg_no_jac)(tokens)
        self.assertFalse(any(t.requires_grad for t in out_no_jac.diagnostics["nu_f"]))


class TestKLWarmupSchedule(unittest.TestCase):
    def test_default_is_constant(self):
        for step in (0, 5, 1000):
            self.assertEqual(kl_beta_schedule(step, 55, 0.05), 0.05)

    def test_linear_ramp_then_hold(self):
        spe = 55
        self.assertEqual(kl_beta_schedule(0, spe, 0.05, warmup_epochs=10), 0.0)
        self.assertAlmostEqual(kl_beta_schedule(5 * spe, spe, 0.05, warmup_epochs=10), 0.025)
        self.assertAlmostEqual(kl_beta_schedule(10 * spe, spe, 0.05, warmup_epochs=10), 0.05)
        self.assertAlmostEqual(kl_beta_schedule(29 * spe, spe, 0.05, warmup_epochs=10), 0.05)

    def test_delay_then_ramp(self):
        spe = 10
        self.assertEqual(kl_beta_schedule(99, spe, 0.05, warmup_epochs=5, delay_epochs=10), 0.0)
        self.assertAlmostEqual(kl_beta_schedule(100, spe, 0.05, warmup_epochs=5, delay_epochs=10), 0.0)
        self.assertAlmostEqual(kl_beta_schedule(125, spe, 0.05, warmup_epochs=5, delay_epochs=10), 0.025)
        self.assertAlmostEqual(kl_beta_schedule(100, spe, 0.05, warmup_epochs=0, delay_epochs=10), 0.05)



class TestCompareTier1Arms(unittest.TestCase):
    def test_t_critical_matches_tables(self):
        from scripts.compare_tier1_arms import t_critical

        for df, ref in ((1, 12.706), (4, 2.776), (10, 2.228), (30, 2.042)):
            self.assertAlmostEqual(t_critical(df), ref, places=3)

    def test_missing_depths_do_not_crash(self):
        from scripts.compare_tier1_arms import depth_table, paired_table

        def row(mode, seed, depths, acc):
            by_depth = {str(k): {"count": 1.0, "accuracy": acc, "mean_steps": 2.0} for k in depths}
            split = {"accuracy": acc, "mean_steps": 2.0, "depth_spearman": 0.0, "by_depth": by_depth}
            return {"mode": mode, "seed": seed, "train_seconds": 1.0, "id": split, "ood": dict(split)}

        arm_a = {"jgar_fd": {0: row("jgar_fd", 0, (1, 3, 4), 0.5), 1: row("jgar_fd", 1, (1, 2, 4), 0.6)}}
        arm_b = {"jgar_fd": {0: row("jgar_fd", 0, (1, 3, 4), 0.7), 1: row("jgar_fd", 1, (1, 2, 4), 0.8)}}
        arms = {"a": arm_a, "b": arm_b}
        table = depth_table(arms)
        self.assertIn("k=2", table)
        self.assertIn("k=3", table)
        paired = paired_table(arms, "a", "b")
        # k=3 present in only one seed -> no interval; k=4 present in both seeds -> interval.
        self.assertIn("| — |", paired)
        self.assertIn("+20.0 ± 0.0 (2/2) |", paired)

    def test_readout_tables_with_and_without_step_accuracy(self):
        from scripts.compare_tier1_arms import paired_table, readout_table

        def row(seed, acc, readout):
            by_depth = {
                str(k): {"count": 1.0, "accuracy": acc, "mean_steps": 2.0, **({"step_accuracy": [0.1, readout]} if readout is not None else {})}
                for k in (1, 2, 3, 4)
            }
            split = {"accuracy": acc, "mean_steps": 2.0, "depth_spearman": 0.0, "by_depth": by_depth}
            return {"mode": "pondernet", "seed": seed, "train_seconds": 1.0, "id": split, "ood": dict(split)}

        old = {"pondernet": {0: row(0, 0.5, None), 1: row(1, 0.5, None)}}
        base = {"pondernet": {0: row(0, 0.5, 0.30), 1: row(1, 0.5, 0.40)}}
        new = {"pondernet": {0: row(0, 0.6, 0.50), 1: row(1, 0.6, 0.60)}}
        arms = {"old": old, "base": base, "new": new}
        table = readout_table(arms)
        self.assertNotIn("| old |", table)  # arms without step_accuracy are omitted
        self.assertIn("| `pondernet` | base | 35.0 ± 7.1 |", table)
        paired = paired_table(arms, "base", "new")
        self.assertIn("Final-step readout accuracy", paired)
        self.assertIn("+20.0 ± 0.0 (2/2)", paired)
        self.assertNotIn("Final-step readout", paired_table(arms, "old", "new"))

    def test_chance_accuracy_from_config(self):
        from scripts.compare_tier1_arms import chance_accuracy

        def arm(n):
            return {"pondernet": {0: {"config": {"num_classes": n}}}}

        self.assertAlmostEqual(chance_accuracy({"a": arm(8)}), 12.5)
        self.assertAlmostEqual(chance_accuracy({"a": arm(2), "b": arm(2)}), 50.0)
        self.assertIsNone(chance_accuracy({"a": arm(2), "b": arm(8)}))
        self.assertIsNone(chance_accuracy({"a": {"pondernet": {0: {}}}}))

    def test_grok_table_counts(self):
        from scripts.compare_tier1_arms import grok_table

        def r(acc):
            return {"id": {"accuracy": acc}}

        arms = {
            "a": {"fixed": {0: r(0.9), 1: r(0.5)}, "pondernet": {0: r(0.85), 1: r(0.84)}},
            "b": {"fixed": {0: r(0.99), 1: r(0.95)}, "pondernet": {0: r(0.2), 1: r(0.3)}},
        }
        table = grok_table(arms, 0.85)
        self.assertIn("| `fixed` | 1/2 | 2/2 |", table)
        self.assertIn("| `pondernet` | 1/2 | 0/2 |", table)
        self.assertIn("| **adaptive total** | **1/2** | **0/2** |", table)

    def test_load_arm_spec_merges_seed_split_files(self):
        import json as _json
        import tempfile
        from pathlib import Path as _Path

        from scripts.compare_tier1_arms import load_arm_spec

        with tempfile.TemporaryDirectory() as d:
            a, b, c = (_Path(d) / n for n in ("a.json", "b.json", "c.json"))
            a.write_text(_json.dumps([{"mode": "fixed", "seed": 0}, {"mode": "jgar_fd", "seed": 0}]))
            b.write_text(_json.dumps([{"mode": "fixed", "seed": 6}, {"mode": "fixed", "seed": 5}]))
            c.write_text(_json.dumps([{"mode": "fixed", "seed": 5}]))
            arm = load_arm_spec(f"{a}+{b}")
            self.assertEqual(list(arm["fixed"]), [0, 5, 6])
            self.assertEqual(list(arm["jgar_fd"]), [0])
            self.assertEqual(list(load_arm_spec(str(a))["fixed"]), [0])  # single path unchanged
            with self.assertRaises(ValueError):
                load_arm_spec(f"{b}+{c}")  # duplicate (fixed, 5)


class TestRound4Analysis(unittest.TestCase):
    def test_paired_ci_and_verdict(self):
        from scripts.analyze_tier1_round4 import paired_ci, verdict

        m, hw, n = paired_ci([1.0, 2.0, 3.0])
        self.assertAlmostEqual(m, 2.0)
        self.assertAlmostEqual(hw, 4.302652729911275 * 1.0 / 3 ** 0.5, places=6)
        self.assertEqual(n, 3)
        self.assertEqual(verdict(2.0, 1.0, +1), "supported")
        self.assertEqual(verdict(-2.0, 1.0, +1), "contradicted")
        self.assertEqual(verdict(0.5, 1.0, +1), "not resolved")
        self.assertEqual(verdict(-2.0, 1.0, -1), "supported")

    def test_mcnemar_exact(self):
        from scripts.analyze_tier1_round4 import mcnemar_exact

        self.assertAlmostEqual(mcnemar_exact(3, 0), 0.25)
        self.assertAlmostEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(5, 5), 1.0)
        self.assertAlmostEqual(mcnemar_exact(6, 1), 2 * (1 + 7) / 128)

    def test_required_n_matches_prereg(self):
        from scripts.analyze_tier1_round4 import required_n

        self.assertEqual(required_n(30.364, 5.0), 292)
        self.assertEqual(required_n(0.250, 0.10), 51)

    def test_parts_on_synthetic_rows(self):
        from scripts.analyze_tier1_round4 import part_a, part_b, part_c

        def row(acc, rho=0.0, steps=4.0):
            by_depth = {str(k): {"accuracy": acc} for k in (1, 2, 3, 4)}
            return {"id": {"accuracy": acc, "depth_spearman": rho, "mean_steps": steps, "by_depth": by_depth},
                    "ood": {"accuracy": 0.3}}

        seeds = [0, 1, 2]
        e30 = {"fixed": {0: row(0.5), 1: row(0.6), 2: row(0.9)}}
        e90 = {
            "fixed": {0: row(0.9), 1: row(0.95), 2: row(0.99)},
            **{m: {s: row(0.6 + 0.01 * s, 0.5, 4.2) for s in seeds} for m in ("jgar_dir", "jgar_fd", "jgar_hutch", "jgar_full")},
            "random_probe": {s: row(0.5 + 0.02 * s, 0.4, 4.0) for s in seeds},
            "residual_only": {s: row(0.55, 0.45, 4.1) for s in seeds},
            "pondernet": {s: row(0.5, 0.4, 4.0) for s in seeds},
        }
        a = part_a(e30, e90, seeds)
        self.assertIn("**P1** k=3 accuracy", a)
        self.assertIn("2/3 stalled at 30 epochs → 0/3 at 90 epochs", a)
        b = part_b(e90, seeds)
        self.assertIn("**H1** ID accuracy", b)
        self.assertIn("of 48 secondary intervals exclude zero", b)
        c = part_c(e90, e90, seeds)
        self.assertIn("adaptive k=3 (prediction)", c)
        with self.assertRaises(ValueError):
            part_b({"jgar_dir": {}}, seeds)

    def test_export_paired_tests_and_rows(self):
        from scripts.export_tier1_round4 import paired_tests, per_run_rows

        def row(acc, rho=0.0, steps=4.0):
            by_depth = {str(k): {"accuracy": acc} for k in (1, 2, 3, 4)}
            return {"id": {"accuracy": acc, "depth_spearman": rho, "mean_steps": steps, "by_depth": by_depth},
                    "ood": {"accuracy": 0.3}, "train_seconds": 1.0}

        seeds = [0, 1, 2]
        e30 = {"fixed": {0: row(0.5), 1: row(0.6), 2: row(0.9)}}
        e90 = {
            "fixed": {0: row(0.9), 1: row(0.95), 2: row(0.99)},
            **{m: {s: row(0.6 + 0.01 * s, 0.5, 4.2) for s in seeds} for m in ("jgar_dir", "jgar_fd", "jgar_hutch", "jgar_full")},
            "random_probe": {s: row(0.5 + 0.02 * s, 0.4, 4.0) for s in seeds},
            "pondernet": {s: row(0.5, 0.4, 4.0) for s in seeds},
        }
        t = paired_tests(e30, e90, seeds, e180=e90, c_seeds=seeds)
        self.assertEqual(t["A_stall"]["per_seed_diff"], [-1.0, -1.0, 0.0])
        self.assertEqual(t["A_k3"]["n"], 3)
        for got, want in zip(t["B_ID"]["per_seed_diff"], [0.1, 0.09, 0.08]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(t["B_ID"]["verdict"], "supported")
        self.assertEqual(t["B_E[T]"]["verdict"], "descriptive")
        self.assertEqual(t["C_k3"]["per_seed_diff"], [0.0, 0.0, 0.0])
        rows = per_run_rows({"e30": e30, "e90": e90})
        self.assertEqual(len(rows), 3 + 3 * 7)
        self.assertEqual(rows[0]["mode"], "fixed")
        self.assertEqual(rows[0]["stalled"], 1.0)
        from scripts.export_tier1_round4 import arm_summary_md

        md = arm_summary_md({"e30": e30}, {"e30": seeds})
        self.assertIn("| `fixed` | 3 | 66.7 ± ", md)
        self.assertIn("| 2/3 |", md)


if __name__ == "__main__":
    unittest.main()
