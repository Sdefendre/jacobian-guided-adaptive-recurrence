# Pre-registration: Tier 2 Maze (7×7) v0.2 `gated` J_G Confirmatory Study (15 Fresh Seeds)

This file is written and committed **before** running any seed in `3–17`. Hypotheses, sample size ($n = 15$ fresh seeds), controls, thresholds, and decision rules are fixed below.

## Context & Engineering Upgrade

In Issue #5 (`experiments/tier2_maze_v2_gated.json`, 3 pilot seeds `0–2`), balanced dual-branch gating (`--controller-type gated`, `logit(h) + logit(LN(diag))`) with v0.2 residual-operator probes ($J_G = J_F - I$: identity-free $\kappa_G$ and signed Rayleigh contraction $\rho_G$) led both capacity-matched controls (`160,622` params each) across all three Tier 2 Maze metrics:

| Mode (Issue #5 Pilot, seeds `0–2`) | ID Exact (%) | OOD Exact (%) | Mean Steps $\bar{T}$ | Depth Spearman $\rho$ |
|---|---:|---:|---:|---:|
| `gated` `residual_only` | 91.1 ± 1.0 | 14.7 ± 0.4 | 3.93 ± 0.11 | +0.639 ± 0.012 |
| `gated` `random_probe` | 92.1 ± 0.8 | 17.6 ± 5.7 | 3.91 ± 0.14 | +0.630 ± 0.067 |
| `gated` `jgar_v2_fd` | **93.1 ± 2.2** | **18.2 ± 6.9** | 3.92 ± 0.10 | **+0.691 ± 0.144** |

Issue #5 also uncovered a late-step `~0.10` `fp32` cancellation floor in naive `(F(h + η·û) - F(h))/η - û`. Prior to this study, we added `residual_jacobian_direct_fd()` (`(G(h + η·û) - G(h))/η` with scale-aware $\eta = 5\times 10^{-4}\max(1, \|h\|_2)$ on `RecurrentTransformerBlock.residual_update`), eliminating the cancellation floor to `< 1e-4` against exact `torch.func.jvp` at zero extra forward cost (verified by unit test `test_direct_g_fd_eliminates_fp32_cancellation_floor`), while leaving `RecurrentTransformerBlock.forward` byte-identical for all other modes.

## Seeds & Zero-Reuse Rule

- **Fresh seeds only:** `3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17` (**$n = 15$**).
- Pilot seeds `0–2` from Issue #5 are **never** pooled into any confirmatory test (avoids selection bias and reflects the direct-$G$ FD upgrade cleanly).
- **$n$ is fixed at 15.** No optional stopping, no extra seeds added after inspecting outcomes, and no hyperparameter changes after committing this PREREG.

## Decision Rule (Identical to Tier 1 Round 4)

Every prediction is tested via the **paired per-seed two-sided 95% Student-$t$ confidence interval** ($\text{df} = 14$, $t_{0.975, 14} = 2.1448$):
- **Supported:** 95% interval strictly excludes zero in the predicted direction (`> 0`).
- **Not resolved:** 95% interval contains zero. (If achieved 95% half-width exceeds the pre-declared target $\Delta$, explicitly label as **underpowered null**; otherwise **null within target margin**.)
- **Contradicted:** 95% interval strictly excludes zero in the opposite direction (`< 0`).

**Compute-match rule (pre-declared):** Report paired $\Delta\bar{T}$ (ID expected steps) for every pair. If $|\Delta\bar{T}| > 0.25$ steps, explicitly flag that pair as **not compute-matched in steps**.

## Primary Pre-Registered Hypotheses ($n = 15$ Fresh Seeds, `gated` Controller)

All three modes have identical architecture and exact parameter count (`160,622` params) and receive identical data splits and model initialization per seed:
- **H1a (Primary — Accuracy vs. Random Probe):** `jgar_v2_fd` achieves higher ID exact-match accuracy than `random_probe` ($\Delta = \text{jgar\_v2\_fd} - \text{random\_probe} > 0$, target margin $\Delta = 1.5\text{ pp}$).
- **H1b (Primary — Accuracy vs. Residual-Only):** `jgar_v2_fd` achieves higher ID exact-match accuracy than `residual_only` ($\Delta = \text{jgar\_v2\_fd} - \text{residual\_only} > 0$, target margin $\Delta = 2.0\text{ pp}$).
- **H2a (Primary — Difficulty Alignment vs. Random Probe):** `jgar_v2_fd` achieves higher ID depth Spearman $\rho(\mathbb{E}[T], d^*)$ than `random_probe` ($\Delta > 0$, target margin $\Delta = 0.07$).
- **H2b (Primary — Difficulty Alignment vs. Residual-Only):** `jgar_v2_fd` achieves higher ID depth Spearman $\rho$ than `residual_only` ($\Delta > 0$, target margin $\Delta = 0.10$).

*(Note on multiplicity: H1a/H1b/H2a/H2b are reported individually at unadjusted 95% CIs and we also note whether any supported primary survives Holm-Bonferroni across the 4 primary tests.)*

## Secondary & Diagnostic Quantities (Explicitly Labelled Secondary)

- **OOD exact-match accuracy** (paths `9–14`, $T_{\max}^{\text{ood}} = 14$): paired $\Delta$ vs. `random_probe` and `residual_only` (note: pilot OOD SD was ~6.5–7.4 pp, so $n = 15$ is only powered for $\Delta \ge 5\text{ pp}$).
- **ID cell-level accuracy** and **mean steps $\bar{T}$** (compute-match check).
- **Direct-$G$ FD cancellation-floor verification:** Report step-wise $\kappa_G^{(t)}$ and signed $\rho_G^{(t)}$ trajectories across steps `1–8` on seeds `3–17` to verify $\kappa_G^{(8)}$ resolves cleanly below the old `~0.10` `fp32` cancellation floor (matching Issue #5's exact JVP `0.047` scale).

## Pre-Run Power Analysis (From Issue #5 Pilot Seeds `0–2` Only)

Computed before running any fresh seed using `analyze_tier1_round4.required_n` and exact Student-$t$ quantiles (`compare_tier1_arms.t_critical`):

| Comparison & Metric | Pilot Mean (s0..s2) | Pilot Paired SD | Projected 95% HW at $n=15$ | 80% Power Required $n$ |
|---|---:|---:|---:|---|
| `jgar_v2_fd − random_probe` ID exact (pp) | +1.00 | **1.44** | **±0.80 pp** | $n=10$ ($\Delta=1.5\text{ pp}$), $n=6$ ($\Delta=2.0\text{ pp}$) |
| `jgar_v2_fd − random_probe` Depth $\rho$ | +0.061 | **0.082** | **±0.045** | $n=13$ ($\Delta=0.07$), $n=8$ ($\Delta=0.10$) |
| `jgar_v2_fd − random_probe` OOD exact (pp) | +0.60 | 6.50 | ±3.60 pp | $n=16$ ($\Delta=5.0\text{ pp}$) |
| `jgar_v2_fd − residual_only` ID exact (pp) | +2.00 | **2.08** | **±1.15 pp** | $n=17$ ($\Delta=1.5\text{ pp}$), $n=11$ ($\Delta=2.0\text{ pp}$) |
| `jgar_v2_fd − residual_only` Depth $\rho$ | +0.052 | 0.147 | ±0.082 | $n=19$ ($\Delta=0.10$), $n=37$ ($\Delta=0.07$) |
| `jgar_v2_fd − residual_only` OOD exact (pp) | +3.53 | 7.36 | ±4.07 pp | $n=19$ ($\Delta=5.0\text{ pp}$) |

*Caveat:* Pilot SDs are estimated from $n = 3$ seeds and have wide uncertainty; achieved half-widths at $n = 15$ will be audited directly against the pre-declared targets above.

## Exact Run Configuration & Command

All runs execute sequentially and uncontended on Apple M4 Pro MPS GPU with identical Issue #5 hyperparameters:

```bash
PYTHONPATH=code .venv/bin/python code/scripts/train_tier2_maze.py \
  --modes residual_only,random_probe,jgar_v2_fd \
  --controller-type gated \
  --seeds 3-17 \
  --grid-size 7 --id-min-path 2 --id-max-path 8 --ood-min-path 9 --ood-max-path 14 \
  --train-size 4000 --eval-size 500 --epochs 28 --kl-warmup-epochs 6 \
  --batch-size 64 --lr 2e-3 --d-model 128 --n-heads 4 \
  --max-steps 8 --ood-max-steps 14 --kl-beta 0.03 --prior-lambda 0.22 \
  --device mps \
  --output-json experiments/tier2_maze_v2_round2_15seed.json
```

Analysis command (run after completion):

```bash
PYTHONPATH=code .venv/bin/python code/scripts/analyze_tier2_maze_round2.py \
  --input-json experiments/tier2_maze_v2_round2_15seed.json \
  --out-md experiments/tier2_maze_v2_round2_report.md \
  --out-fig experiments/tier2_maze_v2_round2_tests.png \
  --out-tests-json experiments/tier2_maze_v2_round2_per_seed_tests.json
```
