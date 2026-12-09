# Pre-registration: Tier 3 WikiText-2 Byte-Level Causal LM v0.2 `gated` J_G Confirmatory Study (15 Fresh Seeds)

This file is written and committed **before** running any seed in `3–17`. Hypotheses, sample size ($n = 15$ fresh seeds), controls, thresholds, and decision rules are fixed below.

## Context

In Issue #5 (`experiments/tier3_lm_v2_gated.json`, 3 pilot seeds `0–2`), replacing v0.1 `concat` with balanced dual-branch gating (`--controller-type gated`, `logit(h) + logit(LN(diag))`) improved WikiText-2 byte-level validation perplexity across all three adaptive modes (`11.64 → 11.27`), and `jgar_v2_fd` showed two distinct empirical signals:

| Mode (Issue #5 Pilot, seeds `0–2`, 2,173,676 params) | Val PPL ↓ | Mean Steps $\bar{T}$ | $\rho(\mathbb{E}[T_i], \text{surp})$ | $\rho(\kappa_i, \text{surp})$ | Eval tok/s |
|---|---:|---:|---:|---:|---:|
| `gated` `residual_only` | 11.27 ± 0.07 | 2.87 ± 0.03 | -0.082 ± 0.039 | 0.000 ± 0.000 | 59,594 |
| `gated` `random_probe` | 11.27 ± 0.07 | 2.89 ± 0.02 | -0.069 ± 0.034 | +0.009 ± 0.006 | 58,172 |
| `gated` `jgar_v2_fd` | **11.27 ± 0.04** | **2.43 ± 0.76** | **+0.114 ± 0.308** | **-0.276 ± 0.098** | 34,292 |

Notice that:
1. Per-token residual sensitivity $\kappa_G$ exhibited a strong, consistent negative correlation with token surprisal across all 3 pilot seeds (`-0.210, -0.389, -0.230`; 7× stronger magnitude than v0.1 $\kappa_F$ at `-0.038`).
2. `jgar_v2_fd` was the only `gated` mode with positive mean $\rho(\mathbb{E}[T_i], \text{surp}) = +0.114$ and reduced mean steps (`2.43` vs `2.87`), driven by Seed 0 entering a low-step high-alignment regime (`11.26 PPL`, `1.56` steps, `ρ = +0.469`) while Seeds 1–2 remained near `2.84–2.90` steps (`ρ = -0.048, -0.080`).

Following Tier 2 Maze Round 2's well-powered null (Issue #10), Tier 3 WikiText-2 is the **sole remaining empirical tier** from our protocol where v0.2 `gated` $J_G$ has not yet been tested at confirmatory sample size. All `jgar_v2_fd` runs here use the zero-cancellation direct-$G$ FD probe (`residual_jacobian_direct_fd`, commit `751830f`) verified strictly causal and matching exact `torch.func.jvp` in unit tests.

## Seeds & Zero-Reuse Rule

- **Fresh seeds only:** `3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17` (**$n = 15$**).
- Pilot seeds `0–2` from Issue #5 are **never** pooled into any confirmatory test.
- **$n$ is fixed at 15.** No optional stopping, no extra seeds added after inspecting outcomes, and no hyperparameter changes after committing this PREREG.

## Decision Rule (Identical to Tier 1 Round 4 & Tier 2 Round 2)

Every hypothesis is evaluated via the **paired per-seed two-sided 95% Student-$t$ confidence interval** ($\text{df} = 14$, $t_{0.975, 14} = 2.1448$):
- **Supported:** 95% interval strictly excludes zero in the pre-specified direction.
- **Contradicted:** 95% interval strictly excludes zero in the opposite direction.
- **Not resolved:** 95% interval contains zero — sub-labelled **underpowered null** if the achieved 95% half-width exceeds the pre-declared target $\Delta$, or **null within target margin** if achieved half-width $\le$ target $\Delta$.

**Compute-match rule (pre-declared):** Report paired $\Delta\bar{T}$ for every pair. If $|\Delta\bar{T}| > 0.25$ steps, explicitly flag that pair as **not compute-matched in steps**.

## Primary Pre-Registered Hypotheses ($n = 15$ Fresh Seeds, `gated` Controller)

All three modes have identical parameter count (`2,173,676` params) and receive identical token streams, batch order, and model initialization per seed:

- **H1a (Val PPL vs. Random Probe, direction `−`):** `jgar_v2_fd` achieves lower validation perplexity than `random_probe` ($\Delta = \text{jgar\_v2\_fd} - \text{random\_probe} < 0$, target margin $\Delta = 0.10$ PPL).
- **H1b (Val PPL vs. Residual-Only, direction `−`):** `jgar_v2_fd` achieves lower validation perplexity than `residual_only` ($\Delta < 0$, target margin $\Delta = 0.10$ PPL).
- **H2a (Compute-Surprisal Alignment vs. Random Probe, direction `+`):** `jgar_v2_fd` achieves higher per-token $\rho(\mathbb{E}[T_i], \text{surprisal})$ than `random_probe` ($\Delta > 0$, target margin $\Delta = 0.15$).
- **H2b (Compute-Surprisal Alignment vs. Residual-Only, direction `+`):** `jgar_v2_fd` achieves higher per-token $\rho(\mathbb{E}[T_i], \text{surprisal})$ than `residual_only` ($\Delta > 0$, target margin $\Delta = 0.15$).
- **H3 (Intrinsic Per-Token Sensitivity Signal vs. Random Probe, direction `−`):** `jgar_v2_fd`'s per-token $\kappa_G$ exhibits a reproducible negative rank correlation with token surprisal relative to `random_probe` ($\Delta\rho(\kappa_i, \text{surp}) < 0$, target margin $\Delta = 0.10$).

*(Multiplicity note: all 5 primary tests are reported individually with exact two-sided $p$-values AND audited with Holm-Bonferroni at $\alpha = 0.05$.)*

## Secondary & Diagnostic Quantities (Explicitly Labelled Secondary)

- **Mean expected steps $\Delta\bar{T}$** (compute-match check) and count of "low-step regime" seeds ($\bar{T} < 2.2$, as observed in pilot Seed 0) across all 3 modes.
- **Validation NLL**, **train tok/s**, and **eval tok/s**.
- **15-seed mean step-wise trajectories** $\kappa_G^{(t)}$ and signed Rayleigh contraction $\rho_G^{(t)}$ across steps `1–6` verifying Proposition 2's strictly negative contractive damping ($\rho_G < 0$) and dynamic range.

## Pre-Run Power Analysis (From Issue #5 Pilot Seeds `0–2` Only)

Computed before running any fresh seed using `analyze_tier1_round4.required_n` and exact Student-$t$ quantiles (`compare_tier1_arms.t_critical`):

| Comparison & Metric | Pilot Mean (s0..s2) | Pilot Paired SD | Projected 95% HW at $n=15$ | 80% Power Required $n$ |
|---|---:|---:|---:|---|
| `jgar_v2_fd − random_probe` Val PPL | +0.000 | **0.070** | **±0.039 PPL** | $n=6$ ($\Delta=0.10$), $n=18$ ($\Delta=0.05$) |
| `jgar_v2_fd − residual_only` Val PPL | +0.003 | **0.072** | **±0.040 PPL** | $n=6$ ($\Delta=0.10$), $n=19$ ($\Delta=0.05$) |
| `jgar_v2_fd − random_probe` $\rho(\mathbb{E}[T_i], \text{surp})$ | +0.182 | 0.310 | ±0.172 | $n=21$ ($\Delta=0.20$), $n=36$ ($\Delta=0.15$) |
| `jgar_v2_fd − residual_only` $\rho(\mathbb{E}[T_i], \text{surp})$ | +0.196 | 0.320 | ±0.177 | $n=22$ ($\Delta=0.20$), $n=38$ ($\Delta=0.15$) |
| `jgar_v2_fd − random_probe` $\rho(\kappa_i, \text{surp})$ | -0.285 | **0.100** | **±0.056** | $n=10$ ($\Delta=0.10$), $n=6$ ($\Delta=0.15$) |
| `jgar_v2_fd − random_probe` Mean Steps $\bar{T}$ (sec.) | -0.454 | 0.757 | ±0.419 | $n=20$ ($\Delta=0.50$), $n=74$ ($\Delta=0.25$) |

*Pre-declared power expectation:* **H1a, H1b, and H3 are well-powered** at $n = 15$; **H2a and H2b** may be mildly underpowered if seed-to-seed regime jumps keep SD near `~0.31` (in which case a null with HW $> 0.15$ will be labelled an *underpowered null*, never "no effect").

## Exact Run Configuration & Command

All 45 runs execute sequentially and uncontended on Apple M4 Pro MPS GPU with identical Issue #5 hyperparameters (~40 min total):

```bash
PYTHONPATH=code .venv/bin/python code/scripts/train_tier3_lm.py \
  --dataset wikitext2 --tokenizer byte \
  --modes residual_only,random_probe,jgar_v2_fd \
  --controller-type gated \
  --seeds 3-17 \
  --d-model 256 --n-heads 8 --d-ff 768 --seq-len 128 \
  --n-prelude-layers 1 --n-recurrent-layers 2 --max-steps 6 \
  --train-steps 300 --kl-warmup-steps 150 --batch-size 32 --lr 6e-4 \
  --kl-beta 0.05 --prior-lambda 0.25 \
  --max-train-tokens 2000000 --max-val-tokens 150000 \
  --device mps \
  --output-json experiments/tier3_lm_v2_round2_15seed.json
```

Analysis command (run after completion):

```bash
PYTHONPATH=code .venv/bin/python code/scripts/analyze_tier3_lm_round2.py \
  --input-json experiments/tier3_lm_v2_round2_15seed.json \
  --out-md experiments/tier3_lm_v2_round2_report.md \
  --out-fig experiments/tier3_lm_v2_round2_tests.png \
  --out-tests-json experiments/tier3_lm_v2_round2_per_seed_tests.json
```
