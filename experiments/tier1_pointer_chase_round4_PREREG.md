# Pre-registration: Tier 1 pointer_chase, round 4 (90 epochs, 15 seeds)

This file was written and committed **before** any round-4 training run. The hypotheses, n, thresholds and decision rule below are fixed. (Content is as specified in the round-4 brief; only typos and formatting are fixed, plus the power numbers that the brief required to be computed before the runs.)

Branch: `t3/tier1-round4-h1-15seeds`, from `main` = `8228b3445de039acfdf9bc27e47373f8b90b4103` (PR #7). The training code (`code/jgar/`, `code/scripts/train_tier1.py`) is byte-identical to `dc0c59a`: `git diff dc0c59a HEAD -- code/jgar code/scripts/train_tier1.py` is empty.

## Context
PR #7 (`8228b34`) compared 90 vs 30 epochs on pointer_chase N=8 with n=5 seeds.
- **Supported:** adaptive k=3 rose by +19.5 ± 7.0 pp and k=4 by +10.6 ± 8.1 pp.
- **Unresolved at n=5:**
  - **P1, `fixed` T=6:** k=3 +9.9 ± 24.2 pp, k=4 +7.1 ± 22.2 pp.
  - **P2, `fixed` stall rate:** 3/5 → 2/5.
- **JGAR H1/H2:** not separable from `random_probe`. `random_probe` gained the most (ID +22.7 ± 19.5 pp).

Round 4 raises n to 15 seeds (0–14) at the same 90-epoch config and tests two things.

**Decision rule for everything:** a prediction is supported only if its 95% Student-t interval (paired per seed) excludes zero in the predicted direction. A mean inside the interval is "not resolved", never a win. If the interval excludes zero in the opposite direction, it is reported as "contradicted".

## Seeds and reuse
- **Reused unchanged:** seeds 0–4 at 90 epochs and at 30 epochs, from `experiments/tier1_pointer_chase_epochs90_5seed.json` and `experiments/tier1_pointer_chase_halt_v02_5seed.json`.
- **New:** seeds 5–14.
- **n is fixed at 15** for the 90-epoch comparisons, and at 15 for the `fixed` 30-vs-90 comparison.
- No optional stopping, no extra seeds added after seeing results, and no other epoch counts in the primary analysis.
- If the result is underpowered, say so and propose a new pre-registered round.

## Part A. `fixed` T=6, 90 vs 30 epochs, n=15 (P1/P2 from PR #7)
- **P1:** `fixed` k=3 accuracy and k=4 accuracy are higher at 90 than at 30 epochs. Supported only if the paired 90−30 interval excludes zero (positive), separately for k=3 and for k=4; report each.
- **P2:** the `fixed` stall rate (ID < 85%, the same threshold as PR #6/#7) is lower at 90 than at 30.
  - Test: per-seed stalled indicator (1/0), paired difference 90−30 over 15 seeds. Supported only if the 95% t-interval excludes zero (negative).
  - Also report the counts n/15 and an exact McNemar p, descriptively, not as the rule.
- **New runs needed:** `fixed` at 30 epochs for seeds 5–14 (10 runs, ~4 min), plus the 90-epoch arm below.

## Part B. H1/H2 vs `random_probe` at 90 epochs, n=15 (seeds 0–14)
- **Compute-match note.** `random_probe` has the same probe machinery with a random direction. Per-seed train time in PR #7 was:

  | Mode | s / seed |
  |---|---:|
  | `random_probe` | 64.9 |
  | `jgar_dir` | 174.9 |
  | `jgar_fd` | 87.5 |
  | `jgar_hutch` | 176.5 |
  | `jgar_full` | 289.6 |

  Report mean steps E[T] too. **Predeclared:** if |ΔE[T]| > 0.25 steps for a pair, state that the pair is not compute-matched in steps.
- **H1 (primary):** pooled JGAR (the mean of `jgar_dir`, `jgar_fd`, `jgar_hutch`, `jgar_full` within each seed) has higher ID accuracy than `random_probe`. Paired Δ = pooled JGAR − `random_probe` per seed, n=15. Supported only if the interval excludes zero (positive).
- **H2 (primary):** the same pooling for depth Spearman ρ (ID). Supported only if the interval excludes zero (positive).
- **Secondary (labelled as such):** each of the four JGAR modes vs `random_probe` and vs `residual_only`, on ID, k=3, k=4, OOD, ρ and E[T]. Roughly 5% of that many tests will exclude zero by chance, and there is no multiplicity correction.

### Power (computed before any new run, from PR #7's n=5 data at 90 epochs only)
Per-seed paired Δ = pooled JGAR − `random_probe`, seeds 0–4, from `tier1_pointer_chase_epochs90_5seed.json`:

| Metric | Per-seed Δ (s0..s4) | Mean | Paired SD | 95% half-width at n=5 |
|---|---|---:|---:|---:|
| ID accuracy (pp) | +7.08, −49.83, −31.54, +18.13, −41.88 | −19.61 | **30.36** | 37.70 |
| depth ρ | −0.066, −0.351, −0.124, +0.081, −0.552 | −0.202 | **0.250** | 0.310 |

The required n for 80% power (two-sided α = 0.05) iterates n = ((t₀.₉₇₅,ₙ₋₁ + t₀.₈₀,ₙ₋₁) · SD / Δ)² to a fixed point, with exact Student-t quantiles (`compare_tier1_arms.t_critical`):

| Target | Required n | Projected 95% half-width at n=15 (same SD) |
|---|---:|---:|
| Δ = 5 pp ID | **292** | ±16.8 pp |
| Δ = 0.10 ρ | **51** | ±0.138 |

**Pre-declared consequence:** n = 15 is expected to be underpowered for both targets. After the runs, report the achieved 95% half-width at n=15. If it exceeds 5 pp (ID) or 0.10 (ρ), any non-significant H1/H2 result is labelled an **underpowered null**, with the n it would take, never "no effect". n stays at 15 regardless.

## Part C (exploratory; run only after arms C-fix, A and B are finished, analysed, committed and pushed)
- **Runs:** 180 vs 90 epochs, seeds 0–4, modes `fixed`, `pondernet`, `random_probe`, `jgar_fd` (20 runs, ~46 min).
- **Prediction:** adaptive k=3 and k=4 accuracy (the mean of `pondernet`, `random_probe`, `jgar_fd` within seed) is still rising, paired 180−90. Supported only if the 95% interval excludes zero (positive).
- Also report OOD (k=5–8) and whether the OOD dip grows.
- The whole of Part C is **exploratory**.

## Arms and order
All arms:
- `pointer_chase` N=8; train 3500 / eval 600; batch 64; lr 3e-3.
- `max_steps` 6, `ood_max_steps` 10, `kl_beta` 0.05, `prior_lambda` 0.35.
- default `--task-loss halt`, no KL warmup, `--device cpu`, 4 threads.
- sequential runs, no early stopping, no mid-run eval.

The arms, in order:
0. **Reproducibility check:** re-run `fixed` seed 0 at 90 epochs on this branch and confirm it matches the PR #7 JSON exactly (bit-identical eval metrics and `train_log`). If it is not bit-identical, stop and report before running anything else.
1. **Arm C-fix:** `fixed` only, `--epochs 30`, seeds 5–14 (10 runs).
2. **Arm A:** all 8 modes, `--epochs 90`, seeds 5–9 (40 runs, ~82 min).
3. **Arm B:** all 8 modes, `--epochs 90`, seeds 10–14 (40 runs, ~82 min).
4. **Part C arm:** last, as above.
