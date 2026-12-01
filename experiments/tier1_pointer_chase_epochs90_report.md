# Tier 1 pointer_chase: 90 vs 30 training epochs

The pre-registration is in `tier1_pointer_chase_epochs90_PREREG.md` (commit `2557e85`, made before any 90-epoch run). The hypothesis, budget, threshold and decision rule below are unchanged from it.

**Hypothesis.** 30 epochs is too short for the recurrent core to learn 3–4-hop composition. **Predictions** for 90 epochs:
- **P1:** `fixed` T=6 k=3 and k=4 accuracy rise.
- **P2:** the `fixed` stall rate (ID < 85%) falls.
- **P3:** adaptive k=3,4 accuracy rises, if the bottleneck is optimisation time.

**Decision rule:** a prediction counts as supported only if its 95% t-interval excludes zero in the predicted direction.

## Setup
- **30-epoch arm:** `tier1_pointer_chase_halt_v02_5seed.json` from PR #6, reused unchanged. It is bit-identical on current `main` (`6b6937d`): pondernet and random_probe seed 0 reproduce every eval metric and the per-epoch `train_log`, and the training code is byte-identical to `dc0c59a`.
- **90-epoch arm:** `tier1_pointer_chase_epochs90_5seed.json`, the identical configuration except `--epochs 90`.
  - `pointer_chase` N=8, 8 modes, seeds 0–4.
  - train 3500 / eval 600, batch 64, lr 3e-3.
  - `max_steps` 6, `ood_max_steps` 10, `kl_beta` 0.05, `prior_lambda` 0.35.
  - default `--task-loss halt`, no warmup, no early stopping, no mid-run evaluation, no other epoch count.
- **Hardware:** Apple M4 Mac mini, `--device cpu`, PyTorch 2.15.0, 4 threads, sequential runs. Wall time was 4926 s (82 min) for the 40 runs. Code is at `33e9272`, `git_dirty` is false, and the training code is unchanged since `dc0c59a`.
- **Each 90-epoch run is an exact continuation of its 30-epoch run.** Epochs 0–29 of `train_log` are bit-identical in **40/40** runs; there is no LR schedule or warmup that depends on total epochs. Each paired Δ below is therefore the same training trajectory with 60 more epochs.

## Pre-registered predictions

| Prediction | 30 ep → 90 ep | Paired Δ (95% t, n=5 seeds) | Verdict |
|---|---|---:|---|
| **P1** `fixed` k=3 accuracy rises | 58.9% → 68.9% | +9.9 ± 24.2 pp (3/5 up) | **Not resolved.** Mean up, but driven by seed 0 (+44 pp); interval spans zero. |
| **P1** `fixed` k=4 accuracy rises | 57.9% → 65.0% | +7.1 ± 22.2 pp (3/5 up) | **Not resolved.** |
| **P2** `fixed` stall rate (ID < 85%) falls | 3/5 → 2/5 stalled | seed 0 grokked (65.8 → 92.0%); seeds 1 and 3 still stalled (49.8%, 49.7%) | **Directionally yes, by one seed.** n = 5 cannot resolve a change in rate. |
| **P3** adaptive k=3 accuracy rises (7 modes averaged within seed) | 30.9% → 50.3% | **+19.5 ± 7.0 pp (5/5 seeds up)** | **Supported** |
| **P3** adaptive k=4 accuracy rises | 34.2% → 44.8% | **+10.6 ± 8.1 pp (5/5 seeds up)** | **Supported** |

## Secondary results (adaptive modes averaged within seed, paired 90 − 30, n=5)

| Metric | 30 ep | 90 ep | Δ |
|---|---:|---:|---:|
| ID accuracy | 59.2% | 68.8% | **+9.6 ± 3.8 pp** (5/5) |
| OOD accuracy (k=5–8) | 30.8% | 29.0% | **−1.8 ± 1.0 pp** (0/5) |
| k=1 / k=2 accuracy | 99.6 / 71.8% | 99.7 / 80.3% | +0.2 ± 0.5 / **+8.5 ± 4.4 pp** |
| final-step readout k=3 | 30.5% | 49.9% | **+19.4 ± 7.4 pp** |
| final-step readout k=4 | 31.5% | 44.8% | **+13.3 ± 8.1 pp** |
| mean steps E[T] | 3.57 | 4.18 | **+0.62 ± 0.14** |
| depth Spearman ρ | −0.07 | **+0.61** | **+0.68 ± 0.17** (5/5) |
| E[T \| k] for k = 1/2/3/4 | 3.12 / 4.40 / 3.42 / 3.26 | 3.11 / 4.26 / **4.65 / 4.69** | k=3,4 now get the most steps |

- **Grokked runs (ID ≥ 85%):** `fixed` 2/5 → 3/5; adaptive 1/35 → **8/35**.
- **`fixed` itself:** ΔID +6.7 ± 13.8 pp (n.s.) and ΔOOD −2.8 ± 2.6 pp. Longer training slightly hurts OOD (k=5–8) for both `fixed` and the adaptive modes.
- **Gap to `fixed`** (fixed − adaptive, seed-level):

  | | 30 epochs | 90 epochs |
  |---|---:|---:|
  | ID | 12.4 ± 34.4 pp | 9.5 ± 34.2 pp |
  | k=3 | 28.1 ± 50.4 pp | 18.5 ± 48.2 pp |
  | k=4 | 23.6 ± 41.4 pp | 20.2 ± 51.3 pp |

  The means narrow, but the intervals are dominated by `fixed`'s bimodal seeds, so this is not resolved.

**Per-mode paired intervals.** 15 of 71 exclude zero; about 3.6 would by chance at 95%, and there is no multiplicity correction.
- **Depth ρ, 7 of the 15:** every adaptive mode's ρ rises, by +0.59 to +0.87.
- **Larger accuracy gains:**
  - `random_probe` ID: +22.7 ± 19.5 pp
  - `random_probe` k=3: +46.6 ± 39.2 pp
  - `random_probe` k=3 readout: +46.5 ± 37.4 pp
- **OOD losses:**
  - `fixed`: −2.8 ± 2.6 pp
  - `pondernet`: −2.5 ± 1.9 pp
  - `jgar_hutch`: −2.1 ± 1.8 pp
- **Against longer training:**
  - `jgar_dir` k=4: −4.3 ± 3.5 pp
  - `jgar_dir` k=4 readout: −2.9 ± 2.7 pp

## Mechanism: per-step readout (adaptive modes pooled)

At 90 epochs, each depth k first becomes solvable at recurrent step **k+1**:

| k | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 |
|---|---:|---:|---:|---:|---:|---:|
| 1 (30 ep → 90 ep) | 19.3 → 18.3 | **99.0 → 99.4** | 99.2 → 99.6 | 99.3 → 99.4 | 99.1 → 99.2 | 98.8 → 98.6 |
| 2 | 20.4 → 18.3 | 23.5 → 23.7 | **58.7 → 74.8** | 70.6 → 79.7 | 71.6 → 80.1 | 71.6 → 79.8 |
| 3 | 22.0 → 19.6 | 25.6 → 25.8 | 25.8 → 26.2 | **29.7 → 48.9** | 30.5 → 49.6 | 30.5 → 49.9 |
| 4 | 36.5 → 31.7 | 32.7 → 30.3 | 31.5 → 30.8 | 30.8 → 30.0 | **32.3 → 45.1** | 31.5 → 44.8 |

At 30 epochs the jump at t=4 for k=3 and at t=5 for k=4 had not yet formed; with 60 more epochs it appears. The recurrent core learns one more hop per step over training, deepest hops last. That is what the "optimisation time" hypothesis predicts, and it explains why loss re-weighting (PR #6) barely helped: the deep steps had not learned their hop yet, regardless of how much loss they received.

## Verdict
1. **The hypothesis is supported for the adaptive models (P3).** With 3× the training budget, adaptive k=3 accuracy rose by +19.5 ± 7.0 pp and k=4 by +10.6 ± 8.1 pp, both on all 5 seeds. ID accuracy rose by +9.6 ± 3.8 pp and grokked runs went from 1/35 to 8/35. Training time, not the objective (PR #6) or KL timing (PR #3), was the dominant limit on adaptive k=3,4 at 30 epochs.
2. **Not resolved for `fixed` (P1, P2).** Its k=3/k=4 means rose (+9.9 / +7.1 pp) and one more seed grokked, but n = 5 with a bimodal grok/stall outcome cannot resolve that. Two `fixed` seeds stay at about 50% ID even after 90 epochs.
3. **Depth alignment emerges with training.** Depth ρ goes from −0.07 to +0.61, and E[T|k] now rises with k through k=3,4. This holds for **every** halting mode, controls included (`random_probe` +0.77, `residual_only` +0.64), so it comes from learning the task, not from the Jacobian features.
4. **JGAR H1/H2 remain unsupported.** The JGAR variants are not separable from `random_probe` / `residual_only` at 90 epochs; the largest gain is `random_probe`'s. `jgar_full` barely moved: ΔID +1.2 ± 3.7 pp, Δk=3 +0.1 ± 5.4 pp.
5. **Cost and side effect.** Training is 3× longer. OOD (k=5–8) accuracy dips slightly, by −1.8 ± 1.0 pp for adaptive modes and −2.8 ± 2.6 pp for `fixed`.

## Suggested next experiments
- [ ] Rerun the JGAR-vs-controls comparison (H1/H2) at the 90-epoch budget with ≥10 seeds. Now that the backbone learns k=3,4 more often, controller differences may become resolvable.
- [ ] Find out why some seeds never grok: `fixed` seeds 1 and 3 stall at about 50% even at 90 epochs. Compare a curriculum over k, a learning-rate schedule, or intermediate-hop supervision.
- [ ] Track the OOD dip, which may be over-specialisation to the training depth range.

![comparison](tier1_pointer_chase_epochs90_compare.png)

![per-step readout](tier1_pointer_chase_epochs90_readout.png)

---

## Summary (mean ± SD over seeds)

| Mode | Arm | ID Acc (%) | OOD Acc (%) | Mean Steps (ID) | Depth ρ (ID) | Train s / seed |
|---|---|---:|---:|---:|---:|---:|
| `fixed` | 30 epochs (PR #6 baseline) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 21.1 |
| `fixed` | 90 epochs | 78.3 ± 26.3 | 25.3 ± 3.4 | 6.00 ± 0.00 | 0.000 ± 0.000 | 59.5 |
| `pondernet` | 30 epochs (PR #6 baseline) | 58.0 ± 10.9 | 30.7 ± 1.4 | 3.51 ± 0.24 | 0.036 ± 0.335 | 21.1 |
| `pondernet` | 90 epochs | 68.1 ± 19.4 | 28.2 ± 1.4 | 4.19 ± 0.05 | 0.625 ± 0.160 | 63.9 |
| `residual_only` | 30 epochs (PR #6 baseline) | 59.9 ± 15.9 | 30.9 ± 3.1 | 3.56 ± 0.17 | -0.235 ± 0.235 | 21.5 |
| `residual_only` | 90 epochs | 63.2 ± 16.2 | 28.5 ± 3.2 | 4.16 ± 0.11 | 0.635 ± 0.159 | 64.7 |
| `random_probe` | 30 epochs (PR #6 baseline) | 63.0 ± 4.4 | 29.5 ± 2.7 | 3.69 ± 0.26 | 0.077 ± 0.309 | 22.8 |
| `random_probe` | 90 epochs | 85.7 ± 18.0 | 30.1 ± 0.4 | 4.21 ± 0.12 | 0.767 ± 0.031 | 64.9 |
| `jgar_dir` | 30 epochs (PR #6 baseline) | 57.1 ± 9.5 | 31.9 ± 3.8 | 3.50 ± 0.24 | -0.132 ± 0.298 | 60.8 |
| `jgar_dir` | 90 epochs | 62.0 ± 13.3 | 29.3 ± 4.4 | 4.18 ± 0.12 | 0.529 ± 0.208 | 174.9 |
| `jgar_fd` | 30 epochs (PR #6 baseline) | 68.5 ± 19.0 | 31.5 ± 3.6 | 3.73 ± 0.32 | 0.005 ± 0.541 | 32.0 |
| `jgar_fd` | 90 epochs | 81.9 ± 24.8 | 28.4 ± 1.2 | 4.12 ± 0.20 | 0.636 ± 0.383 | 87.5 |
| `jgar_hutch` | 30 epochs (PR #6 baseline) | 53.7 ± 9.5 | 31.4 ± 3.9 | 3.60 ± 0.27 | -0.093 ± 0.276 | 65.1 |
| `jgar_hutch` | 90 epochs | 65.1 ± 21.6 | 29.3 ± 3.3 | 4.28 ± 0.19 | 0.586 ± 0.225 | 176.5 |
| `jgar_full` | 30 epochs (PR #6 baseline) | 54.1 ± 8.8 | 29.6 ± 2.4 | 3.38 ± 0.21 | -0.121 ± 0.264 | 96.8 |
| `jgar_full` | 90 epochs | 55.3 ± 7.2 | 29.3 ± 2.1 | 4.16 ± 0.12 | 0.506 ± 0.163 | 289.6 |

## Per-depth ID accuracy (mean E[T|k] in parentheses), mean over seeds

| Mode | Arm | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| `fixed` | 30 epochs (PR #6 baseline) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `fixed` | 90 epochs | 99.7% (6.00) | 78.6% (6.00) | 68.9% (6.00) | 65.0% (6.00) |
| `pondernet` | 30 epochs (PR #6 baseline) | 99.2% (3.00) | 71.4% (4.40) | 25.6% (3.23) | 34.7% (3.34) |
| `pondernet` | 90 epochs | 99.6% (3.08) | 85.2% (4.18) | 45.2% (4.71) | 42.6% (4.76) |
| `residual_only` | 30 epochs (PR #6 baseline) | 99.2% (3.20) | 68.0% (4.31) | 40.2% (3.66) | 31.7% (2.99) |
| `residual_only` | 90 epochs | 99.2% (3.04) | 73.6% (4.16) | 48.9% (4.75) | 31.0% (4.67) |
| `random_probe` | 30 epochs (PR #6 baseline) | 99.7% (3.11) | 88.2% (4.45) | 29.3% (3.69) | 33.0% (3.46) |
| `random_probe` | 90 epochs | 100.0% (3.14) | 97.8% (3.94) | 75.9% (4.79) | 68.9% (4.98) |
| `jgar_dir` | 30 epochs (PR #6 baseline) | 99.3% (3.18) | 70.5% (4.40) | 24.1% (3.22) | 34.2% (3.13) |
| `jgar_dir` | 90 epochs | 99.6% (3.15) | 75.5% (4.42) | 42.4% (4.57) | 29.9% (4.53) |
| `jgar_fd` | 30 epochs (PR #6 baseline) | 100.0% (3.12) | 85.6% (4.55) | 43.4% (3.64) | 44.3% (3.50) |
| `jgar_fd` | 90 epochs | 99.8% (3.10) | 86.8% (4.24) | 70.6% (4.37) | 69.9% (4.70) |
| `jgar_hutch` | 30 epochs (PR #6 baseline) | 99.7% (3.18) | 59.6% (4.58) | 26.4% (3.33) | 30.8% (3.29) |
| `jgar_hutch` | 90 epochs | 100.0% (3.20) | 75.4% (4.46) | 42.1% (4.68) | 43.9% (4.75) |
| `jgar_full` | 30 epochs (PR #6 baseline) | 99.7% (3.07) | 59.3% (4.11) | 27.1% (3.18) | 31.0% (3.13) |
| `jgar_full` | 90 epochs | 99.7% (3.07) | 67.4% (4.43) | 27.2% (4.65) | 27.6% (4.46) |

## Final-step readout accuracy by depth (diagnostic, mean ± SD over seeds)

Accuracy of the last recurrent step's own logits, ignoring the halting distribution. Only arms whose JSON logs `step_accuracy` are shown.

| Mode | Arm | k=1 | k=2 | k=3 | k=4 |
|---|---|---:|---:|---:|---:|
| `fixed` | 30 epochs (PR #6 baseline) | 99.9 ± 0.3 | 68.9 ± 32.1 | 58.9 ± 36.5 | 57.9 ± 32.0 |
| `fixed` | 90 epochs | 99.7 ± 0.4 | 78.6 ± 29.0 | 68.9 ± 38.9 | 65.0 ± 38.7 |
| `pondernet` | 30 epochs (PR #6 baseline) | 98.7 ± 1.4 | 71.4 ± 34.6 | 24.8 ± 5.5 | 32.2 ± 3.7 |
| `pondernet` | 90 epochs | 98.9 ± 1.4 | 84.3 ± 29.1 | 45.3 ± 30.9 | 43.7 ± 30.8 |
| `residual_only` | 30 epochs (PR #6 baseline) | 99.7 ± 0.4 | 68.7 ± 37.8 | 40.5 ± 31.1 | 28.6 ± 1.3 |
| `residual_only` | 90 epochs | 98.0 ± 3.0 | 73.5 ± 34.2 | 48.3 ± 32.3 | 31.7 ± 6.0 |
| `random_probe` | 30 epochs (PR #6 baseline) | 99.2 ± 1.4 | 88.4 ± 17.6 | 29.2 ± 5.9 | 30.6 ± 5.7 |
| `random_probe` | 90 epochs | 99.7 ± 0.6 | 97.6 ± 4.4 | 75.6 ± 31.4 | 69.0 ± 38.2 |
| `jgar_dir` | 30 epochs (PR #6 baseline) | 98.4 ± 1.9 | 69.8 ± 35.3 | 24.9 ± 2.4 | 30.2 ± 2.0 |
| `jgar_dir` | 90 epochs | 99.1 ± 1.1 | 73.9 ± 31.4 | 41.6 ± 32.3 | 27.4 ± 3.0 |
| `jgar_fd` | 30 epochs (PR #6 baseline) | 99.3 ± 1.1 | 85.5 ± 27.3 | 42.5 ± 32.7 | 44.2 ± 31.3 |
| `jgar_fd` | 90 epochs | 98.9 ± 2.1 | 87.3 ± 25.8 | 70.8 ± 39.4 | 70.7 ± 39.0 |
| `jgar_hutch` | 30 epochs (PR #6 baseline) | 99.3 ± 0.7 | 58.4 ± 32.9 | 24.9 ± 3.8 | 27.3 ± 2.8 |
| `jgar_hutch` | 90 epochs | 98.1 ± 1.6 | 75.7 ± 32.0 | 41.6 ± 33.5 | 43.4 ± 31.7 |
| `jgar_full` | 30 epochs (PR #6 baseline) | 97.1 ± 5.5 | 59.0 ± 35.7 | 26.8 ± 2.4 | 27.5 ± 1.9 |
| `jgar_full` | 90 epochs | 97.6 ± 2.5 | 66.2 ± 29.5 | 26.1 ± 3.0 | 27.8 ± 3.5 |

## Paired deltas: 90 epochs vs 30 epochs (PR #6 baseline)

Per-seed paired Δ = (90 epochs) − (30 epochs (PR #6 baseline)); same seed ⇒ identical data splits & init. Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.

| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | +6.7 ± 13.8 (4/5) | -2.8 ± 2.5 (1/5) | +0.00 ± 0.00 (0/5) | +0.000 ± 0.000 (0/5) | +9.9 ± 24.2 (3/5) | +7.1 ± 22.2 (3/5) |
| `pondernet` | +10.1 ± 16.7 (4/5) | -2.5 ± 1.9 (0/5) | +0.68 ± 0.27 (5/5) | +0.588 ± 0.310 (5/5) | +19.6 ± 34.8 (5/5) | +7.9 ± 39.6 (1/5) |
| `residual_only` | +3.3 ± 5.7 (4/5) | -2.4 ± 2.9 (1/5) | +0.60 ± 0.18 (5/5) | +0.871 ± 0.368 (5/5) | +8.6 ± 19.2 (5/5) | -0.7 ± 3.1 (2/5) |
| `random_probe` | +22.7 ± 19.5 (5/5) | +0.6 ± 2.9 (3/5) | +0.52 ± 0.41 (5/5) | +0.689 ± 0.398 (5/5) | +46.6 ± 39.2 (5/5) | +35.8 ± 49.0 (3/5) |
| `jgar_dir` | +4.9 ± 8.8 (4/5) | -2.6 ± 3.2 (1/5) | +0.68 ± 0.29 (5/5) | +0.661 ± 0.305 (5/5) | +18.4 ± 38.4 (5/5) | -4.3 ± 3.5 (0/5) |
| `jgar_fd` | +13.4 ± 24.4 (3/5) | -3.1 ± 4.5 (1/5) | +0.39 ± 0.35 (5/5) | +0.631 ± 0.489 (5/5) | +27.2 ± 49.1 (2/5) | +25.6 ± 49.0 (2/5) |
| `jgar_hutch` | +11.4 ± 19.4 (5/5) | -2.1 ± 1.8 (0/5) | +0.68 ± 0.42 (5/5) | +0.679 ± 0.446 (5/5) | +15.7 ± 40.1 (3/5) | +13.1 ± 40.2 (2/5) |
| `jgar_full` | +1.2 ± 3.7 (3/5) | -0.3 ± 2.2 (2/5) | +0.77 ± 0.33 (5/5) | +0.627 ± 0.369 (5/5) | +0.1 ± 5.4 (3/5) | -3.4 ± 5.7 (1/5) |

Final-step readout accuracy (diagnostic: argmax of the last recurrent step's own logits, ignoring the halting distribution), paired Δ by depth:

| Mode | Δ k=1 (pp) | Δ k=2 (pp) | Δ k=3 (pp) | Δ k=4 (pp) |
|---|---:|---:|---:|---:|
| `fixed` | -0.1 ± 0.4 (0/5) | +9.7 ± 13.3 (4/5) | +9.9 ± 24.2 (3/5) | +7.1 ± 22.2 (3/5) |
| `pondernet` | +0.2 ± 1.3 (2/5) | +12.8 ± 24.7 (4/5) | +20.6 ± 33.5 (5/5) | +11.5 ± 39.1 (2/5) |
| `residual_only` | -1.7 ± 3.8 (1/5) | +4.8 ± 6.3 (4/5) | +7.8 ± 20.9 (3/5) | +3.1 ± 8.8 (3/5) |
| `random_probe` | +0.5 ± 1.9 (1/5) | +9.1 ± 16.6 (5/5) | +46.4 ± 37.4 (5/5) | +38.4 ± 47.1 (4/5) |
| `jgar_dir` | +0.7 ± 2.4 (2/5) | +4.0 ± 5.3 (4/5) | +16.7 ± 38.2 (5/5) | -2.9 ± 2.7 (0/5) |
| `jgar_fd` | -0.4 ± 3.3 (1/5) | +1.8 ± 2.0 (4/5) | +28.3 ± 45.8 (4/5) | +26.5 ± 48.3 (2/5) |
| `jgar_hutch` | -1.2 ± 2.1 (1/5) | +17.3 ± 26.3 (5/5) | +16.7 ± 38.1 (4/5) | +16.2 ± 38.6 (3/5) |
| `jgar_full` | +0.5 ± 4.3 (1/5) | +7.2 ± 15.3 (3/5) | -0.7 ± 2.3 (1/5) | +0.3 ± 5.9 (2/5) |

## Runs reaching ID accuracy ≥ 85% (grokked; below = stalled)

| Mode | 30 epochs (PR #6 baseline) | 90 epochs |
|---|---:|---:|
| `fixed` | 2/5 | 3/5 |
| `pondernet` | 0/5 | 1/5 |
| `residual_only` | 0/5 | 0/5 |
| `random_probe` | 0/5 | 3/5 |
| `jgar_dir` | 0/5 | 0/5 |
| `jgar_fd` | 1/5 | 3/5 |
| `jgar_hutch` | 0/5 | 1/5 |
| `jgar_full` | 0/5 | 0/5 |
| **adaptive total** | **1/35** | **8/35** |

## Per-seed ID accuracy (ρ)

| Mode | Arm | per-seed ID Acc % (ρ) |
|---|---|---|
| `fixed` | 30 epochs (PR #6 baseline) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `fixed` | 90 epochs | s0: 92.0 (+0.00), s1: 49.8 (+0.00), s2: 100.0 (+0.00), s3: 49.7 (+0.00), s4: 100.0 (+0.00) |
| `pondernet` | 30 epochs (PR #6 baseline) | s0: 65.0 (-0.18), s1: 67.8 (+0.62), s2: 43.2 (-0.15), s3: 49.8 (-0.00), s4: 64.3 (-0.11) |
| `pondernet` | 90 epochs | s0: 63.8 (+0.71), s1: 99.7 (+0.82), s2: 46.5 (+0.40), s3: 64.0 (+0.64), s4: 66.5 (+0.55) |
| `residual_only` | 30 epochs (PR #6 baseline) | s0: 83.8 (+0.01), s1: 46.5 (-0.01), s2: 44.2 (-0.24), s3: 63.5 (-0.46), s4: 61.5 (-0.48) |
| `residual_only` | 90 epochs | s0: 84.8 (+0.85), s1: 50.3 (+0.44), s2: 45.0 (+0.53), s3: 63.3 (+0.69), s4: 72.5 (+0.67) |
| `random_probe` | 30 epochs (PR #6 baseline) | s0: 55.8 (-0.39), s1: 63.8 (+0.23), s2: 64.3 (+0.45), s3: 63.3 (+0.10), s4: 67.8 (+0.00) |
| `random_probe` | 90 epochs | s0: 68.8 (+0.79), s1: 100.0 (+0.79), s2: 100.0 (+0.76), s3: 63.5 (+0.71), s4: 96.2 (+0.78) |
| `jgar_dir` | 30 epochs (PR #6 baseline) | s0: 65.5 (+0.11), s1: 48.2 (+0.12), s2: 45.5 (-0.45), s3: 63.2 (+0.02), s4: 63.3 (-0.46) |
| `jgar_dir` | 90 epochs | s0: 82.7 (+0.73), s1: 51.8 (+0.43), s2: 48.8 (+0.55), s3: 63.0 (+0.71), s4: 63.8 (+0.23) |
| `jgar_fd` | 30 epochs (PR #6 baseline) | s0: 66.5 (+0.00), s1: 48.3 (-0.46), s2: 62.8 (-0.07), s3: 100.0 (+0.91), s4: 64.8 (-0.37) |
| `jgar_fd` | 90 epochs | s0: 99.8 (+0.96), s1: 48.5 (+0.34), s2: 99.3 (+0.84), s3: 100.0 (+0.92), s4: 62.0 (+0.12) |
| `jgar_hutch` | 30 epochs (PR #6 baseline) | s0: 64.8 (-0.14), s1: 48.7 (-0.07), s2: 48.7 (-0.52), s3: 62.8 (+0.22), s4: 43.7 (+0.05) |
| `jgar_hutch` | 90 epochs | s0: 67.0 (+0.72), s1: 50.2 (+0.44), s2: 63.8 (+0.65), s3: 100.0 (+0.84), s4: 44.5 (+0.28) |
| `jgar_full` | 30 epochs (PR #6 baseline) | s0: 48.0 (+0.15), s1: 48.8 (-0.25), s2: 63.5 (-0.51), s3: 64.0 (+0.08), s4: 46.3 (-0.07) |
| `jgar_full` | 90 epochs | s0: 54.2 (+0.48), s1: 50.2 (+0.55), s2: 61.8 (+0.51), s3: 63.5 (+0.72), s4: 46.8 (+0.27) |
