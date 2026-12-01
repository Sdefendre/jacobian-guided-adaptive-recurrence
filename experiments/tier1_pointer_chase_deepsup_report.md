# Tier 1 pointer_chase — does deep supervision fix the k=3,4 under-training?

## Hypothesis (stated before the runs)

Under the PonderNet p_t-weighted task loss L_halt = Σ_t p_t·CE_t, later recurrent steps are under-trained. The early readout learns short hops first, the halting gate moves probability mass to early steps, and later steps get little gradient. **Prediction:** raising the weight on every step's task loss, relative to or instead of the halt-weighted term, should raise k=3,4 accuracy and shrink the gap to `fixed` T=6, compared with the default halt-weighted objective.

PRs #3/#4 already ruled out the "KL from epoch 0" explanation. Tier 2 shows residual_only / pondernet / JGAR all reach 92–95% ID on the maze, so the Tier 1 gap is a shared halting-objective problem, not a Jacobian-feature problem. That is why this sweep varies the task objective and nothing else.

## Arms (declared up front; no tuning of λ)

All arms use the Mac mini Issue #1 configuration:
- `pointer_chase` N=8, 8 modes, seeds 0–4, 30 epochs.
- train 3500 / eval 600, batch 64, lr 3e-3.
- `max_steps=6`, `ood_max_steps=10`, `kl_beta=0.05`, `prior_lambda=0.35`, no KL warmup.

| Arm | Objective for halting modes | Flags | JSON |
|---|---|---|---|
| halt (baseline, v0.2) | L = Σ_t p_t·CE_t + β·KL (default, unchanged) | `--task-loss halt` | `tier1_pointer_chase_halt_v02_5seed.json` |
| uniform deep-sup | L = mean_t CE_t + β·KL | `--task-loss uniform` | `tier1_pointer_chase_deepsup_uniform_5seed.json` |
| mix (λ = 1.0) | L = Σ_t p_t·CE_t + 1.0·mean_t CE_t + β·KL | `--task-loss mix --uniform-weight 1.0` | `tier1_pointer_chase_deepsup_mix1_5seed.json` |

- **Arm 3 choice.** I picked option (a), the fixed-λ mix with λ = 1.0. I did not run the deep-sup-then-switch schedule, and no other λ was tried.
- **`fixed` is a constant reference.** It always keeps its native last-step CE and ignores `--task-loss`, so it is bit-identical across all three arms (fixed T=6: 71.6 ± 24.6% ID).
- **Eval is unchanged.** It uses the same halting-weighted output Σ_t p_t·logits_t as before; there is no change to inflate scores.
- **Uniform arm caveat.** The halting gate receives gradient only from the KL term, because the task loss no longer depends on p_t. So H2 (depth alignment) is not meaningfully testable in that arm. E[T] settles at ≈2.36 for every input.

**New diagnostic (eval only).** Each run now logs `step_accuracy`: the accuracy of each recurrent step's own readout (argmax of step_logits[:, t]), overall and per depth k. This ignores the halting distribution and measures directly whether later steps learned deep hops. The "final-step readout" tables use t = T_max = 6.

## Hardware / reproducibility

- Apple M4 Mac mini, `--device cpu`, PyTorch 2.15.0, Python 3.13.18, 4 threads, sequential runs, 27–29 min per 40-run arm.
- I used CPU rather than MPS for three reasons: bit-comparability with the PR #3/#4 arms; MPS was not faster at d_model=64 / batch 64; and the CPU runs are deterministic.
- Training code is at `dc0c59a`. The sidecars record `4b2f017`, HEAD when each arm finished; that commit only added report tooling, and the training code (`code/jgar/`, `train_tier1.py`) is identical between the two. `git_dirty` is false.

**Stale-baseline check.** v0.2 (`2e03065`/`1c1198c`) changed `model.py`/`probes.py`, so the baseline was rerun on current `main`, not reused.
- Compared with the pre-v0.2 `tier1_pointer_chase_nowarmup_macmini_5seed.json`, 7 of 8 modes are bit-identical on all 5 seeds.
- `random_probe` differs on all 5 seeds. In v0.2 it draws an extra `torch.randn` per probe (`cached_rayleigh`), which shifts the RNG stream. Its pre/post-v0.2 means are 63.7 ± 11.8 vs 63.0 ± 4.4% ID.

## Results (seed-level: the 7 adaptive modes averaged within each seed, then mean Δ ± 95% t half-width over n = 5 seeds, vs the halt baseline)

| Δ vs halt baseline | uniform deep-sup | mix (λ=1) |
|---|---:|---:|
| ID accuracy (pp) | −1.7 ± 8.9 | +0.7 ± 6.3 |
| OOD accuracy (pp) | +0.0 ± 2.2 | −0.7 ± 1.8 |
| k=1 accuracy (pp) | −0.7 ± 1.4 | −0.6 ± 1.5 |
| k=2 accuracy (pp) | −13.5 ± 17.4 | −6.3 ± 9.3 |
| **k=3 accuracy (pp)** | +4.3 ± 15.9 | +6.1 ± 9.6 |
| **k=4 accuracy (pp)** | +4.7 ± 6.0 | +4.1 ± 9.0 |
| final-step readout, k=3 (pp) | +6.4 ± 14.7 | +6.5 ± 11.5 (4/5 seeds up) |
| final-step readout, k=4 (pp) | +5.3 ± 7.6 | +5.5 ± 9.1 (4/5 seeds up) |
| mean steps E[T] (ID) | **−1.20 ± 0.14** | +0.20 ± 0.20 |
| depth Spearman ρ | +0.04 ± 0.13 | **+0.26 ± 0.25 (5/5 seeds up)** |

Gap to `fixed` T=6 (fixed − adaptive mean, seed-level):

| | halt | uniform | mix |
|---|---:|---:|---:|
| ID accuracy gap | 12.4 ± 34.4 pp | 14.0 ± 40.2 pp | 11.7 ± 31.9 pp |
| k=3 gap | 28.1 ± 50.4 pp | 23.8 ± 60.7 pp | 22.0 ± 45.2 pp |
| k=4 gap | 23.6 ± 41.4 pp | 19.0 ± 43.6 pp | 19.6 ± 37.2 pp |

Adaptive runs reaching ≥ 85% ID: 1/35 (halt), 3/35 (uniform), 4/35 (mix).

**Per-mode paired intervals** (7 modes × 10 metrics, excluding mean steps; at 95% about 3.5 of 70 would exclude zero by chance):
- **uniform:** 2 of 70 exclude zero. `random_probe` ID −10.9 ± 9.7 pp goes *against* uniform; `jgar_full` k=4 +3.9 ± 3.0 pp goes for it.
- **mix:** 5 of 70 exclude zero, all favouring mix.
  - `pondernet` ρ: +0.21 ± 0.15
  - `random_probe` OOD: +1.3 ± 1.1 pp
  - `jgar_hutch` k=4: +4.2 ± 1.7 pp
  - `jgar_hutch` k=4 final-step readout: +4.2 ± 1.7 pp (same effect)
  - `jgar_full` k=4 final-step readout: +3.4 ± 3.3 pp

## Verdict

1. **The hypothesis is not supported at this sample size.** Both deep-supervision objectives moved k=3 and k=4 accuracy in the predicted direction by +4 to +6 pp (mix: 4/5 seeds up on each). But every one of those seed-level intervals includes zero. The effect is paid for at k=2 (−6 to −14 pp, also within noise), overall ID accuracy is unchanged, and the gap to `fixed` T=6 shrinks by only 4–6 pp at k=3,4. Those changes sit far inside intervals that are dominated by seed-level grokking. Deep supervision did **not** close the gap: adaptive final-step readout at k=3 is ≈37% under either objective, against 58.9% for `fixed` T=6.
2. **The readout diagnostic supports "later steps are under-trained" as a description, not the proposed fix.**
   - In the halt baseline, no recurrent step solves k=3. The best step reaches 32.2% and the last step 30.5%, so the halting policy is not hiding a capable deep step; the deep steps never learned 3-hop composition.
   - Giving every step equal task loss raised the last-step readout by only about +6 pp (n.s.).
   - So under-weighting of late steps in the loss is at most a minor contributor. Something else limits 3–4-hop learning within 30 epochs: optimisation and grokking time, plus seed luck. `fixed` itself stalls on 3/5 seeds (46–66% ID).
3. **One robust secondary effect: the mix objective improves depth alignment.** Seed-level Δρ is +0.26 ± 0.25 (5/5 seeds positive). E[T|k] at k=3/4 is about 0.5 steps higher than the baseline (3.90 / 3.74 vs 3.42 / 3.26), though it still peaks at k=2 (4.22; panel d), and mean steps rise slightly (+0.20 ± 0.20). This is consistent with deeper steps carrying more useful signal, but it did not translate into accuracy.
4. **Uniform deep supervision decouples the gate from the task.** E[T] drops to ≈2.36 for every input (−1.20 ± 0.14), and ρ stays ≈ 0. It is not a viable halting objective on its own.
5. **Correction to the earlier inferred mechanism.** The per-step readout shows k=1 is first solved at **step 2** (baseline: 19.3% at t=1, 99.0% at t=2), not step 1. That matches the architecture: one block application cannot both find the start node and follow one pointer. The rich-get-richer story therefore operates from step 2, not step 1.
6. **H1/H2 for JGAR are unchanged.** No objective separates the JGAR variants from `residual_only` / `random_probe`.

## Suggested next experiments

- [ ] A longer budget (≥ 60–100 epochs) or a curriculum over k, so that `fixed` T=6 reliably groks k=3,4 first. Until the backbone learns 3–4 hops, controller comparisons are limited by grokking noise.
- [ ] More seeds (≥ 10) for the mix objective. The +4–6 pp k=3,4 shift and the ρ gain are plausible but would need roughly 4× the seeds to resolve at this variance.
- [ ] Intermediate-hop supervision, i.e. step t predicts the t-th pointer target. This attacks composition learning directly, rather than loss weighting.

![comparison](tier1_pointer_chase_deepsup_compare.png)

![per-step readout](tier1_pointer_chase_deepsup_readout.png)

---

## Summary (mean ± SD over seeds)

| Mode | Arm | ID Acc (%) | OOD Acc (%) | Mean Steps (ID) | Depth ρ (ID) | Train s / seed |
|---|---|---:|---:|---:|---:|---:|
| `fixed` | halt (baseline, v0.2) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 21.1 |
| `fixed` | uniform deep-sup | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 20.7 |
| `fixed` | mix (halt + 1.0·uniform) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 20.6 |
| `pondernet` | halt (baseline, v0.2) | 58.0 ± 10.9 | 30.7 ± 1.4 | 3.51 ± 0.24 | 0.036 ± 0.335 | 21.1 |
| `pondernet` | uniform deep-sup | 60.4 ± 21.8 | 29.9 ± 3.9 | 2.35 ± 0.01 | 0.016 ± 0.136 | 21.4 |
| `pondernet` | mix (halt + 1.0·uniform) | 63.6 ± 22.0 | 29.8 ± 1.4 | 3.77 ± 0.41 | 0.243 ± 0.381 | 21.4 |
| `residual_only` | halt (baseline, v0.2) | 59.9 ± 15.9 | 30.9 ± 3.1 | 3.56 ± 0.17 | -0.235 ± 0.235 | 21.5 |
| `residual_only` | uniform deep-sup | 65.2 ± 17.5 | 31.3 ± 3.0 | 2.37 ± 0.00 | -0.105 ± 0.150 | 21.6 |
| `residual_only` | mix (halt + 1.0·uniform) | 59.9 ± 20.1 | 29.3 ± 1.8 | 3.80 ± 0.36 | 0.350 ± 0.344 | 21.5 |
| `random_probe` | halt (baseline, v0.2) | 63.0 ± 4.4 | 29.5 ± 2.7 | 3.69 ± 0.26 | 0.077 ± 0.309 | 22.8 |
| `random_probe` | uniform deep-sup | 52.1 ± 7.5 | 30.8 ± 3.0 | 2.36 ± 0.00 | 0.018 ± 0.076 | 21.6 |
| `random_probe` | mix (halt + 1.0·uniform) | 66.5 ± 19.2 | 30.8 ± 3.4 | 3.88 ± 0.15 | 0.388 ± 0.393 | 21.6 |
| `jgar_dir` | halt (baseline, v0.2) | 57.1 ± 9.5 | 31.9 ± 3.8 | 3.50 ± 0.24 | -0.132 ± 0.298 | 60.8 |
| `jgar_dir` | uniform deep-sup | 59.5 ± 20.7 | 31.2 ± 2.4 | 2.37 ± 0.00 | 0.008 ± 0.144 | 57.5 |
| `jgar_dir` | mix (halt + 1.0·uniform) | 55.2 ± 8.1 | 30.3 ± 2.0 | 3.68 ± 0.38 | 0.114 ± 0.235 | 57.8 |
| `jgar_fd` | halt (baseline, v0.2) | 68.5 ± 19.0 | 31.5 ± 3.6 | 3.73 ± 0.32 | 0.005 ± 0.541 | 32.0 |
| `jgar_fd` | uniform deep-sup | 63.1 ± 15.8 | 30.7 ± 2.9 | 2.37 ± 0.00 | -0.035 ± 0.085 | 29.9 |
| `jgar_fd` | mix (halt + 1.0·uniform) | 57.4 ± 18.2 | 29.1 ± 3.2 | 3.83 ± 0.33 | 0.164 ± 0.451 | 29.4 |
| `jgar_hutch` | halt (baseline, v0.2) | 53.7 ± 9.5 | 31.4 ± 3.9 | 3.60 ± 0.27 | -0.093 ± 0.276 | 65.1 |
| `jgar_hutch` | uniform deep-sup | 52.8 ± 8.1 | 30.8 ± 2.5 | 2.37 ± 0.01 | -0.065 ± 0.089 | 59.2 |
| `jgar_hutch` | mix (halt + 1.0·uniform) | 65.0 ± 14.1 | 32.4 ± 1.5 | 3.71 ± 0.18 | 0.032 ± 0.224 | 59.1 |
| `jgar_full` | halt (baseline, v0.2) | 54.1 ± 8.8 | 29.6 ± 2.4 | 3.38 ± 0.21 | -0.121 ± 0.264 | 96.8 |
| `jgar_full` | uniform deep-sup | 49.9 ± 7.7 | 30.7 ± 2.2 | 2.37 ± 0.01 | -0.010 ± 0.062 | 93.7 |
| `jgar_full` | mix (halt + 1.0·uniform) | 52.0 ± 9.3 | 28.8 ± 3.8 | 3.69 ± 0.29 | 0.068 ± 0.216 | 93.7 |

## Per-depth ID accuracy (mean E[T|k] in parentheses), mean over seeds

| Mode | Arm | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| `fixed` | halt (baseline, v0.2) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `fixed` | uniform deep-sup | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `fixed` | mix (halt + 1.0·uniform) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `pondernet` | halt (baseline, v0.2) | 99.2% (3.00) | 71.4% (4.40) | 25.6% (3.23) | 34.7% (3.34) |
| `pondernet` | uniform deep-sup | 99.6% (2.35) | 57.3% (2.35) | 40.5% (2.35) | 45.7% (2.35) |
| `pondernet` | mix (halt + 1.0·uniform) | 99.9% (3.15) | 67.5% (4.24) | 40.7% (3.75) | 47.0% (3.92) |
| `residual_only` | halt (baseline, v0.2) | 99.2% (3.20) | 68.0% (4.31) | 40.2% (3.66) | 31.7% (2.99) |
| `residual_only` | uniform deep-sup | 98.9% (2.37) | 76.4% (2.37) | 40.6% (2.36) | 45.4% (2.36) |
| `residual_only` | mix (halt + 1.0·uniform) | 99.1% (3.13) | 60.6% (4.21) | 37.9% (3.84) | 41.3% (3.98) |
| `random_probe` | halt (baseline, v0.2) | 99.7% (3.11) | 88.2% (4.45) | 29.3% (3.69) | 33.0% (3.46) |
| `random_probe` | uniform deep-sup | 99.5% (2.36) | 47.8% (2.37) | 26.9% (2.36) | 33.7% (2.36) |
| `random_probe` | mix (halt + 1.0·uniform) | 100.0% (3.16) | 79.6% (4.30) | 41.6% (3.93) | 44.3% (4.05) |
| `jgar_dir` | halt (baseline, v0.2) | 99.3% (3.18) | 70.5% (4.40) | 24.1% (3.22) | 34.2% (3.13) |
| `jgar_dir` | uniform deep-sup | 99.9% (2.37) | 56.1% (2.37) | 39.0% (2.37) | 45.0% (2.37) |
| `jgar_dir` | mix (halt + 1.0·uniform) | 99.6% (3.16) | 62.0% (4.02) | 28.4% (3.94) | 30.5% (3.56) |
| `jgar_fd` | halt (baseline, v0.2) | 100.0% (3.12) | 85.6% (4.55) | 43.4% (3.64) | 44.3% (3.50) |
| `jgar_fd` | uniform deep-sup | 98.9% (2.37) | 70.6% (2.37) | 49.7% (2.37) | 34.9% (2.36) |
| `jgar_fd` | mix (halt + 1.0·uniform) | 96.4% (3.24) | 59.6% (4.27) | 37.4% (3.85) | 37.0% (3.91) |
| `jgar_hutch` | halt (baseline, v0.2) | 99.7% (3.18) | 59.6% (4.58) | 26.4% (3.33) | 30.8% (3.29) |
| `jgar_hutch` | uniform deep-sup | 99.7% (2.37) | 53.6% (2.37) | 24.8% (2.37) | 32.9% (2.36) |
| `jgar_hutch` | mix (halt + 1.0·uniform) | 99.9% (3.14) | 78.3% (4.24) | 45.7% (4.14) | 35.1% (3.29) |
| `jgar_full` | halt (baseline, v0.2) | 99.7% (3.07) | 59.3% (4.11) | 27.1% (3.18) | 31.0% (3.13) |
| `jgar_full` | uniform deep-sup | 95.4% (2.37) | 46.4% (2.36) | 24.5% (2.36) | 34.8% (2.37) |
| `jgar_full` | mix (halt + 1.0·uniform) | 98.1% (3.16) | 50.7% (4.25) | 27.1% (3.84) | 33.0% (3.47) |

## Final-step readout accuracy by depth (diagnostic, mean ± SD over seeds)

Accuracy of the last recurrent step's own logits, ignoring the halting distribution. Only arms whose JSON logs `step_accuracy` are shown.

| Mode | Arm | k=1 | k=2 | k=3 | k=4 |
|---|---|---:|---:|---:|---:|
| `fixed` | halt (baseline, v0.2) | 99.9 ± 0.3 | 68.9 ± 32.1 | 58.9 ± 36.5 | 57.9 ± 32.0 |
| `fixed` | uniform deep-sup | 99.9 ± 0.3 | 68.9 ± 32.1 | 58.9 ± 36.5 | 57.9 ± 32.0 |
| `fixed` | mix (halt + 1.0·uniform) | 99.9 ± 0.3 | 68.9 ± 32.1 | 58.9 ± 36.5 | 57.9 ± 32.0 |
| `pondernet` | halt (baseline, v0.2) | 98.7 ± 1.4 | 71.4 ± 34.6 | 24.8 ± 5.5 | 32.2 ± 3.7 |
| `pondernet` | uniform deep-sup | 99.7 ± 0.6 | 60.8 ± 34.2 | 40.6 ± 32.8 | 44.6 ± 31.2 |
| `pondernet` | mix (halt + 1.0·uniform) | 99.6 ± 0.6 | 67.4 ± 36.5 | 41.0 ± 33.1 | 45.3 ± 29.8 |
| `residual_only` | halt (baseline, v0.2) | 99.7 ± 0.4 | 68.7 ± 37.8 | 40.5 ± 31.1 | 28.6 ± 1.3 |
| `residual_only` | uniform deep-sup | 98.7 ± 2.8 | 76.9 ± 31.9 | 42.8 ± 33.3 | 45.0 ± 29.7 |
| `residual_only` | mix (halt + 1.0·uniform) | 98.5 ± 1.6 | 61.1 ± 35.5 | 38.0 ± 28.7 | 39.8 ± 24.8 |
| `random_probe` | halt (baseline, v0.2) | 99.2 ± 1.4 | 88.4 ± 17.6 | 29.2 ± 5.9 | 30.6 ± 5.7 |
| `random_probe` | uniform deep-sup | 99.7 ± 0.4 | 51.6 ± 28.2 | 27.0 ± 4.1 | 29.5 ± 3.0 |
| `random_probe` | mix (halt + 1.0·uniform) | 99.9 ± 0.3 | 80.3 ± 23.4 | 42.0 ± 32.7 | 44.1 ± 30.3 |
| `jgar_dir` | halt (baseline, v0.2) | 98.4 ± 1.9 | 69.8 ± 35.3 | 24.9 ± 2.4 | 30.2 ± 2.0 |
| `jgar_dir` | uniform deep-sup | 99.7 ± 0.4 | 57.0 ± 38.0 | 39.0 ± 33.7 | 43.8 ± 30.9 |
| `jgar_dir` | mix (halt + 1.0·uniform) | 99.2 ± 0.9 | 61.4 ± 26.5 | 27.1 ± 5.8 | 30.6 ± 4.2 |
| `jgar_fd` | halt (baseline, v0.2) | 99.3 ± 1.1 | 85.5 ± 27.3 | 42.5 ± 32.7 | 44.2 ± 31.3 |
| `jgar_fd` | uniform deep-sup | 99.3 ± 1.0 | 73.0 ± 34.3 | 57.7 ± 33.7 | 33.4 ± 5.5 |
| `jgar_fd` | mix (halt + 1.0·uniform) | 95.8 ± 8.0 | 59.7 ± 32.4 | 36.4 ± 29.9 | 37.1 ± 13.8 |
| `jgar_hutch` | halt (baseline, v0.2) | 99.3 ± 0.7 | 58.4 ± 32.9 | 24.9 ± 3.8 | 27.3 ± 2.8 |
| `jgar_hutch` | uniform deep-sup | 99.5 ± 0.7 | 57.8 ± 29.9 | 25.1 ± 2.9 | 29.7 ± 1.1 |
| `jgar_hutch` | mix (halt + 1.0·uniform) | 99.6 ± 0.9 | 78.2 ± 30.6 | 47.4 ± 31.1 | 31.5 ± 2.8 |
| `jgar_full` | halt (baseline, v0.2) | 97.1 ± 5.5 | 59.0 ± 35.7 | 26.8 ± 2.4 | 27.5 ± 1.9 |
| `jgar_full` | uniform deep-sup | 95.7 ± 7.6 | 49.6 ± 25.5 | 25.9 ± 5.2 | 31.6 ± 2.4 |
| `jgar_full` | mix (halt + 1.0·uniform) | 97.7 ± 2.6 | 50.1 ± 27.8 | 27.0 ± 8.2 | 30.8 ± 2.3 |

## Paired deltas: uniform deep-sup vs halt (baseline, v0.2)

Per-seed paired Δ = (uniform deep-sup) − (halt (baseline, v0.2)); same seed ⇒ identical data splits & init. Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.

| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.00 ± 0.00 (0/5) | +0.000 ± 0.000 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | +2.3 ± 25.2 (3/5) | -0.8 ± 5.2 (3/5) | -1.16 ± 0.29 (0/5) | -0.021 ± 0.384 (3/5) | +14.9 ± 37.6 (3/5) | +11.0 ± 31.9 (3/5) |
| `residual_only` | +5.3 ± 24.1 (3/5) | +0.5 ± 3.9 (2/5) | -1.19 ± 0.21 (0/5) | +0.130 ± 0.254 (3/5) | +0.3 ± 59.2 (1/5) | +13.7 ± 22.6 (4/5) |
| `random_probe` | -10.9 ± 9.7 (0/5) | +1.4 ± 3.8 (3/5) | -1.32 ± 0.33 (0/5) | -0.059 ± 0.379 (2/5) | -2.4 ± 14.5 (3/5) | +0.6 ± 7.6 (2/5) |
| `jgar_dir` | +2.3 ± 22.2 (3/5) | -0.8 ± 4.5 (3/5) | -1.13 ± 0.30 (0/5) | +0.140 ± 0.397 (4/5) | +15.0 ± 42.6 (2/5) | +10.8 ± 23.6 (3/5) |
| `jgar_fd` | -5.4 ± 24.2 (1/5) | -0.8 ± 5.1 (2/5) | -1.37 ± 0.39 (0/5) | -0.039 ± 0.633 (2/5) | +6.3 ± 24.1 (2/5) | -9.4 ± 40.5 (4/5) |
| `jgar_hutch` | -0.9 ± 18.6 (3/5) | -0.6 ± 6.0 (2/5) | -1.23 ± 0.32 (0/5) | +0.028 ± 0.322 (2/5) | -1.6 ± 3.8 (1/5) | +2.1 ± 4.8 (3/5) |
| `jgar_full` | -4.2 ± 16.5 (2/5) | +1.1 ± 4.4 (3/5) | -1.02 ± 0.26 (0/5) | +0.111 ± 0.368 (2/5) | -2.6 ± 4.7 (2/5) | +3.9 ± 3.0 (5/5) |

Final-step readout accuracy (diagnostic: argmax of the last recurrent step's own logits, ignoring the halting distribution), paired Δ by depth:

| Mode | Δ k=1 (pp) | Δ k=2 (pp) | Δ k=3 (pp) | Δ k=4 (pp) |
|---|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | +1.0 ± 1.2 (3/5) | -10.6 ± 60.7 (2/5) | +15.9 ± 36.6 (3/5) | +12.4 ± 39.2 (2/5) |
| `residual_only` | -1.0 ± 3.2 (1/5) | +8.2 ± 50.2 (4/5) | +2.3 ± 53.5 (1/5) | +16.4 ± 36.4 (5/5) |
| `random_probe` | +0.5 ± 2.0 (2/5) | -36.8 ± 44.2 (2/5) | -2.2 ± 10.1 (2/5) | -1.0 ± 6.2 (2/5) |
| `jgar_dir` | +1.3 ± 2.5 (3/5) | -12.8 ± 39.9 (2/5) | +14.2 ± 42.2 (3/5) | +13.6 ± 39.4 (2/5) |
| `jgar_fd` | -0.1 ± 2.0 (2/5) | -12.5 ± 63.8 (1/5) | +15.2 ± 36.5 (3/5) | -10.8 ± 40.8 (2/5) |
| `jgar_hutch` | +0.2 ± 1.6 (2/5) | -0.7 ± 69.8 (3/5) | +0.3 ± 3.2 (4/5) | +2.4 ± 4.2 (3/5) |
| `jgar_full` | -1.4 ± 12.4 (3/5) | -9.4 ± 61.8 (1/5) | -0.9 ± 6.6 (1/5) | +4.2 ± 4.8 (4/5) |

## Paired deltas: mix (halt + 1.0·uniform) vs halt (baseline, v0.2)

Per-seed paired Δ = (mix (halt + 1.0·uniform)) − (halt (baseline, v0.2)); same seed ⇒ identical data splits & init. Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.

| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.00 ± 0.00 (0/5) | +0.000 ± 0.000 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | +5.6 ± 18.6 (3/5) | -0.9 ± 2.6 (2/5) | +0.26 ± 0.31 (4/5) | +0.206 ± 0.146 (5/5) | +15.1 ± 38.0 (3/5) | +12.3 ± 36.4 (2/5) |
| `residual_only` | +0.0 ± 30.7 (4/5) | -1.5 ± 4.3 (2/5) | +0.25 ± 0.43 (4/5) | +0.586 ± 0.626 (5/5) | -2.3 ± 59.5 (1/5) | +9.6 ± 30.5 (3/5) |
| `random_probe` | +3.4 ± 28.8 (2/5) | +1.3 ± 1.1 (5/5) | +0.19 ± 0.44 (4/5) | +0.311 ± 0.685 (3/5) | +12.3 ± 43.8 (3/5) | +11.2 ± 32.5 (3/5) |
| `jgar_dir` | -2.0 ± 6.3 (2/5) | -1.7 ± 5.7 (2/5) | +0.18 ± 0.67 (3/5) | +0.245 ± 0.574 (3/5) | +4.3 ± 5.0 (4/5) | -3.7 ± 5.4 (1/5) |
| `jgar_fd` | -11.1 ± 29.5 (1/5) | -2.3 ± 6.9 (1/5) | +0.10 ± 0.53 (3/5) | +0.160 ± 0.837 (3/5) | -6.0 ± 63.2 (1/5) | -7.3 ± 44.2 (2/5) |
| `jgar_hutch` | +11.2 ± 15.6 (3/5) | +1.0 ± 3.9 (3/5) | +0.11 ± 0.37 (2/5) | +0.125 ± 0.468 (3/5) | +19.3 ± 36.5 (3/5) | +4.2 ± 1.7 (5/5) |
| `jgar_full` | -2.1 ± 18.1 (2/5) | -0.8 ± 5.6 (2/5) | +0.31 ± 0.34 (4/5) | +0.189 ± 0.370 (4/5) | +0.0 ± 6.4 (2/5) | +2.1 ± 3.0 (4/5) |

Final-step readout accuracy (diagnostic: argmax of the last recurrent step's own logits, ignoring the halting distribution), paired Δ by depth:

| Mode | Δ k=1 (pp) | Δ k=2 (pp) | Δ k=3 (pp) | Δ k=4 (pp) |
|---|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | +0.9 ± 1.2 (3/5) | -4.1 ± 12.0 (2/5) | +16.3 ± 37.0 (4/5) | +13.1 ± 37.8 (2/5) |
| `residual_only` | -1.2 ± 2.4 (1/5) | -7.6 ± 43.7 (4/5) | -2.5 ± 57.5 (1/5) | +11.2 ± 30.2 (3/5) |
| `random_probe` | +0.6 ± 1.9 (2/5) | -8.2 ± 44.8 (2/5) | +12.8 ± 45.0 (2/5) | +13.5 ± 33.6 (4/5) |
| `jgar_dir` | +0.8 ± 3.2 (2/5) | -8.5 ± 26.0 (3/5) | +2.3 ± 8.0 (2/5) | +0.4 ± 4.9 (2/5) |
| `jgar_fd` | -3.6 ± 8.5 (0/5) | -25.8 ± 42.4 (1/5) | -6.1 ± 63.0 (2/5) | -7.1 ± 45.9 (3/5) |
| `jgar_hutch` | +0.3 ± 1.4 (2/5) | +19.8 ± 50.9 (3/5) | +22.5 ± 35.9 (4/5) | +4.2 ± 1.7 (5/5) |
| `jgar_full` | +0.6 ± 4.1 (1/5) | -8.9 ± 68.7 (2/5) | +0.1 ± 9.0 (2/5) | +3.4 ± 3.3 (4/5) |

## Per-seed ID accuracy (ρ)

| Mode | Arm | per-seed ID Acc % (ρ) |
|---|---|---|
| `fixed` | halt (baseline, v0.2) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `fixed` | uniform deep-sup | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `fixed` | mix (halt + 1.0·uniform) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `pondernet` | halt (baseline, v0.2) | s0: 65.0 (-0.18), s1: 67.8 (+0.62), s2: 43.2 (-0.15), s3: 49.8 (-0.00), s4: 64.3 (-0.11) |
| `pondernet` | uniform deep-sup | s0: 47.7 (+0.07), s1: 97.7 (+0.09), s2: 47.5 (-0.22), s3: 62.3 (+0.12), s4: 46.7 (+0.03) |
| `pondernet` | mix (halt + 1.0·uniform) | s0: 66.3 (+0.05), s1: 99.7 (+0.91), s2: 46.2 (+0.19), s3: 45.7 (+0.07), s4: 60.3 (-0.01) |
| `residual_only` | halt (baseline, v0.2) | s0: 83.8 (+0.01), s1: 46.5 (-0.01), s2: 44.2 (-0.24), s3: 63.5 (-0.46), s4: 61.5 (-0.48) |
| `residual_only` | uniform deep-sup | s0: 68.2 (-0.02), s1: 50.0 (+0.06), s2: 64.2 (-0.30), s3: 93.0 (-0.04), s4: 50.7 (-0.22) |
| `residual_only` | mix (halt + 1.0·uniform) | s0: 46.2 (+0.29), s1: 50.8 (+0.15), s2: 45.0 (+0.20), s3: 64.5 (+0.15), s4: 93.2 (+0.96) |
| `random_probe` | halt (baseline, v0.2) | s0: 55.8 (-0.39), s1: 63.8 (+0.23), s2: 64.3 (+0.45), s3: 63.3 (+0.10), s4: 67.8 (+0.00) |
| `random_probe` | uniform deep-sup | s0: 53.8 (+0.03), s1: 49.3 (-0.09), s2: 43.8 (+0.13), s3: 49.5 (+0.00), s4: 64.0 (+0.01) |
| `random_probe` | mix (halt + 1.0·uniform) | s0: 99.5 (+0.87), s1: 50.7 (+0.17), s2: 64.8 (+0.70), s3: 60.8 (+0.29), s4: 56.5 (-0.09) |
| `jgar_dir` | halt (baseline, v0.2) | s0: 65.5 (+0.11), s1: 48.2 (+0.12), s2: 45.5 (-0.45), s3: 63.2 (+0.02), s4: 63.3 (-0.46) |
| `jgar_dir` | uniform deep-sup | s0: 63.8 (+0.14), s1: 48.5 (-0.17), s2: 46.8 (+0.10), s3: 93.8 (+0.10), s4: 44.3 (-0.13) |
| `jgar_dir` | mix (halt + 1.0·uniform) | s0: 54.7 (-0.06), s1: 49.3 (-0.15), s2: 45.3 (+0.07), s3: 64.3 (+0.35), s4: 62.2 (+0.36) |
| `jgar_fd` | halt (baseline, v0.2) | s0: 66.5 (+0.00), s1: 48.3 (-0.46), s2: 62.8 (-0.07), s3: 100.0 (+0.91), s4: 64.8 (-0.37) |
| `jgar_fd` | uniform deep-sup | s0: 63.0 (-0.07), s1: 75.3 (-0.04), s2: 52.5 (-0.16), s3: 81.5 (+0.07), s4: 43.0 (+0.02) |
| `jgar_fd` | mix (halt + 1.0·uniform) | s0: 44.0 (-0.10), s1: 47.7 (+0.13), s2: 87.2 (+0.92), s3: 62.7 (+0.13), s4: 45.5 (-0.25) |
| `jgar_hutch` | halt (baseline, v0.2) | s0: 64.8 (-0.14), s1: 48.7 (-0.07), s2: 48.7 (-0.52), s3: 62.8 (+0.22), s4: 43.7 (+0.05) |
| `jgar_hutch` | uniform deep-sup | s0: 48.0 (-0.14), s1: 60.5 (-0.07), s2: 62.7 (-0.06), s3: 46.2 (+0.08), s4: 46.7 (-0.14) |
| `jgar_hutch` | mix (halt + 1.0·uniform) | s0: 84.3 (+0.03), s1: 66.3 (-0.26), s2: 44.8 (+0.22), s3: 62.2 (+0.28), s4: 67.2 (-0.11) |
| `jgar_full` | halt (baseline, v0.2) | s0: 48.0 (+0.15), s1: 48.8 (-0.25), s2: 63.5 (-0.51), s3: 64.0 (+0.08), s4: 46.3 (-0.07) |
| `jgar_full` | uniform deep-sup | s0: 61.3 (+0.01), s1: 49.3 (+0.07), s2: 41.3 (+0.01), s3: 52.8 (-0.06), s4: 44.8 (-0.08) |
| `jgar_full` | mix (halt + 1.0·uniform) | s0: 68.0 (+0.09), s1: 46.5 (-0.25), s2: 45.5 (+0.17), s3: 52.0 (+0.33), s4: 48.0 (-0.00) |
