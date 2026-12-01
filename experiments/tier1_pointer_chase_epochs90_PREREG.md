# Pre-registration: Tier 1 pointer_chase, 90-epoch budget

This was written and committed **before** any 90-epoch run started. The hypothesis, budget, thresholds and analysis below are fixed and will not be changed after seeing results.

## Hypothesis
30 epochs is too short for the recurrent core to learn 3–4-hop composition.

On the PR #6 halt baseline (`tier1_pointer_chase_halt_v02_5seed.json`):
- `fixed` T=6 is 71.6 ± 24.6% ID.
- Its k=3 / k=4 accuracy is 58.9% / 57.9%.
- It stalls on 3 of 5 seeds (46–66% ID).
- Adaptive last-step k=3 readout is 30.5%.

**Prediction:** a 90-epoch budget (3× the current 30) will
1. raise `fixed` T=6 k=3 and k=4 accuracy,
2. reduce the `fixed` stall rate, and
3. raise adaptive-mode k=3,4 accuracy as well, *if* the bottleneck is optimisation time rather than the objective.

## Arms
1. **30-epoch baseline:** reuse `experiments/tier1_pointer_chase_halt_v02_5seed.json`, unchanged. Before reuse I confirmed it is bit-identical on current `main` (`6b6937d`): pondernet and random_probe seed 0 reproduce every eval metric and the per-epoch `train_log` exactly. The training code is byte-identical to `dc0c59a`, which produced it.
2. **90-epoch arm (the only new runs):** the identical Issue #1 / PR #6 Mac mini config except `--epochs 90`.
   - `pointer_chase` N=8; modes fixed, pondernet, residual_only, random_probe, jgar_dir, jgar_fd, jgar_hutch, jgar_full; seeds 0–4.
   - train 3500 / eval 600, batch 64, lr 3e-3.
   - `max_steps` 6, `ood_max_steps` 10, `kl_beta` 0.05, `prior_lambda` 0.35.
   - default `--task-loss halt`, no KL warmup, `--device cpu`.
   - 40 runs, trained the full 90 epochs each. There is no early stopping, no mid-run evaluation, and no other epoch count is tried.

Nothing in training depends on the total epoch count: there is no LR schedule and warmup is off. So each 90-epoch run should be an exact continuation of the matching 30-epoch run, with an identical `train_log` for epochs 0–29. This will be checked and reported. No mid-run evaluation is added, because the `random_probe` eval draws random numbers and would break that continuation.

## Pre-declared thresholds and analysis
- **Stall / grok threshold:** a run has *grokked* if ID accuracy ≥ 85%, and is *stalled* otherwise. This is the same threshold PR #6 used. I will report the `fixed` stall rate (n/5) and the adaptive grok count (n/35) for both budgets.
- **Statistics:** use `compare_tier1_arms.py` exactly as in PR #6.
  - 95% Student-t intervals and paired per-seed deltas (90 − 30, same seed).
  - Per-depth accuracy (k=1..4), mean steps, depth Spearman ρ.
  - Final-step `step_accuracy` readout.
  - Seed-level pooled deltas: the 7 adaptive modes averaged within each seed, n = 5.
- **Decision rule:** a prediction counts as supported only if its 95% interval excludes zero in the predicted direction. A mean shift inside the interval is reported as "not resolved", not as a win.
