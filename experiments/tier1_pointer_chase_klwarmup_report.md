# Tier 1 pointer_chase — KL / compute-penalty warmup follow-up to Issue #1

**Question.** Issue #1 hypothesised that applying the KL-to-geometric-prior penalty (`kl_beta=0.05`, `prior_lambda=0.35`) from epoch 0 made adaptive models halt at ~3.5 steps before learning 3–4-hop composition. Does delaying that penalty fix the early quit / under-training of k=3,4?

**Arms** (all: `pointer_chase`, N=8, 8 modes, seeds 0–4, epochs 30, train 3500 / eval 600, batch 64, lr 3e-3, `max_steps=6`, `ood_max_steps=10`, `kl_beta=0.05`, `prior_lambda=0.35`, detached diagnostics, cadence 1 — i.e. the Issue #1 configuration):

| Arm | Flags | JSON |
|---|---|---|
| Issue #1 (M4 Pro, published) | none | `tier1_pointer_chase_5seed.json` |
| no warmup (M4) — matched baseline | none | `tier1_pointer_chase_nowarmup_macmini_5seed.json` |
| linear warmup 10 ep (M4) | `--kl-warmup-epochs 10` (β ramps 0→0.05 per step over epochs 0–9, then holds) | `tier1_pointer_chase_klwarmup10_5seed.json` |
| β=0 for 10 ep + ramp 5 (M4) | `--kl-warmup-delay-epochs 10 --kl-warmup-epochs 5` (pretrain-then-halt) | `tier1_pointer_chase_kldelay10_ramp5_5seed.json` |

**Hardware / software.** Apple M4 Mac mini (10-core CPU, 16 GB), `--device cpu`, PyTorch 2.15.0, Python 3.13.18, 4 intra-op threads, runs sequential and uncontended. Code at `fb81d9e` (pre-rebase SHA recorded in the sidecars; after rebasing onto `main` the Tier 1 files `model.py`, `tasks.py`, `probes.py`, `train_tier1.py` are byte-identical in `905bfd1`; the `git_dirty` flag in the `.meta.json` sidecars reflects an uncommitted docs-only edit to `code/README.md` during the runs; the training code was identical to that commit). Wall time ≈ 28–29 min per 40-run arm. MPS was tried (all modes incl. `torch.func.jvp` ran without error) but was not faster than CPU at d_model=64 / batch 64, so CPU was used to match Issue #1's device.

**Why a matched baseline.** Issue #1's numbers do not reproduce bit-for-bit on a different machine: unmodified `main` on this M4 gives `pondernet` seed 0 = 65.0% ID (Issue #1: 67.0%), and merely changing the CPU thread count (1 / 4 / 12) moves the same run between 64.7% and 66.0%. Training is chaotic w.r.t. floating-point summation order, so every comparison below is against the same-machine `no warmup (M4)` arm. With the flags at their default (0), the new code is bit-identical to `main` on the same machine (verified on `pondernet` seed 0), and `fixed` (which ignores KL) is bit-identical across all three M4 arms.

## Findings

1. **Linear KL warmup over 10 epochs: null.** Of the 42 paired per-seed comparisons vs the matched baseline (7 adaptive modes × ID acc, OOD acc, mean steps, depth ρ, k=3 acc, k=4 acc), only one 95% interval excludes zero — `jgar_hutch` k=3 accuracy, −3.8 ± 1.3 pp (0/5 seeds), i.e. *against* warmup — which is about what chance alone predicts (~2 of 42). Averaging the 7 adaptive modes within each seed (n=5 seeds): ΔID = −0.2 ± 9.7 pp, ΔOOD = −0.9 ± 1.5 pp, Δρ = +0.00 ± 0.24, Δk=3 = −3.3 ± 6.6 pp, Δk=4 = +1.4 ± 9.9 pp (mean ± 95% t half-width). `jgar_full` had the largest favourable mean (+12.4 ± 25.3 pp ID, 4/5 seeds) driven by one grokked seed (seed 0: 94.7%, ρ=+0.86); this is within noise.
2. **Pretrain-then-halt (β=0 for 10 epochs) is clearly worse.** Seed-level ΔID = −12.9 ± 6.2 pp (all 5 seeds negative; 5/35 mode-seed wins), Δk=2 = −35.0 ± 16.3 pp, Δsteps = −0.33 ± 0.19, Δρ = −0.21 ± 0.29. No adaptive run in this arm reached ≥85% ID.
3. **Mechanism — the Issue #1 diagnosis is not supported.** The per-epoch `train_log` shows that with β=0 the PonderNet expected-loss objective alone collapses the halting distribution (likely because the step-1 readout learns 1-hop fastest and attracts the halting mass — inferred, not directly measured) to the first step (mean training E[T] 1.06–1.24 during epochs 1–9; the halting-gate bias is initialised at −1.5, i.e. E[T] ≈ 3.9 for an untrained gate), so later recurrent steps receive almost no task gradient (training CE stalls at ≈1.9 vs 1.54 for the baseline at epoch 10). Turning KL on pulls E[T] back up toward the prior. In the no-warmup baseline the KL term is near zero early (≈0.01–0.06 nats in epochs 0–2, since E[T] ≈ 2.3 is already close to the prior mean 2.86) and only grows later as models push past the prior. In this setup the geometric-prior KL is a *depth-supporting* force, not the cause of the early quit.
4. **k=3,4 under-training is not specific to adaptive halting.** On this machine `fixed` T=6 itself reaches only 58.9% / 57.9% on k=3 / k=4 (71.6 ± 24.6% ID; 2/5 seeds grok to ≥95%, 3/5 stall at 46–66%) and its training CE is still 0.62 at epoch 29. The 30-epoch budget is marginal even without halting, so grokking is seed-dependent and dominates the variance.
5. **Depth alignment** does not improve: per-mode mean ρ ranges from −0.42 to +0.19 across the M4 arms, every positive mean within 1 SD of zero (E[T|k] peaks at k=2 and falls for unsolved k=3,4). When a run groks, ρ snaps positive (baseline `jgar_fd` s3: 100%, ρ=+0.91; warmup `jgar_fd` s0: 93.2%, ρ=+0.93; warmup `jgar_full` s0: 94.7%, ρ=+0.86), consistent with Issue #1.

**Suggested next experiments.** (a) Deep supervision / uniform step weighting during warmup (train every step's CE, not the p_t-weighted expectation) so late steps get gradient before halting is learned; (b) a longer budget (≥60 epochs) so `fixed` reliably groks before comparing controllers; (c) a halting-bias init or prior with larger E[T] (e.g. `prior_lambda` 0.2).

![comparison](tier1_pointer_chase_klwarmup_compare.png)

---

## Summary (mean ± SD over seeds)

| Mode | Arm | ID Acc (%) | OOD Acc (%) | Mean Steps (ID) | Depth ρ (ID) | Train s / seed |
|---|---|---:|---:|---:|---:|---:|
| `fixed` | Issue #1 (M4 Pro) | 86.1 ± 15.4 | 30.0 ± 1.5 | 6.00 ± 0.00 | 0.000 ± 0.000 | 25.5 |
| `fixed` | no warmup (M4) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 20.7 |
| `fixed` | linear warmup 10 ep (M4) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 20.3 |
| `fixed` | β=0 for 10 ep + ramp 5 (M4) | 71.6 ± 24.6 | 28.1 ± 4.1 | 6.00 ± 0.00 | 0.000 ± 0.000 | 21.3 |
| `pondernet` | Issue #1 (M4 Pro) | 67.8 ± 22.5 | 29.5 ± 2.0 | 3.65 ± 0.49 | 0.054 ± 0.519 | 26.2 |
| `pondernet` | no warmup (M4) | 58.0 ± 10.9 | 30.7 ± 1.4 | 3.51 ± 0.24 | 0.036 ± 0.335 | 21.7 |
| `pondernet` | linear warmup 10 ep (M4) | 59.8 ± 7.5 | 29.2 ± 2.5 | 3.61 ± 0.20 | -0.111 ± 0.128 | 22.2 |
| `pondernet` | β=0 for 10 ep + ramp 5 (M4) | 44.1 ± 2.7 | 28.2 ± 5.0 | 3.06 ± 0.15 | -0.338 ± 0.040 | 21.8 |
| `residual_only` | Issue #1 (M4 Pro) | 56.5 ± 10.2 | 31.0 ± 3.3 | 3.60 ± 0.29 | -0.173 ± 0.147 | 26.4 |
| `residual_only` | no warmup (M4) | 59.9 ± 15.9 | 30.9 ± 3.1 | 3.56 ± 0.17 | -0.235 ± 0.235 | 21.4 |
| `residual_only` | linear warmup 10 ep (M4) | 59.9 ± 9.4 | 30.9 ± 3.9 | 3.77 ± 0.37 | -0.073 ± 0.385 | 21.0 |
| `residual_only` | β=0 for 10 ep + ramp 5 (M4) | 50.1 ± 8.3 | 30.5 ± 3.4 | 3.40 ± 0.12 | -0.153 ± 0.243 | 22.1 |
| `random_probe` | Issue #1 (M4 Pro) | 60.0 ± 8.9 | 31.1 ± 0.6 | 3.46 ± 0.09 | -0.280 ± 0.146 | 26.5 |
| `random_probe` | no warmup (M4) | 63.7 ± 11.8 | 31.1 ± 3.3 | 3.64 ± 0.23 | -0.005 ± 0.232 | 22.2 |
| `random_probe` | linear warmup 10 ep (M4) | 62.1 ± 4.5 | 29.7 ± 3.4 | 3.57 ± 0.22 | -0.257 ± 0.225 | 23.5 |
| `random_probe` | β=0 for 10 ep + ramp 5 (M4) | 48.4 ± 9.3 | 30.6 ± 3.9 | 3.38 ± 0.24 | -0.314 ± 0.183 | 22.2 |
| `jgar_dir` | Issue #1 (M4 Pro) | 60.9 ± 15.2 | 32.0 ± 3.2 | 3.50 ± 0.18 | -0.274 ± 0.299 | 71.1 |
| `jgar_dir` | no warmup (M4) | 57.1 ± 9.5 | 31.9 ± 3.8 | 3.50 ± 0.24 | -0.132 ± 0.298 | 58.8 |
| `jgar_dir` | linear warmup 10 ep (M4) | 57.1 ± 9.5 | 30.5 ± 2.0 | 3.47 ± 0.31 | -0.021 ± 0.114 | 66.8 |
| `jgar_dir` | β=0 for 10 ep + ramp 5 (M4) | 48.7 ± 8.1 | 29.9 ± 3.3 | 3.46 ± 0.20 | -0.186 ± 0.158 | 59.6 |
| `jgar_fd` | Issue #1 (M4 Pro) | 60.6 ± 14.1 | 32.2 ± 3.4 | 3.67 ± 0.38 | 0.020 ± 0.239 | 37.5 |
| `jgar_fd` | no warmup (M4) | 68.5 ± 19.0 | 31.5 ± 3.6 | 3.73 ± 0.32 | 0.005 ± 0.541 | 29.7 |
| `jgar_fd` | linear warmup 10 ep (M4) | 62.3 ± 19.1 | 31.4 ± 1.3 | 3.73 ± 0.54 | 0.088 ± 0.484 | 31.5 |
| `jgar_fd` | β=0 for 10 ep + ramp 5 (M4) | 51.1 ± 10.4 | 30.9 ± 4.0 | 3.23 ± 0.15 | -0.358 ± 0.273 | 30.6 |
| `jgar_hutch` | Issue #1 (M4 Pro) | 54.7 ± 9.7 | 28.6 ± 2.0 | 3.67 ± 0.07 | -0.220 ± 0.169 | 71.6 |
| `jgar_hutch` | no warmup (M4) | 53.7 ± 9.5 | 31.4 ± 3.9 | 3.60 ± 0.27 | -0.093 ± 0.276 | 60.6 |
| `jgar_hutch` | linear warmup 10 ep (M4) | 45.8 ± 4.4 | 28.1 ± 0.8 | 3.44 ± 0.19 | -0.344 ± 0.157 | 60.1 |
| `jgar_hutch` | β=0 for 10 ep + ramp 5 (M4) | 40.6 ± 7.7 | 29.5 ± 2.9 | 2.89 ± 0.31 | -0.263 ± 0.229 | 63.4 |
| `jgar_full` | Issue #1 (M4 Pro) | 61.1 ± 7.6 | 32.6 ± 3.4 | 3.60 ± 0.18 | -0.138 ± 0.144 | 114.8 |
| `jgar_full` | no warmup (M4) | 54.1 ± 8.8 | 29.6 ± 2.4 | 3.38 ± 0.21 | -0.121 ± 0.264 | 95.1 |
| `jgar_full` | linear warmup 10 ep (M4) | 66.5 ± 17.8 | 30.6 ± 3.2 | 3.68 ± 0.24 | 0.185 ± 0.445 | 94.5 |
| `jgar_full` | β=0 for 10 ep + ramp 5 (M4) | 42.0 ± 5.5 | 29.6 ± 3.3 | 3.16 ± 0.40 | -0.418 ± 0.150 | 98.6 |

## Per-depth ID accuracy (mean E[T|k] in parentheses), mean over seeds

| Mode | Arm | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|---|
| `fixed` | Issue #1 (M4 Pro) | 99.9% (6.00) | 94.6% (6.00) | 76.5% (6.00) | 72.3% (6.00) |
| `fixed` | no warmup (M4) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `fixed` | linear warmup 10 ep (M4) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `fixed` | β=0 for 10 ep + ramp 5 (M4) | 99.9% (6.00) | 68.9% (6.00) | 58.9% (6.00) | 57.9% (6.00) |
| `pondernet` | Issue #1 (M4 Pro) | 99.9% (3.12) | 71.2% (3.96) | 56.2% (3.94) | 44.8% (3.60) |
| `pondernet` | no warmup (M4) | 99.2% (3.00) | 71.4% (4.40) | 25.6% (3.23) | 34.7% (3.34) |
| `pondernet` | linear warmup 10 ep (M4) | 98.9% (3.14) | 81.4% (4.83) | 23.7% (3.10) | 34.4% (3.26) |
| `pondernet` | β=0 for 10 ep + ramp 5 (M4) | 93.9% (3.85) | 24.8% (2.83) | 24.6% (2.78) | 34.9% (2.81) |
| `residual_only` | Issue #1 (M4 Pro) | 99.9% (3.25) | 70.9% (4.45) | 23.9% (3.43) | 32.3% (3.23) |
| `residual_only` | no warmup (M4) | 99.2% (3.20) | 68.0% (4.31) | 40.2% (3.66) | 31.7% (2.99) |
| `residual_only` | linear warmup 10 ep (M4) | 99.9% (3.24) | 75.3% (4.48) | 30.5% (3.88) | 34.7% (3.42) |
| `residual_only` | β=0 for 10 ep + ramp 5 (M4) | 98.1% (3.11) | 47.4% (4.24) | 23.8% (3.15) | 32.8% (3.10) |
| `random_probe` | Issue #1 (M4 Pro) | 100.0% (3.12) | 80.8% (4.59) | 26.1% (2.99) | 31.9% (3.05) |
| `random_probe` | no warmup (M4) | 99.9% (3.14) | 83.8% (4.31) | 37.0% (3.68) | 32.7% (3.37) |
| `random_probe` | linear warmup 10 ep (M4) | 99.9% (3.16) | 89.2% (4.91) | 24.2% (3.09) | 33.2% (3.02) |
| `random_probe` | β=0 for 10 ep + ramp 5 (M4) | 94.5% (3.49) | 42.5% (3.83) | 24.7% (3.13) | 33.4% (3.08) |
| `jgar_dir` | Issue #1 (M4 Pro) | 99.9% (3.24) | 70.4% (4.22) | 39.2% (3.48) | 33.6% (2.97) |
| `jgar_dir` | no warmup (M4) | 99.3% (3.18) | 70.5% (4.40) | 24.1% (3.22) | 34.2% (3.13) |
| `jgar_dir` | linear warmup 10 ep (M4) | 99.9% (3.10) | 70.0% (4.10) | 24.4% (3.28) | 32.7% (3.33) |
| `jgar_dir` | β=0 for 10 ep + ramp 5 (M4) | 98.7% (3.40) | 41.1% (3.85) | 25.0% (3.37) | 31.2% (3.20) |
| `jgar_fd` | Issue #1 (M4 Pro) | 99.0% (3.18) | 71.2% (4.13) | 40.8% (3.84) | 31.3% (3.45) |
| `jgar_fd` | no warmup (M4) | 100.0% (3.12) | 85.6% (4.55) | 43.4% (3.64) | 44.3% (3.50) |
| `jgar_fd` | linear warmup 10 ep (M4) | 99.9% (3.17) | 72.4% (4.20) | 36.3% (3.74) | 41.2% (3.75) |
| `jgar_fd` | β=0 for 10 ep + ramp 5 (M4) | 99.7% (3.23) | 49.0% (3.94) | 25.1% (2.97) | 32.5% (2.79) |
| `jgar_hutch` | Issue #1 (M4 Pro) | 98.8% (3.34) | 63.2% (4.45) | 26.5% (3.59) | 30.3% (3.24) |
| `jgar_hutch` | no warmup (M4) | 99.7% (3.18) | 59.6% (4.58) | 26.4% (3.33) | 30.8% (3.29) |
| `jgar_hutch` | linear warmup 10 ep (M4) | 95.6% (3.34) | 35.8% (4.12) | 22.6% (3.21) | 30.2% (3.04) |
| `jgar_hutch` | β=0 for 10 ep + ramp 5 (M4) | 80.3% (3.40) | 23.9% (2.69) | 24.7% (2.78) | 34.8% (2.71) |
| `jgar_full` | Issue #1 (M4 Pro) | 100.0% (3.17) | 82.9% (4.60) | 26.1% (3.45) | 35.2% (3.16) |
| `jgar_full` | no warmup (M4) | 99.7% (3.07) | 59.3% (4.11) | 27.1% (3.18) | 31.0% (3.13) |
| `jgar_full` | linear warmup 10 ep (M4) | 99.5% (3.16) | 84.8% (4.12) | 39.1% (3.59) | 42.7% (3.81) |
| `jgar_full` | β=0 for 10 ep + ramp 5 (M4) | 89.6% (3.57) | 24.8% (3.35) | 23.8% (2.94) | 31.6% (2.75) |

## Paired deltas: linear warmup 10 ep (M4) vs no warmup (M4)

Per-seed paired Δ = (linear warmup 10 ep (M4)) − (no warmup (M4)); same seed ⇒ identical data splits & init. Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.

| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.00 ± 0.00 (0/5) | +0.000 ± 0.000 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | +1.8 ± 15.5 (3/5) | -1.5 ± 3.7 (2/5) | +0.10 ± 0.37 (3/5) | -0.148 ± 0.476 (1/5) | -1.9 ± 5.6 (2/5) | -0.3 ± 4.9 (3/5) |
| `residual_only` | +0.0 ± 20.1 (2/5) | +0.0 ± 1.1 (2/5) | +0.21 ± 0.49 (3/5) | +0.162 ± 0.684 (3/5) | -9.7 ± 39.0 (2/5) | +3.0 ± 4.7 (3/5) |
| `random_probe` | -1.7 ± 15.3 (2/5) | -1.4 ± 2.9 (2/5) | -0.07 ± 0.42 (3/5) | -0.252 ± 0.403 (2/5) | -12.9 ± 29.1 (0/5) | +0.5 ± 5.7 (2/5) |
| `jgar_dir` | -0.0 ± 16.0 (3/5) | -1.5 ± 5.6 (2/5) | -0.03 ± 0.57 (3/5) | +0.111 ± 0.486 (2/5) | +0.4 ± 3.9 (3/5) | -1.5 ± 4.8 (2/5) |
| `jgar_fd` | -6.2 ± 29.4 (2/5) | -0.0 ± 4.6 (3/5) | -0.01 ± 0.69 (1/5) | +0.084 ± 0.907 (3/5) | -7.1 ± 59.9 (1/5) | -3.1 ± 50.7 (3/5) |
| `jgar_hutch` | -7.9 ± 13.9 (2/5) | -3.2 ± 5.8 (2/5) | -0.16 ± 0.42 (1/5) | -0.252 ± 0.325 (1/5) | -3.8 ± 1.3 (0/5) | -0.6 ± 5.5 (2/5) |
| `jgar_full` | +12.4 ± 25.3 (4/5) | +1.0 ± 3.9 (3/5) | +0.30 ± 0.38 (4/5) | +0.306 ± 0.623 (3/5) | +12.0 ± 39.2 (1/5) | +11.7 ± 25.1 (5/5) |

## Paired deltas: β=0 for 10 ep + ramp 5 (M4) vs no warmup (M4)

Per-seed paired Δ = (β=0 for 10 ep + ramp 5 (M4)) − (no warmup (M4)); same seed ⇒ identical data splits & init. Mean Δ ± 95% t-interval half-width (n = seeds); “wins” = seeds where Δ > 0.

| Mode | Δ ID Acc (pp) | Δ OOD Acc (pp) | Δ Mean Steps | Δ Depth ρ | Δ k=3 Acc (pp) | Δ k=4 Acc (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) | +0.00 ± 0.00 (0/5) | +0.000 ± 0.000 (0/5) | +0.0 ± 0.0 (0/5) | +0.0 ± 0.0 (0/5) |
| `pondernet` | -14.0 ± 14.4 (1/5) | -2.5 ± 6.8 (2/5) | -0.45 ± 0.44 (0/5) | -0.374 ± 0.426 (0/5) | -1.0 ± 6.4 (2/5) | +0.2 ± 3.7 (3/5) |
| `residual_only` | -9.8 ± 13.0 (2/5) | -0.4 ± 3.3 (1/5) | -0.15 ± 0.17 (0/5) | +0.082 ± 0.522 (4/5) | -16.4 ± 38.3 (1/5) | +1.1 ± 4.5 (3/5) |
| `random_probe` | -15.3 ± 20.2 (1/5) | -0.5 ± 4.0 (2/5) | -0.26 ± 0.49 (1/5) | -0.309 ± 0.198 (0/5) | -12.4 ± 28.4 (1/5) | +0.7 ± 3.3 (2/5) |
| `jgar_dir` | -8.5 ± 12.8 (0/5) | -2.0 ± 4.9 (2/5) | -0.04 ± 0.41 (2/5) | -0.055 ± 0.524 (2/5) | +0.9 ± 4.3 (3/5) | -3.0 ± 5.3 (1/5) |
| `jgar_fd` | -17.4 ± 19.9 (0/5) | -0.5 ± 3.9 (2/5) | -0.50 ± 0.23 (0/5) | -0.363 ± 0.537 (1/5) | -18.3 ± 39.3 (0/5) | -11.8 ± 42.2 (3/5) |
| `jgar_hutch` | -13.1 ± 15.3 (1/5) | -1.9 ± 5.4 (1/5) | -0.71 ± 0.48 (0/5) | -0.170 ± 0.466 (1/5) | -1.7 ± 6.1 (2/5) | +4.0 ± 2.7 (5/5) |
| `jgar_full` | -12.1 ± 15.5 (0/5) | +0.1 ± 6.1 (3/5) | -0.22 ± 0.52 (3/5) | -0.297 ± 0.417 (1/5) | -3.3 ± 3.6 (0/5) | +0.6 ± 1.4 (4/5) |

## Per-seed ID accuracy (ρ)

| Mode | Arm | per-seed ID Acc % (ρ) |
|---|---|---|
| `fixed` | Issue #1 (M4 Pro) | s0: 74.5 (+0.00), s1: 65.3 (+0.00), s2: 92.8 (+0.00), s3: 98.0 (+0.00), s4: 100.0 (+0.00) |
| `fixed` | no warmup (M4) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `fixed` | linear warmup 10 ep (M4) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `fixed` | β=0 for 10 ep + ramp 5 (M4) | s0: 65.8 (+0.00), s1: 51.2 (+0.00), s2: 95.3 (+0.00), s3: 46.3 (+0.00), s4: 99.3 (+0.00) |
| `pondernet` | Issue #1 (M4 Pro) | s0: 67.0 (-0.13), s1: 96.8 (+0.93), s2: 45.2 (-0.30), s3: 46.8 (-0.33), s4: 83.0 (+0.11) |
| `pondernet` | no warmup (M4) | s0: 65.0 (-0.18), s1: 67.8 (+0.62), s2: 43.2 (-0.15), s3: 49.8 (-0.00), s4: 64.3 (-0.11) |
| `pondernet` | linear warmup 10 ep (M4) | s0: 65.7 (+0.06), s1: 65.5 (-0.16), s2: 64.7 (-0.18), s3: 51.8 (-0.02), s4: 51.5 (-0.25) |
| `pondernet` | β=0 for 10 ep + ramp 5 (M4) | s0: 47.8 (-0.27), s1: 41.2 (-0.34), s2: 43.7 (-0.36), s3: 45.5 (-0.37), s4: 42.2 (-0.35) |
| `residual_only` | Issue #1 (M4 Pro) | s0: 65.8 (-0.36), s1: 44.5 (-0.27), s2: 62.7 (-0.13), s3: 63.3 (+0.03), s4: 46.3 (-0.14) |
| `residual_only` | no warmup (M4) | s0: 83.8 (+0.01), s1: 46.5 (-0.01), s2: 44.2 (-0.24), s3: 63.5 (-0.46), s4: 61.5 (-0.48) |
| `residual_only` | linear warmup 10 ep (M4) | s0: 67.2 (-0.32), s1: 49.0 (-0.52), s2: 69.7 (+0.46), s3: 62.8 (+0.14), s4: 51.0 (-0.12) |
| `residual_only` | β=0 for 10 ep + ramp 5 (M4) | s0: 63.7 (-0.57), s1: 48.7 (-0.01), s2: 44.3 (-0.11), s3: 51.0 (-0.11), s4: 42.8 (+0.04) |
| `random_probe` | Issue #1 (M4 Pro) | s0: 66.2 (-0.15), s1: 66.0 (-0.28), s2: 45.0 (-0.18), s3: 59.0 (-0.26), s4: 64.0 (-0.52) |
| `random_probe` | no warmup (M4) | s0: 79.0 (+0.40), s1: 63.8 (-0.02), s2: 45.8 (-0.12), s3: 64.7 (-0.17), s4: 65.3 (-0.11) |
| `random_probe` | linear warmup 10 ep (M4) | s0: 65.5 (-0.18), s1: 64.2 (-0.53), s2: 63.8 (-0.12), s3: 54.2 (-0.00), s4: 62.7 (-0.45) |
| `random_probe` | β=0 for 10 ep + ramp 5 (M4) | s0: 42.3 (-0.04), s1: 47.2 (-0.46), s2: 47.7 (-0.43), s3: 64.2 (-0.22), s4: 40.7 (-0.43) |
| `jgar_dir` | Issue #1 (M4 Pro) | s0: 84.7 (-0.09), s1: 47.2 (-0.51), s2: 47.8 (-0.47), s3: 61.8 (+0.16), s4: 63.2 (-0.47) |
| `jgar_dir` | no warmup (M4) | s0: 65.5 (+0.11), s1: 48.2 (+0.12), s2: 45.5 (-0.45), s3: 63.2 (+0.02), s4: 63.3 (-0.46) |
| `jgar_dir` | linear warmup 10 ep (M4) | s0: 47.7 (-0.15), s1: 45.8 (-0.03), s2: 63.8 (+0.16), s3: 63.8 (-0.07), s4: 64.3 (-0.01) |
| `jgar_dir` | β=0 for 10 ep + ramp 5 (M4) | s0: 46.7 (-0.20), s1: 46.5 (-0.45), s2: 44.7 (-0.02), s3: 62.8 (-0.13), s4: 42.7 (-0.13) |
| `jgar_fd` | Issue #1 (M4 Pro) | s0: 65.3 (-0.00), s1: 47.2 (-0.09), s2: 45.3 (-0.28), s3: 78.5 (+0.36), s4: 66.5 (+0.12) |
| `jgar_fd` | no warmup (M4) | s0: 66.5 (+0.00), s1: 48.3 (-0.46), s2: 62.8 (-0.07), s3: 100.0 (+0.91), s4: 64.8 (-0.37) |
| `jgar_fd` | linear warmup 10 ep (M4) | s0: 93.2 (+0.93), s1: 45.2 (-0.16), s2: 63.3 (-0.26), s3: 62.5 (-0.10), s4: 47.5 (+0.03) |
| `jgar_fd` | β=0 for 10 ep + ramp 5 (M4) | s0: 64.7 (-0.54), s1: 45.3 (-0.64), s2: 44.8 (-0.47), s3: 59.5 (-0.02), s4: 41.0 (-0.12) |
| `jgar_hutch` | Issue #1 (M4 Pro) | s0: 44.3 (-0.29), s1: 47.8 (-0.36), s2: 64.8 (-0.10), s3: 65.2 (+0.01), s4: 51.5 (-0.37) |
| `jgar_hutch` | no warmup (M4) | s0: 64.8 (-0.14), s1: 48.7 (-0.07), s2: 48.7 (-0.52), s3: 62.8 (+0.22), s4: 43.7 (+0.05) |
| `jgar_hutch` | linear warmup 10 ep (M4) | s0: 39.2 (-0.46), s1: 48.8 (-0.31), s2: 46.2 (-0.36), s3: 50.5 (-0.10), s4: 44.3 (-0.50) |
| `jgar_hutch` | β=0 for 10 ep + ramp 5 (M4) | s0: 46.2 (-0.55), s1: 46.8 (-0.47), s2: 29.5 (-0.04), s3: 35.5 (-0.10), s4: 45.0 (-0.15) |
| `jgar_full` | Issue #1 (M4 Pro) | s0: 63.7 (-0.26), s1: 64.8 (-0.25), s2: 63.7 (-0.18), s3: 65.7 (+0.09), s4: 47.5 (-0.10) |
| `jgar_full` | no warmup (M4) | s0: 48.0 (+0.15), s1: 48.8 (-0.25), s2: 63.5 (-0.51), s3: 64.0 (+0.08), s4: 46.3 (-0.07) |
| `jgar_full` | linear warmup 10 ep (M4) | s0: 94.7 (+0.86), s1: 64.8 (+0.21), s2: 64.0 (+0.28), s3: 64.2 (-0.27), s4: 45.0 (-0.16) |
| `jgar_full` | β=0 for 10 ep + ramp 5 (M4) | s0: 42.7 (-0.55), s1: 46.2 (-0.53), s2: 45.7 (-0.36), s3: 32.5 (-0.47), s4: 43.2 (-0.19) |
