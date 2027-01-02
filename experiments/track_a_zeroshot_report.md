# Track A Confirmatory Report: Zero-Shot Test-Time Stopping (No Learned Gate, n=15 Fresh Seeds: 1–15)

## Sparse probing correction

> [!WARNING]
> We withdraw the secondary $m=2$ results for stopping rules that use a Jacobian probe. The evaluator used a fresh score at every step to choose when to stop, but charged for a probe only every other step. The eight primary tests at matched recurrent steps and the $m=1$ comparisons are unchanged.

The six-step language model would probe at steps 1, 3 and 5. If a token continues past step 1, the next chance to stop is step 3. Tokens still active after step 5 stop at step 6. Changing the probe cost alone cannot recover the predictions at these exits.

**Using the archive.** The [original report](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/blob/901827c0e593bdc6824f0e865e3aa05692ac5e39/experiments/track_a_zeroshot_report.md) and JSON files preserve the original analysis.

- Exclude the `*_m2` fields for probe-based rules in the Maze (ID and OOD) and language model seed files. Both `*_m2_*` secondary tests and their confidence intervals are also withdrawn.
- Regenerating this report from the archived averages reproduces the error. Reevaluate each example using its per-step scores and outcomes. Use fresh output paths so the runner does not skip the 15 existing seeds per task.

Pre-registration: [`track_a_zeroshot_PREREG.md`](track_a_zeroshot_PREREG.md) (committed prior to all seeds `1–15`).
Data: `experiments/track_a_maze_15seed.json`, `experiments/track_a_lm_15seed.json` | Machine-readable tests: `experiments/track_a_zeroshot_per_seed_tests.json`.

## 1. Pre-Registered Primary Verdicts (Within-Checkpoint Paired Student-t, Holm–Bonferroni α = 0.05)

### Family 1 — Tier 2 ($7\times 7$ Grid Maze, Anytime Uniform Backbone, $T_{\max}=8$)

| ID | Comparison | Dir | n | Paired Δ (95% t-CI) | Two-sided p | Holm | Wins | Target Δ | Verdict |
|---|---|---|---:|---|---:|---|---:|---:|---|
| **M1** | `kappa_g − delta` ID Exact @ $\bar{T}=3.0$ | `+` | 15 | -0.46 ± 0.78 pp ([-1.24, +0.32]) | 0.2291 | fail | 6/15 | 1.0 pp | **not resolved — null within target margin** |
| **M2** | `kappa_g − delta` ID AUC $\bar{T}\in[2,7]$ | `+` | 15 | +0.34 ± 0.13 pp ([+0.21, +0.47]) | 6.513e-05 | reject | 14/15 | 0.5 pp | **supported** |
| **M3** | `kappa_g − fixed_step` ID AUC $\bar{T}\in[2,7]$ | `+` | 15 | -0.19 ± 0.17 pp ([-0.36, -0.02]) | 0.0315 | fail | 3/15 | 0.5 pp | **contradicted** |
| **M4** | `kappa_g − delta` Depth $\rho(T, d^*)$ @ $\bar{T}=3.0$ | `+` | 15 | +0.124 ± 0.091 ([+0.033, +0.216]) | 0.01125 | reject | 13/15 | 0.150 | **supported** |

### Family 2 — Tier 3 (WikiText-2 Byte Causal LM, Pure 1L-Recurrent Anytime Backbone `0+1L`, $T_{\max}=6$)

| ID | Comparison | Dir | n | Paired Δ NLL (95% t-CI) | Two-sided p | Holm | Wins | Target Δ | Verdict |
|---|---|---|---:|---|---:|---|---:|---:|---|
| **L1** | `kappa_g − delta` Val NLL AUC $\bar{T}\in[2,5]$ | `−` | 15 | -0.00073 ± 0.00020 nats ([-0.00092, -0.00053]) | 1.438e-06 | reject | 15/15 | 0.0005 | **supported** |
| **L2** | `kappa_g − fixed_step` Val NLL AUC $\bar{T}\in[2,5]$ | `−` | 15 | -0.00049 ± 0.00015 nats ([-0.00064, -0.00034]) | 6.364e-06 | reject | 15/15 | 0.0005 | **supported** |
| **L3** | `kappa_g − entropy` Val NLL AUC $\bar{T}\in[2,5]$ | `−` | 15 | -0.0301 ± 0.0009 nats ([-0.0311, -0.0292]) | 2.391e-19 | reject | 15/15 | 0.0100 | **supported** |
| **L4** | `kappa_g − delta` Val NLL @ $\bar{T}=3.0$ | `−` | 15 | -0.00042 ± 0.00029 nats ([-0.00071, -0.00013]) | 0.008005 | reject | 12/15 | 0.0005 | **supported** |

**Archived figure.** The [original Pareto plots and paired verdicts](track_a_zeroshot_pareto.png) include withdrawn $m=2$ curves and uncertainty bands in panels B (Maze) and E (language model). The other curves and panels are unaffected.

## 2. Full Rule-by-Rule Summary Tables (Mean ± SD, 95% Student-t Half-Width)

### Tier 2 Maze ($7\times 7$, 160K params)

| Rule | Category | Exact @ T=3.0 (%) | AUC [2,7] (%) | Depth ρ @ T=3.0 | AUC @ Passes (m=1) | AUC @ Passes (m=2) |
|---|---|---:|---:|---:|---:|---:|
| `oracle` | Ceiling | 94.86 ± 1.56 (95% ±0.87) | 96.08 ± 0.48 (95% ±0.76) [n=4/15] | 0.341 ± 0.072 (95% ±0.040) | 96.08 ± 0.48 (95% ±0.76) [n=4/15] | 96.08 ± 0.48 (95% ±0.76) [n=4/15] |
| `max_cell_entropy` | Readout | 93.48 ± 3.00 (95% ±1.66) | 93.22 ± 2.39 (95% ±1.32) | 0.414 ± 0.069 (95% ±0.038) | 93.22 ± 2.39 (95% ±1.32) | 93.22 ± 2.39 (95% ±1.32) |
| `entropy` | Readout | 92.99 ± 3.37 (95% ±1.87) | 92.84 ± 2.50 (95% ±1.39) | 0.523 ± 0.079 (95% ±0.044) | 92.84 ± 2.50 (95% ±1.39) | 92.84 ± 2.50 (95% ±1.39) |
| `logit_kl` | Readout | 91.38 ± 3.54 (95% ±1.96) | 92.43 ± 2.43 (95% ±1.35) | 0.324 ± 0.080 (95% ±0.044) | 92.43 ± 2.43 (95% ±1.35) | 92.43 ± 2.43 (95% ±1.35) |
| `fixed_step` | Static | 91.03 ± 2.68 (95% ±1.48) | 91.60 ± 2.38 (95% ±1.32) | 0.000 ± 0.000 (95% ±0.000) | 91.60 ± 2.38 (95% ±1.32) | 91.60 ± 2.38 (95% ±1.32) |
| `kappa_g` | Hidden J_G | 89.64 ± 3.92 (95% ±2.17) | 91.41 ± 2.53 (95% ±1.40) | -0.024 ± 0.109 (95% ±0.061) | 73.06 ± 6.00 (95% ±3.32) | **Withdrawn** |
| `kappa_g_rel` | Hidden J_G | 89.33 ± 3.97 (95% ±2.20) | 91.38 ± 2.53 (95% ±1.40) | -0.041 ± 0.136 (95% ±0.075) | 73.02 ± 5.94 (95% ±3.29) | **Withdrawn** |
| `kappa_g_smooth_rho` | Hidden J_G | 88.30 ± 4.28 (95% ±2.37) | 91.08 ± 2.66 (95% ±1.47) | -0.049 ± 0.129 (95% ±0.071) | 72.50 ± 6.14 (95% ±3.40) | **Withdrawn** |
| `max_cell_kappa_g` | Hidden J_G | 89.14 ± 3.81 (95% ±2.11) | 91.23 ± 2.55 (95% ±1.41) | 0.005 ± 0.101 (95% ±0.056) | 71.78 ± 6.19 (95% ±3.43) | **Withdrawn** |
| `kappa_g_contractive` | Hidden J_G | 72.11 ± 7.73 (95% ±4.91) [n=12/15] | 81.46 ± 4.09 (95% ±3.14) [n=9/15] | 0.049 ± 0.133 (95% ±0.073) | 56.03 ± 5.85 (95% ±14.53) [n=3/15] | **Withdrawn** |
| `max_cell_delta` | Hidden δ | 87.87 ± 3.25 (95% ±1.80) | 90.82 ± 2.48 (95% ±1.37) | -0.270 ± 0.107 (95% ±0.059) | 90.82 ± 2.48 (95% ±1.37) | 90.82 ± 2.48 (95% ±1.37) |
| `delta` | Hidden δ | 90.10 ± 3.30 (95% ±1.83) | 91.07 ± 2.45 (95% ±1.36) | -0.148 ± 0.123 (95% ±0.068) | 91.07 ± 2.45 (95% ±1.36) | 91.07 ± 2.45 (95% ±1.36) |
| `random_exit` | Control | 69.93 ± 5.73 (95% ±3.18) | 78.59 ± 4.08 (95% ±2.26) | -0.022 ± 0.043 (95% ±0.024) | 78.59 ± 4.08 (95% ±2.26) | 78.59 ± 4.08 (95% ±2.26) |

### Tier 3 WikiText-2 Byte Causal LM (`0+1L`, 987,905 params)

| Rule | Category | Val PPL @ T=3.0 ↓ | AUC PPL [2,5] ↓ | Surp ρ @ T=3.0 | AUC PPL @ Passes (m=1) ↓ | AUC PPL @ Passes (m=2) ↓ |
|---|---|---:|---:|---:|---:|---:|
| `oracle` | Ceiling | 8.507 ± 0.091 (95% ±0.050) | 8.671 ± 0.092 (95% ±0.051) | -0.014 ± 0.020 (95% ±0.011) | 8.671 ± 0.092 (95% ±0.051) | 8.671 ± 0.092 (95% ±0.051) |
| `logit_kl` | Readout | 9.506 ± 0.089 (95% ±0.049) | 9.510 ± 0.090 (95% ±0.050) | 0.115 ± 0.021 (95% ±0.012) | 9.510 ± 0.090 (95% ±0.050) | 9.510 ± 0.090 (95% ±0.050) |
| `kappa_g` | Hidden J_G | 9.512 ± 0.090 (95% ±0.050) | 9.513 ± 0.091 (95% ±0.050) | 0.002 ± 0.037 (95% ±0.020) | 9.724 ± 0.084 (95% ±0.047) | **Withdrawn** |
| `fixed_step` | Static | 9.511 ± 0.090 (95% ±0.050) | 9.517 ± 0.091 (95% ±0.050) | 0.000 ± 0.000 (95% ±0.000) | 9.517 ± 0.091 (95% ±0.050) | 9.517 ± 0.091 (95% ±0.050) |
| `kappa_g_rel` | Hidden J_G | 9.523 ± 0.090 (95% ±0.050) | 9.521 ± 0.091 (95% ±0.050) | 0.129 ± 0.048 (95% ±0.027) | 9.728 ± 0.084 (95% ±0.047) | **Withdrawn** |
| `delta` | Hidden δ | 9.516 ± 0.090 (95% ±0.050) | 9.520 ± 0.090 (95% ±0.050) | 0.182 ± 0.024 (95% ±0.013) | 9.520 ± 0.090 (95% ±0.050) | 9.520 ± 0.090 (95% ±0.050) |
| `abs_rayleigh_g` | Hidden J_G | 9.541 ± 0.089 (95% ±0.049) | 9.539 ± 0.090 (95% ±0.050) | -0.062 ± 0.032 (95% ±0.018) | 9.756 ± 0.084 (95% ±0.047) | **Withdrawn** |
| `random_exit` | Control | 9.690 ± 0.086 (95% ±0.048) | 9.658 ± 0.089 (95% ±0.049) | 0.003 ± 0.013 (95% ±0.007) | 9.658 ± 0.089 (95% ±0.049) | 9.658 ± 0.089 (95% ±0.049) |
| `entropy` | Readout | 9.865 ± 0.080 (95% ±0.044) | 9.804 ± 0.081 (95% ±0.045) | 0.494 ± 0.009 (95% ±0.005) | 9.804 ± 0.081 (95% ±0.045) | 9.804 ± 0.081 (95% ±0.045) |

## 3. Mandatory Secondary & Systems Audits

### Matched core-pass budgets

Each direct-$G$ finite-difference probe adds one core pass. At $m=1$ we charge a probe at every step before the forced final step. Values below are paired differences from fixed depth across 15 seeds, with 95% confidence intervals. We withhold the [sparse comparisons](#sparse-probing-correction) pending reevaluation.

| Task | Metric | $\kappa_G$ minus fixed depth ($m=1$) | 95% CI |
|---|---|---:|---:|
| Maze ID | Exact match AUC (higher is better) | −18.54 pp | [−20.71, −16.36] |
| WikiText-2 | Validation NLL AUC (lower is better) | +0.0214 nats | [+0.0204, +0.0225] |

### Readout-Head & Alternative $J_G$ Audits
- **Maze `max_cell_entropy − fixed_step` @ T=3.0:** +2.46 ± 0.74 pp ([+1.72, +3.19]) (p=4.893e-06).
- **Maze `logit_kl − fixed_step` AUC [2,7]:** +0.83 ± 0.14 pp ([+0.70, +0.97]) (p=2.765e-09).
- **Maze `max_cell_kappa_g − delta` AUC [2,7]:** +0.15 ± 0.12 pp ([+0.04, +0.27]) (p=0.01396).
- **Maze `kappa_g_smooth_rho − kappa_g` AUC [2,7]:** -0.33 ± 0.12 pp ([-0.45, -0.21]) (p=2.875e-05).
- **LM `kappa_g − delta` / `fixed` / `entropy` AUC PPL:** -0.0069 ± 0.0019 ([-0.0088, -0.0050]) / -0.0047 ± 0.0014 ([-0.0061, -0.0032]) / -0.2911 ± 0.0077 ([-0.2988, -0.2834]).
- **LM `logit_kl − fixed_step` / `logit_kl − kappa_g` Val NLL AUC:** -0.00078 ± 0.00011 nats ([-0.00089, -0.00066]) / -0.00029 ± 0.00015 nats ([-0.00044, -0.00013]).

### True Causal State-Freeze Audit (Tier 3 LM at $\bar{T} \approx 3.0$)

| Rule | n | Freeze Mean Steps | Freeze PPL ↓ | Indep. Readout PPL ↓ | Paired Δ PPL (Freeze − Indep) |
|---|---:|---:|---:|---:|---|
| `delta` | 15 | 3.000 | 9.5157 | 9.5198 | -0.0042 ± 0.0005 ([-0.0047, -0.0037]) |
| `entropy` | 15 | 2.998 | 9.8891 | 9.8652 | +0.0239 ± 0.0042 ([+0.0198, +0.0281]) |
| `kappa_g` | 15 | 3.004 | 9.5126 | 9.5120 | +0.0006 ± 0.0005 ([+0.0001, +0.0011]) |
| `kappa_g_rel` | 15 | 3.015 | 9.5240 | 9.5223 | +0.0017 ± 0.0003 ([+0.0014, +0.0021]) |
| `abs_rayleigh_g` | 15 | 3.123 | 9.5479 | 9.5359 | +0.0120 ± 0.0036 ([+0.0084, +0.0157]) |

## 4. Anytime Backbone Trajectories (15-Seed Means)

- **Maze ID Exact Match (steps 1→8):** `[31.25, 76.89, 91.03, 93.21, 93.89, 94.27, 94.32, 94.36]` (%)
- **Maze Direct-$G$ $\kappa_G^{(t)}$ / $\rho_G^{(t)}$:** `[1.4558, 0.6811, 0.3834, 0.1953, 0.1069, 0.067, 0.047, 0.0356]` (40.9× range) / `[0.0198, 0.0199, 0.0743, 0.0395, 0.0105, -0.0016, -0.0058, -0.0069]`
- **LM Val PPL (steps 1→6):** `[10.085, 9.614, 9.511, 9.488, 9.491, 9.504]`
- **LM Direct-$G$ $\kappa_G^{(t)}$ / $\rho_G^{(t)}$:** `[1.1957, 0.2718, 0.1094, 0.0558, 0.038, 0.029]` (41.2× range) / `[-0.5496, -0.036, -0.0146, -0.006, -0.0037, -0.0025]`
