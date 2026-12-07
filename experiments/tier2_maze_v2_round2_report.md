# Tier 2 Maze (7×7) v0.2 `gated` J_G Confirmatory Study — Report (n=15 Fresh Seeds: 3–17)

Pre-registration: [`tier2_maze_v2_round2_PREREG.md`](tier2_maze_v2_round2_PREREG.md) (committed prior to all runs).
Data: `experiments/tier2_maze_v2_round2_15seed.json` | Machine-readable tests: `experiments/tier2_maze_v2_round2_per_seed_tests.json`.

## Primary Pre-Registered Verdicts

Decision rule: **supported** iff two-sided paired 95% Student-t interval excludes zero in the predicted (`+`) direction; **contradicted** iff it excludes zero in the opposite direction; otherwise **not resolved** (sub-labelled *underpowered null* if achieved 95% HW exceeds pre-declared target Δ, else *null within target margin*).

| Hypothesis | n | Paired Δ (95% t-CI) | Two-sided p | Holm (α=0.05) | Wins | Target Δ | Verdict |
|---|---:|---|---:|---|---:|---:|---|
| **H1a** `jgar_v2_fd − random_probe` ID exact | 15 | -0.57 ± 0.68 pp ([-1.25, +0.10]) | 0.0910 | fail | 5/15 | 1.5 pp | **not resolved — null within target margin** |
| **H1b** `jgar_v2_fd − residual_only` ID exact | 15 | -1.09 ± 1.14 pp ([-2.23, +0.04]) | 0.0581 | fail | 5/15 | 2.0 pp | **not resolved — null within target margin** |
| **H2a** `jgar_v2_fd − random_probe` Depth ρ | 15 | +0.010 ± 0.047 ([-0.037, +0.057]) | 0.6621 | fail | 7/15 | 0.070 | **not resolved — null within target margin** |
| **H2b** `jgar_v2_fd − residual_only` Depth ρ | 15 | -0.038 ± 0.056 ([-0.094, +0.019]) | 0.1740 | fail | 5/15 | 0.100 | **not resolved — null within target margin** |

![Tier 2 Maze Round 2 Paired Confirmatory Results](tier2_maze_v2_round2_tests.png)

## Per-Arm Summary (Mean ± SD, with 95% Student-t Half-Width)

| Mode (`gated`, 160,622 params) | ID Exact (%) | OOD Exact (%) | ID Cell (%) | Mean Steps (ID) | Depth Spearman ρ | Train s / seed |
|---|---:|---:|---:|---:|---:|---:|
| `residual_only` | 92.36 ± 1.90 (95% ±1.05) | 19.35 ± 3.67 (95% ±2.03) | 99.47 ± 0.15 (95% ±0.09) | 4.033 ± 0.069 (95% ±0.038) | 0.689 ± 0.070 (95% ±0.039) | 46.5 |
| `random_probe` | 91.84 ± 1.71 (95% ±0.95) | 18.88 ± 5.75 (95% ±3.18) | 99.43 ± 0.14 (95% ±0.08) | 4.009 ± 0.049 (95% ±0.027) | 0.642 ± 0.077 (95% ±0.043) | 46.7 |
| `jgar_v2_fd` | 91.27 ± 2.03 (95% ±1.12) | 18.71 ± 5.09 (95% ±2.82) | 99.40 ± 0.15 (95% ±0.08) | 4.040 ± 0.088 (95% ±0.049) | 0.652 ± 0.090 (95% ±0.050) | 57.8 |

## Secondary Metrics & Compute-Match Audit

- **Compute-match vs `random_probe`:** ΔE[T] = +0.031 ± 0.055 steps ([-0.024, +0.085]) → **compute-matched (|ΔT| ≤ 0.25)**.
- **Compute-match vs `residual_only`:** ΔE[T] = +0.008 ± 0.035 steps ([-0.027, +0.042]) → **compute-matched (|ΔT| ≤ 0.25)**.
- **Secondary OOD Exact vs `random_probe`:** -0.17 ± 3.41 pp ([-3.59, +3.24]) (p=0.9148, wins 9/15).
- **Secondary OOD Exact vs `residual_only`:** -0.64 ± 3.27 pp ([-3.91, +2.63]) (p=0.6810, wins 8/15).
- **Secondary ID Cell Acc vs `random_probe` / `residual_only`:** -0.024 ± 0.053 pp ([-0.078, +0.029]) / -0.065 ± 0.047 pp ([-0.112, -0.018]).

## Direct-G FD Cancellation-Floor Verification (15-Seed Mean Trajectories)

- **Direct-$G$ FD $\kappa_G^{(t)}$ (steps 1→8):** `[1.6524, 0.6992, 0.3789, 0.214, 0.1301, 0.0865, 0.0625, 0.0481]` (dynamic range: **34.4×**, step-8 = `0.0481` vs Issue #5 old F-FD floor `0.1010` and exact JVP `0.0470`).
- **Direct-$G$ FD signed $\rho_G^{(t)}$ (steps 1→8):** `[-0.0731, -0.0463, 0.0172, 0.0169, 0.0051, -0.0021, -0.0054, -0.0068]`.

## Per-Seed Raw Table

| Seed | `residual_only` ID% (ρ) | `random_probe` ID% (ρ) | `jgar_v2_fd` ID% (ρ) | ΔID vs rand | ΔID vs res | Δρ vs rand | Δρ vs res |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 90.0% (+0.685) | 91.4% (+0.736) | 91.6% (+0.615) | +0.2 | +1.6 | -0.121 | -0.070 |
| 4 | 94.4% (+0.607) | 91.6% (+0.594) | 90.8% (+0.694) | -0.8 | -3.6 | +0.100 | +0.088 |
| 5 | 95.0% (+0.704) | 94.6% (+0.599) | 95.8% (+0.821) | +1.2 | +0.8 | +0.222 | +0.118 |
| 6 | 89.8% (+0.655) | 88.8% (+0.722) | 88.6% (+0.733) | -0.2 | -1.2 | +0.012 | +0.078 |
| 7 | 95.6% (+0.623) | 92.8% (+0.736) | 92.6% (+0.667) | -0.2 | -3.0 | -0.070 | +0.044 |
| 8 | 93.6% (+0.759) | 91.4% (+0.616) | 92.4% (+0.596) | +1.0 | -1.2 | -0.020 | -0.163 |
| 9 | 92.8% (+0.746) | 93.2% (+0.615) | 92.2% (+0.605) | -1.0 | -0.6 | -0.010 | -0.141 |
| 10 | 90.8% (+0.650) | 91.0% (+0.639) | 90.2% (+0.614) | -0.8 | -0.6 | -0.025 | -0.036 |
| 11 | 90.2% (+0.669) | 90.8% (+0.488) | 91.0% (+0.463) | +0.2 | +0.8 | -0.026 | -0.207 |
| 12 | 92.2% (+0.574) | 90.6% (+0.541) | 89.6% (+0.564) | -1.0 | -2.6 | +0.023 | -0.010 |
| 13 | 93.6% (+0.859) | 92.2% (+0.623) | 89.6% (+0.698) | -2.6 | -4.0 | +0.075 | -0.161 |
| 14 | 92.0% (+0.681) | 95.2% (+0.636) | 94.6% (+0.611) | -0.6 | +2.6 | -0.025 | -0.070 |
| 15 | 90.0% (+0.660) | 89.6% (+0.617) | 90.4% (+0.627) | +0.8 | +0.4 | +0.010 | -0.033 |
| 16 | 93.2% (+0.721) | 92.8% (+0.700) | 91.0% (+0.787) | -1.8 | -2.2 | +0.086 | +0.066 |
| 17 | 92.2% (+0.745) | 91.6% (+0.763) | 88.6% (+0.678) | -3.0 | -3.6 | -0.086 | -0.067 |
