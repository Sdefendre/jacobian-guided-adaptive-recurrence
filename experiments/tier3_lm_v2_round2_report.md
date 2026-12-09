# Tier 3 WikiText-2 Byte-Level LM v0.2 `gated` J_G Confirmatory Study — Report (n=15 Fresh Seeds: 3–17)

Pre-registration: [`tier3_lm_v2_round2_PREREG.md`](tier3_lm_v2_round2_PREREG.md) (committed prior to all runs).
Data: `experiments/tier3_lm_v2_round2_15seed.json` | Machine-readable tests: `experiments/tier3_lm_v2_round2_per_seed_tests.json`.

## Primary Pre-Registered Verdicts

Decision rule: **supported** iff two-sided paired 95% Student-t interval excludes zero in the pre-specified direction; **contradicted** iff it excludes zero in the opposite direction; otherwise **not resolved** (sub-labelled *underpowered null* if achieved 95% HW exceeds pre-declared target Δ, else *null within target margin*).

| Hypothesis | Dir | n | Paired Δ (95% t-CI) | Two-sided p | Holm (α=0.05) | Wins | Target Δ | Verdict |
|---|---|---:|---|---:|---|---:|---:|---|
| **H1a** `jgar_v2_fd − random_probe` Val PPL | `−` | 15 | -0.015 ± 0.073 ([-0.088, +0.059]) | 0.6747 | fail | 9/15 | 0.100 | **not resolved — null within target margin** |
| **H1b** `jgar_v2_fd − residual_only` Val PPL | `−` | 15 | -0.030 ± 0.074 ([-0.104, +0.044]) | 0.4020 | fail | 8/15 | 0.100 | **not resolved — null within target margin** |
| **H2a** `jgar_v2_fd − random_probe` ρ(E[T], surp) | `+` | 15 | -0.008 ± 0.044 ([-0.052, +0.037]) | 0.7167 | fail | 6/15 | 0.150 | **not resolved — null within target margin** |
| **H2b** `jgar_v2_fd − residual_only` ρ(E[T], surp) | `+` | 15 | -0.018 ± 0.033 ([-0.051, +0.015]) | 0.2650 | fail | 6/15 | 0.150 | **not resolved — null within target margin** |
| **H3** `jgar_v2_fd − random_probe` ρ(κ_G, surp) | `−` | 15 | -0.114 ± 0.081 ([-0.195, -0.033]) | 0.0094 | reject | 13/15 | 0.100 | **supported** |

![Tier 3 WikiText-2 Round 2 Paired Confirmatory Results](tier3_lm_v2_round2_tests.png)

## Per-Arm Summary (Mean ± SD, with 95% Student-t Half-Width)

| Mode (`gated`, 2,173,676 params) | Val PPL ↓ | Mean Steps $\bar{T}$ | $\rho(\mathbb{E}[T_i], \text{surp})$ | $\rho(\kappa_i, \text{surp})$ | Train tok/s | Eval tok/s |
|---|---:|---:|---:|---:|---:|---:|
| `residual_only` | 11.313 ± 0.122 (95% ±0.068) | 2.850 ± 0.319 (95% ±0.177) | -0.006 ± 0.135 (95% ±0.075) | 0.000 ± 0.000 (95% ±0.000) | 36,609 | 84,102 |
| `random_probe` | 11.297 ± 0.120 (95% ±0.067) | 2.799 ± 0.387 (95% ±0.214) | -0.017 ± 0.149 (95% ±0.082) | 0.007 ± 0.010 (95% ±0.006) | 34,111 | 79,232 |
| `jgar_v2_fd` | 11.283 ± 0.095 (95% ±0.053) | 2.784 ± 0.276 (95% ±0.153) | -0.024 ± 0.111 (95% ±0.062) | -0.107 ± 0.145 (95% ±0.080) | 26,641 | 44,851 |

## Secondary Metrics & Compute-Match Audit

- **Compute-match vs `random_probe`:** ΔE[T] = -0.015 ± 0.137 steps ([-0.152, +0.122]) (p=0.8156) → **compute-matched (|ΔT| ≤ 0.25)**.
- **Compute-match vs `residual_only`:** ΔE[T] = -0.066 ± 0.090 steps ([-0.156, +0.024]) (p=0.1371) → **compute-matched (|ΔT| ≤ 0.25)**.
- **Low-step regime seeds (E[T] < 2.2):** `residual_only` = 1/15, `random_probe` = 2/15, `jgar_v2_fd` = 1/15.
- **Secondary Val NLL vs `random_probe` / `residual_only`:** -0.0014 ± 0.0066 ([-0.0079, +0.0052]) / -0.0027 ± 0.0066 ([-0.0093, +0.0038]).

## Proposition 2 Direct-G FD Trajectories (15-Seed Mean)

- **Per-token $\kappa_G^{(t)}$ (steps 1→6):** `[0.2822, 0.109, 0.0546, 0.0324, 0.0216, 0.0155]` (dynamic range: **18.2×**).
- **Per-token signed Rayleigh $\rho_G^{(t)}$ (steps 1→6):** `[-0.1832, -0.0695, -0.0338, -0.0196, -0.0126, -0.0088]`.

## Per-Seed Raw Table

| Seed | `residual_only` PPL (T, ρ_T) | `random_probe` PPL (T, ρ_T) | `jgar_v2_fd` PPL (T, ρ_T, ρ_κ) | ΔPPL vs rand | Δρ_T vs rand | Δρ_κ vs rand |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 11.54 (2.90, -0.090) | 11.53 (2.92, -0.064) | 11.32 (2.91, -0.082, -0.082) | -0.210 | -0.018 | -0.096 |
| 4 | 11.37 (3.00, -0.134) | 11.36 (3.00, -0.139) | 11.43 (2.96, -0.155, -0.257) | +0.070 | -0.016 | -0.263 |
| 5 | 11.25 (3.06, -0.080) | 11.24 (3.11, -0.108) | 11.41 (2.85, -0.045, -0.179) | +0.170 | +0.063 | -0.195 |
| 6 | 11.23 (1.86, +0.363) | 11.23 (1.90, +0.365) | 11.21 (2.00, +0.241, -0.077) | -0.020 | -0.124 | -0.081 |
| 7 | 11.25 (2.90, -0.065) | 11.25 (2.91, -0.071) | 11.24 (2.85, +0.017, +0.002) | -0.010 | +0.088 | -0.007 |
| 8 | 11.36 (2.81, -0.038) | 11.26 (2.83, -0.139) | 11.18 (2.35, -0.165, -0.244) | -0.080 | -0.025 | -0.250 |
| 9 | 11.49 (2.84, -0.103) | 11.46 (2.86, -0.075) | 11.26 (2.96, -0.136, -0.076) | -0.200 | -0.061 | -0.066 |
| 10 | 11.55 (3.24, +0.173) | 11.55 (2.94, -0.084) | 11.31 (2.91, +0.070, +0.134) | -0.240 | +0.153 | +0.114 |
| 11 | 11.22 (2.90, -0.121) | 11.23 (2.91, -0.072) | 11.22 (2.90, -0.115, -0.334) | -0.010 | -0.043 | -0.350 |
| 12 | 11.24 (2.91, -0.054) | 11.23 (2.91, -0.063) | 11.19 (2.90, -0.060, -0.074) | -0.040 | +0.003 | -0.059 |
| 13 | 11.28 (2.98, -0.029) | 11.23 (2.97, -0.011) | 11.47 (2.85, -0.001, -0.011) | +0.240 | +0.009 | -0.021 |
| 14 | 11.23 (2.45, +0.162) | 11.21 (1.83, +0.310) | 11.23 (2.55, +0.139, +0.037) | +0.020 | -0.172 | +0.039 |
| 15 | 11.23 (2.97, -0.028) | 11.23 (2.99, -0.024) | 11.22 (2.89, -0.030, +0.011) | -0.010 | -0.007 | -0.002 |
| 16 | 11.17 (3.02, -0.021) | 11.17 (3.02, -0.031) | 11.19 (3.00, +0.021, -0.077) | +0.020 | +0.053 | -0.074 |
| 17 | 11.28 (2.90, -0.025) | 11.28 (2.90, -0.044) | 11.36 (2.88, -0.061, -0.384) | +0.080 | -0.018 | -0.400 |
