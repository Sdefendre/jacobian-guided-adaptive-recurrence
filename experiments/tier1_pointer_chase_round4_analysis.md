### Part A — `fixed` T=6, 90 vs 30 epochs (n = 15 seeds, paired 90 − 30)

| Prediction / metric | 30 ep mean | 90 ep mean | Paired Δ (95% t) | seeds up | Verdict |
|---|---:|---:|---:|---:|---|
| **P1** k=3 accuracy | 64.1% | 78.2% | +14.1 ± 12.1 pp | 12/15 | supported |
| **P1** k=4 accuracy | 50.3% | 75.6% | +25.3 ± 18.6 pp | 9/15 | supported |
| ID accuracy (descriptive) | 74.3% | 86.2% | +11.9 ± 6.7 pp | 12/15 | — |
| k=2 accuracy (descriptive) | 82.3% | 90.8% | +8.5 ± 7.3 pp | 12/15 | — |
| OOD accuracy (descriptive) | 29.6% | 28.5% | -1.1 ± 1.7 pp | 5/15 | — |

**P2** — stall rate (ID < 85%): 11/15 stalled at 30 epochs → 5/15 at 90 epochs. Paired Δ (stalled indicator, 90 − 30) = -0.400 ± 0.281 → **supported**. Discordant pairs: 6 stalled→grokked, 0 grokked→stalled; exact McNemar p = 0.031 (descriptive only).

Per-seed `fixed` ID accuracy (30 → 90): s0: 65.8 → 92.0, s1: 51.2 → 49.8, s2: 95.3 → 100.0, s3: 46.3 → 49.7, s4: 99.3 → 100.0, s5: 82.5 → 100.0, s6: 84.2 → 100.0, s7: 66.0 → 66.0, s8: 81.8 → 100.0, s9: 99.7 → 99.7, s10: 48.5 → 63.5, s11: 61.2 → 72.2, s12: 67.0 → 100.0, s13: 66.2 → 100.0, s14: 99.5 → 100.0

### Part B — JGAR vs `random_probe` at 90 epochs (n = 15 seeds, paired per seed)

| Hypothesis | pooled JGAR mean | `random_probe` mean | Paired Δ (95% t) | seeds JGAR > rp | Verdict | half-width vs target |
|---|---:|---:|---:|---:|---|---|
| **H1** ID accuracy | 73.0 | 79.8 | -6.8 ± 13.9 pp | 7/15 | not resolved | ±13.9 > 5 |
| **H2** depth ρ | 0.639 | 0.729 | -0.090 ± 0.140 | 5/15 | not resolved | ±0.140 > 0.1 |

Power / half-width (pre-registered check):
- **H1** ID accuracy: achieved 95% half-width ±13.9 (target 5); paired SD 25.1; n for 80% power at Δ = 5: **200**. Classification: **underpowered null**.
- **H2** depth ρ: achieved 95% half-width ±0.140 (target 0.1); paired SD 0.253; n for 80% power at Δ = 0.1: **53**. Classification: **underpowered null**.
- Compute match (steps): pooled JGAR E[T] − `random_probe` E[T] = -0.04 ± 0.07 steps → within the 0.25-step tolerance.

#### Secondary (per mode; no multiplicity correction)

Each cell: paired Δ (mode − reference) ± 95% t half-width, seeds where Δ > 0. ★ = interval excludes zero. ⚠ in the E[T] column = |ΔE[T]| > 0.25 steps (not compute-matched in steps).

| Mode | vs | Δ ID (pp) | Δ k=3 (pp) | Δ k=4 (pp) | Δ OOD (pp) | Δ ρ | Δ E[T] |
|---|---|---:|---:|---:|---:|---:|---:|
| `jgar_dir` | `random_probe` | -12.2 ± 15.8 (6/15) | -16.1 ± 28.7 (5/15) | -23.1 ± 22.3 (4/15) ★ | -0.6 ± 1.5 (6/15) | -0.124 ± 0.145 (4/15) | -0.07 ± 0.08 (5/15) |
| `jgar_dir` | `residual_only` | -8.3 ± 10.9 (6/15) | -8.6 ± 18.9 (6/15) | -9.7 ± 13.6 (6/15) | +0.2 ± 1.7 (7/15) | -0.100 ± 0.098 (4/15) ★ | +0.04 ± 0.13 (6/15) |
| `jgar_fd` | `random_probe` | -1.5 ± 14.4 (9/15) | -1.0 ± 24.5 (5/15) | -2.9 ± 27.8 (7/15) | +0.6 ± 1.6 (7/15) | -0.095 ± 0.154 (6/15) | -0.07 ± 0.13 (5/15) |
| `jgar_fd` | `residual_only` | +2.4 ± 15.5 (5/15) | +6.5 ± 25.4 (5/15) | +10.4 ± 27.1 (5/15) | +1.4 ± 2.1 (10/15) | -0.070 ± 0.135 (6/15) | +0.03 ± 0.12 (7/15) |
| `jgar_hutch` | `random_probe` | -7.8 ± 18.7 (5/15) | -16.7 ± 30.2 (4/15) | -16.5 ± 30.7 (5/15) | -0.1 ± 1.5 (8/15) | -0.064 ± 0.149 (4/15) | +0.04 ± 0.08 (9/15) |
| `jgar_hutch` | `residual_only` | -3.9 ± 12.8 (7/15) | -9.2 ± 22.9 (6/15) | -3.1 ± 23.9 (8/15) | +0.7 ± 1.3 (9/15) | -0.040 ± 0.099 (7/15) | +0.15 ± 0.12 (10/15) ★ |
| `jgar_full` | `random_probe` | -5.5 ± 16.1 (6/15) | -11.1 ± 25.9 (5/15) | -9.3 ± 24.6 (6/15) | +0.2 ± 1.2 (8/15) | -0.075 ± 0.162 (6/15) | -0.04 ± 0.09 (5/15) |
| `jgar_full` | `residual_only` | -1.6 ± 14.4 (8/15) | -3.7 ± 25.0 (7/15) | +4.0 ± 22.9 (6/15) | +1.0 ± 1.4 (11/15) | -0.051 ± 0.107 (7/15) | +0.06 ± 0.10 (9/15) |

3 of 48 secondary intervals exclude zero; about 2.4 would by chance at 95% if every true difference were zero (no multiplicity correction).
