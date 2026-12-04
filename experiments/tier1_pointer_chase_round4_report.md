# Tier 1 pointer_chase, round 4: 90 epochs, 15 seeds — report

Pre-registration: [`tier1_pointer_chase_round4_PREREG.md`](tier1_pointer_chase_round4_PREREG.md) (committed before any round-4 run; unchanged).
Branch `t3/tier1-round4-h1-15seeds`, draft PR #8. Training code byte-identical to `dc0c59a`
(`git diff dc0c59a -- code/jgar code/scripts/train_tier1.py` is empty). Defaults unchanged.

All numbers below are copied from files in `experiments/`:
[`tier1_pointer_chase_round4_analysis.md`](tier1_pointer_chase_round4_analysis.md) (pre-registered analysis, output of
`code/scripts/analyze_tier1_round4.py`), [`tier1_pointer_chase_round4_arm_summary.md`](tier1_pointer_chase_round4_arm_summary.md),
[`tier1_pointer_chase_round4_per_seed_tests.json`](tier1_pointer_chase_round4_per_seed_tests.json),
[`tier1_pointer_chase_round4_per_run.csv`](tier1_pointer_chase_round4_per_run.csv) and the run JSONs.

## Verdicts at a glance

Decision rule (pre-registered): a prediction is **supported** only if its paired 95% Student-t interval excludes zero in the
predicted direction; **not resolved** if the interval contains zero; **contradicted** if it excludes zero the other way.

| Prediction | n | Paired Δ (95% t) | 95% interval | Verdict |
|---|---:|---:|---:|---|
| **P1** `fixed` k=3 accuracy, 90 − 30 epochs (predicted +) | 15 | +14.1 ± 12.1 pp | [+2.0, +26.2] pp | **supported** |
| **P1** `fixed` k=4 accuracy, 90 − 30 epochs (predicted +) | 15 | +25.3 ± 18.6 pp | [+6.7, +43.9] pp | **supported** |
| **P2** `fixed` stall rate (ID < 85%), 90 − 30 (predicted −) | 15 | −0.400 ± 0.281 | [−0.68, −0.12] | **supported** (11/15 → 5/15 stalled) |
| **H1** pooled JGAR − `random_probe`, ID accuracy (predicted +) | 15 | −6.8 ± 13.9 pp | [−20.7, +7.1] pp | **not resolved — underpowered null** |
| **H2** pooled JGAR − `random_probe`, depth ρ (predicted +) | 15 | −0.090 ± 0.140 | [−0.23, +0.05] | **not resolved — underpowered null** |
| *Part C (exploratory):* adaptive k=3, 180 − 90 epochs (predicted +) | 5 | +4.5 ± 6.9 pp | [−2.4, +11.5] pp | not resolved |
| *Part C (exploratory):* adaptive k=4, 180 − 90 epochs (predicted +) | 5 | +2.0 ± 2.6 pp | [−0.6, +4.6] pp | not resolved |

![Per-seed paired differences for the pre-registered tests](tier1_pointer_chase_round4_tests.png)

## Hypotheses (restated from the PREREG)

- **Part A** (`fixed` T=6, 90 vs 30 epochs, n=15, seeds 0–14, paired per seed)
  - **P1:** `fixed` k=3 and k=4 accuracy are higher at 90 than at 30 epochs (each tested separately).
  - **P2:** the `fixed` stall rate (ID < 85%) is lower at 90 than at 30 epochs; per-seed stalled indicator, paired 90 − 30;
    exact McNemar reported descriptively.
- **Part B** (90 epochs, n=15, seeds 0–14, paired per seed)
  - **H1 (primary):** pooled JGAR (mean of `jgar_dir`, `jgar_fd`, `jgar_hutch`, `jgar_full` within seed) has higher ID accuracy than `random_probe`.
  - **H2 (primary):** the same for depth Spearman ρ (ID).
  - Secondary per-mode comparisons vs `random_probe` and `residual_only` (no multiplicity correction), and the E[T] compute-match check (|ΔE[T]| > 0.25 steps ⇒ not compute-matched in steps).
  - Pre-declared: if the achieved half-width exceeds 5 pp (ID) or 0.10 (ρ), a non-significant H1/H2 is an **underpowered null**, never "no effect".
- **Part C** (exploratory): adaptive k=3 and k=4 (mean of `pondernet`, `random_probe`, `jgar_fd`) still rise from 90 to 180 epochs, seeds 0–4; also report OOD and whether the OOD dip grows.

## Data (which files feed which arm)

| Arm | Epochs | Seeds | Modes | File |
|---|---:|---|---|---|
| reused (PR #6) | 30 | 0–4 | all 8 | `tier1_pointer_chase_halt_v02_5seed.json` |
| C-fix (round 4) | 30 | 5–14 | `fixed` | `tier1_pointer_chase_round4_cfix_e30_s5-14.json` |
| reused (PR #7) | 90 | 0–4 | all 8 | `tier1_pointer_chase_epochs90_5seed.json` |
| A (round 4) | 90 | 5–9 | all 8 | `tier1_pointer_chase_round4_armA_e90_s5-9.json` |
| B (round 4) | 90 | 10–14 | all 8 | `tier1_pointer_chase_round4_armB_e90_s10-14.json` |

Merged with the seed-split syntax of `compare_tier1_arms.load_arm_spec` (a duplicate (mode, seed) is an error):

```bash
E=experiments
E30="$E/tier1_pointer_chase_halt_v02_5seed.json+$E/tier1_pointer_chase_round4_cfix_e30_s5-14.json"
E90="$E/tier1_pointer_chase_epochs90_5seed.json+$E/tier1_pointer_chase_round4_armA_e90_s5-9.json+$E/tier1_pointer_chase_round4_armB_e90_s10-14.json"
~/.venvs/jgar/bin/python code/scripts/analyze_tier1_round4.py --e30 "$E30" --e90 "$E90" --seeds 0-14 \
    --out-md $E/tier1_pointer_chase_round4_analysis.md
PYTHONPATH=code ~/.venvs/jgar/bin/python code/scripts/export_tier1_round4.py --e30 "$E30" --e90 "$E90" --seeds 0-14 \
    --out-csv $E/tier1_pointer_chase_round4_per_run.csv --out-json $E/tier1_pointer_chase_round4_per_seed_tests.json \
    --out-arm-md $E/tier1_pointer_chase_round4_arm_summary.md --out-png $E/tier1_pointer_chase_round4_tests.png
```

Reproducibility: `fixed` seed 0 at 90 epochs was re-run on this branch twice (arm 0, `6f0b932`; and after a reboot, repro2,
`ad06bfa`). Both are bit-identical to PR #7's JSON in config, the 90-epoch `train_log` and every ID/OOD eval metric; only
`train_seconds` and the two `eval_ms_per_example` timing fields differ.

## Every arm, mean ± 95% t half-width across seeds (not paired)

From [`tier1_pointer_chase_round4_arm_summary.md`](tier1_pointer_chase_round4_arm_summary.md). The 30-epoch arm has n=15 for
`fixed` only; the other modes at 30 epochs are the 5 reused PR #6 seeds, shown for context, and are not part of any test.

**30 epochs**

| Mode | n | ID (%) | k=3 (%) | k=4 (%) | OOD (%) | ρ | E[T] | stalled (ID < 85%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | 15 | 74.3 ± 10.4 | 64.1 ± 18.5 | 50.3 ± 16.0 | 29.6 ± 1.9 | 0.000 ± 0.000 | 6.00 ± 0.00 | 11/15 |
| `pondernet` | 5 | 58.0 ± 13.5 | 25.6 ± 6.8 | 34.7 ± 3.1 | 30.7 ± 1.8 | 0.036 ± 0.416 | 3.51 ± 0.30 | 5/5 |
| `residual_only` | 5 | 59.9 ± 19.8 | 40.2 ± 40.1 | 31.7 ± 5.0 | 30.9 ± 3.9 | -0.235 ± 0.292 | 3.56 ± 0.21 | 5/5 |
| `random_probe` | 5 | 63.0 ± 5.5 | 29.3 ± 10.6 | 33.0 ± 8.1 | 29.5 ± 3.3 | 0.077 ± 0.384 | 3.69 ± 0.33 | 5/5 |
| `jgar_dir` | 5 | 57.1 ± 11.8 | 24.1 ± 3.5 | 34.2 ± 2.9 | 31.9 ± 4.7 | -0.132 ± 0.370 | 3.50 ± 0.30 | 5/5 |
| `jgar_fd` | 5 | 68.5 ± 23.6 | 43.4 ± 39.8 | 44.3 ± 38.8 | 31.5 ± 4.5 | 0.005 ± 0.671 | 3.73 ± 0.39 | 4/5 |
| `jgar_hutch` | 5 | 53.7 ± 11.8 | 26.4 ± 3.5 | 30.8 ± 4.1 | 31.4 ± 4.9 | -0.093 ± 0.343 | 3.60 ± 0.33 | 5/5 |
| `jgar_full` | 5 | 54.1 ± 11.0 | 27.1 ± 3.6 | 31.0 ± 2.5 | 29.6 ± 3.0 | -0.121 ± 0.328 | 3.38 ± 0.27 | 5/5 |

**90 epochs**

| Mode | n | ID (%) | k=3 (%) | k=4 (%) | OOD (%) | ρ | E[T] | stalled (ID < 85%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | 15 | 86.2 ± 11.0 | 78.2 ± 17.7 | 75.6 ± 18.3 | 28.5 ± 2.5 | 0.000 ± 0.000 | 6.00 ± 0.00 | 5/15 |
| `pondernet` | 15 | 72.9 ± 8.8 | 52.1 ± 17.2 | 44.0 ± 16.0 | 29.1 ± 1.1 | 0.673 ± 0.087 | 4.13 ± 0.09 | 12/15 |
| `residual_only` | 15 | 75.9 ± 10.2 | 60.9 ± 18.5 | 51.9 ± 17.4 | 28.0 ± 1.2 | 0.705 ± 0.070 | 4.08 ± 0.12 | 10/15 |
| `random_probe` | 15 | 79.8 ± 12.6 | 68.4 ± 19.3 | 65.2 ± 20.5 | 28.8 ± 1.2 | 0.729 ± 0.113 | 4.18 ± 0.08 | 7/15 |
| `jgar_dir` | 15 | 67.6 ± 10.9 | 52.3 ± 19.1 | 42.2 ± 14.7 | 28.2 ± 1.5 | 0.605 ± 0.106 | 4.12 ± 0.06 | 12/15 |
| `jgar_fd` | 15 | 78.3 ± 12.5 | 67.4 ± 19.8 | 62.3 ± 19.9 | 29.4 ± 1.5 | 0.635 ± 0.136 | 4.11 ± 0.12 | 8/15 |
| `jgar_hutch` | 15 | 72.0 ± 10.8 | 51.7 ± 17.7 | 48.8 ± 18.0 | 28.7 ± 1.3 | 0.665 ± 0.108 | 4.23 ± 0.07 | 11/15 |
| `jgar_full` | 15 | 74.3 ± 12.4 | 57.2 ± 20.1 | 55.9 ± 20.2 | 29.1 ± 0.9 | 0.654 ± 0.107 | 4.14 ± 0.08 | 9/15 |

## Part A — `fixed` T=6, 90 vs 30 epochs (pre-registered)

| Prediction / metric | 30 ep mean | 90 ep mean | Paired Δ (95% t) | seeds up | Verdict |
|---|---:|---:|---:|---:|---|
| **P1** k=3 accuracy | 64.1% | 78.2% | +14.1 ± 12.1 pp | 12/15 | supported |
| **P1** k=4 accuracy | 50.3% | 75.6% | +25.3 ± 18.6 pp | 9/15 | supported |
| ID accuracy (descriptive) | 74.3% | 86.2% | +11.9 ± 6.7 pp | 12/15 | — |
| k=2 accuracy (descriptive) | 82.3% | 90.8% | +8.5 ± 7.3 pp | 12/15 | — |
| OOD accuracy (descriptive) | 29.6% | 28.5% | -1.1 ± 1.7 pp | 5/15 | — |

**P2** — stall rate (ID < 85%): 11/15 stalled at 30 epochs → 5/15 at 90 epochs. Paired Δ (stalled indicator, 90 − 30) =
−0.400 ± 0.281 → **supported**. Discordant pairs: 6 stalled→grokked, 0 grokked→stalled; exact McNemar p = 0.031 (descriptive only).

Per-seed `fixed` ID accuracy (30 → 90): s0: 65.8 → 92.0, s1: 51.2 → 49.8, s2: 95.3 → 100.0, s3: 46.3 → 49.7, s4: 99.3 → 100.0,
s5: 82.5 → 100.0, s6: 84.2 → 100.0, s7: 66.0 → 66.0, s8: 81.8 → 100.0, s9: 99.7 → 99.7, s10: 48.5 → 63.5, s11: 61.2 → 72.2,
s12: 67.0 → 100.0, s13: 66.2 → 100.0, s14: 99.5 → 100.0.

Reading: the PR #7 n=5 result (k=3 +9.9 ± 24.2 pp, k=4 +7.1 ± 22.2 pp, stall 3/5 → 2/5, all unresolved) is now resolved in the
predicted direction at n=15. The gain is concentrated in seeds that cross from a stalled to a solved state (per-seed k=4 Δ:
five seeds gain +65.1 to +72.4 pp, the other ten range from −10.4 to +34.9 pp), so the mean is a mixture of "grokked" and
"did not" rather than a uniform shift. OOD
(k=5–8) does not improve (−1.1 ± 1.7 pp).

## Part B — JGAR vs `random_probe` at 90 epochs (pre-registered)

| Hypothesis | pooled JGAR mean | `random_probe` mean | Paired Δ (95% t) | seeds JGAR > rp | Verdict | half-width vs target |
|---|---:|---:|---:|---:|---|---|
| **H1** ID accuracy | 73.0 | 79.8 | -6.8 ± 13.9 pp | 7/15 | not resolved | ±13.9 > 5 |
| **H2** depth ρ | 0.639 | 0.729 | -0.090 ± 0.140 | 5/15 | not resolved | ±0.140 > 0.1 |

Power / achieved half-width (pre-registered check):
- **H1:** achieved 95% half-width ±13.9 pp (target 5 pp; projected before the runs ±16.8 pp); paired SD 25.1 pp;
  n for 80% power at Δ = 5 pp: **200**. Classification: **underpowered null**.
- **H2:** achieved 95% half-width ±0.140 (target 0.10; projected ±0.138); paired SD 0.253; n for 80% power at Δ = 0.10:
  **53**. Classification: **underpowered null**.
- **Compute match (steps):** pooled JGAR E[T] − `random_probe` E[T] = −0.04 ± 0.07 steps → within the 0.25-step tolerance.
  (Wall-clock is *not* matched: per-seed train time at 90 epochs in arm B was `random_probe` 55.2 s, `jgar_fd` 76.9 s,
  `jgar_dir` 148.9 s, `jgar_hutch` 151.5 s, `jgar_full` 245.7 s.)

Neither primary hypothesis is supported. Both point estimates are negative (JGAR below `random_probe`), but neither interval
excludes zero, so neither is "contradicted" either. Per the PREREG this is an **underpowered null**, not evidence of no effect.
What the interval does say: at 95% confidence the pooled JGAR ID advantage over `random_probe` is at most +7.1 pp, and the
ρ advantage at most +0.05 (upper ends of the intervals); an ID gain of the size of the 5 pp target is inside the interval.

### Secondary (per mode; no multiplicity correction) — labelled secondary

Each cell: paired Δ (mode − reference) ± 95% t half-width, seeds where Δ > 0. ★ = interval excludes zero.
⚠ in the E[T] column would mark |ΔE[T]| > 0.25 steps (none does).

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

3 of 48 secondary intervals exclude zero; about 2.4 would by chance at 95% if every true difference were zero. The three are
`jgar_dir` below `random_probe` on k=4, `jgar_dir` below `residual_only` on ρ, and `jgar_hutch` using +0.15 more steps than
`residual_only`. None favours JGAR, and given the count expected by chance, none is treated as a finding.

## Post-hoc (not pre-registered; descriptive only, does not replace any test above)

**Per seed block (n=5 each).** Shown only to make the between-block spread visible; with n=5 every interval is wide.

| Seeds | P1 k=3 (90 − 30) | P1 k=4 (90 − 30) | H1 ID (JGAR − rp) | H2 ρ (JGAR − rp) |
|---|---:|---:|---:|---:|
| 0–4 (PR #6/#7) | +9.9 ± 24.2 pp | +7.1 ± 22.2 pp | −19.6 ± 37.7 pp | −0.202 ± 0.310 |
| 5–9 (arm A) | +2.2 ± 1.7 pp | +40.4 ± 49.3 pp | −8.4 ± 24.7 pp | −0.162 ± 0.251 |
| 10–14 (arm B) | +30.2 ± 34.1 pp | +28.5 ± 45.5 pp | +7.7 ± 25.4 pp | +0.095 ± 0.291 |

The seeds 0–4 row reproduces the PR #7 numbers exactly (and the PREREG's power inputs: −19.61, half-width 37.70), which is a
check that the merge used the same rows. The H1 sign flips between blocks (−19.6, −8.4, +7.7), the expected behaviour for a
paired SD of ~25 pp with n=5; it is not evidence of a trend across seed ranges.

## Limitations

- **Underpowered for H1/H2, as pre-declared.** Achieved half-widths ±13.9 pp (ID) and ±0.140 (ρ) exceed the 5 pp / 0.10
  targets. The required n at the observed SDs is 200 (ID, Δ = 5 pp) and 53 (ρ, Δ = 0.10). n stayed at 15 as pre-registered.
- **Bimodal outcomes.** Per-seed ID accuracy on pointer_chase is mostly bimodal (many seeds reach 98–100%, many stall
  around 45–70%), so paired differences are mixtures of small values and large jumps. The Student-t interval is the pre-registered rule,
  but its coverage on such data at n=15 is only approximate. For P2 the t-interval on a 0/1 indicator is likewise an
  approximation; the exact McNemar p (0.031) is reported alongside, descriptively, and agrees in direction.
- **Compute match is in steps only.** E[T] is matched within 0.25 steps for every pair, but JGAR modes use 1.4–4.5× the
  wall-clock of `random_probe` per seed; "same budget" here means same recurrent depth, not same FLOPs.
- **Single task, single config.** One task (pointer_chase N=8), one model size (d_model 64), one lr, one KL setting, CPU only.
  No claim is made beyond this setting.
- **Shared CPU / timing.** Arms ran on a Mac mini that was also running other work (system daemons; earlier, an unrelated job);
  this changes wall-clock (arm A mean `fixed` 76.2 s/seed vs arm B 53.5 s/seed) but not numerics: the repro checks are
  bit-identical, and threads were 4 throughout.
- **Git metadata in arm B's meta.** `train_tier1.py` records `git_commit` when it writes the meta at the end of the run. Arm B
  was launched at `ad06bfa` and the meta records `3ffc89b`, a later commit that only added `code/scripts/export_tier1_round4.py`
  and a unit test (no training-code change; `git diff ad06bfa 3ffc89b --stat` lists only those two files).
- **Reused arms.** Seeds 0–4 come from PR #6 (30 epochs) and PR #7 (90 epochs), produced on the same machine, torch and Python.

## Environment

| Item | Value |
|---|---|
| Machine | Mac mini, Apple M4 (10 cores), 16 GB, macOS 27.3 (arm64) |
| Python / torch | 3.13.18 / 2.15.0 (`~/.venvs/jgar/bin/python`) |
| Device / threads | `--device cpu`, `torch_num_threads` 4 (default) |
| Run mode | sequential, nohup background job per arm; no early stopping, no mid-run evaluation |
| Arm C-fix | started 2026-12-01 15:45:53 −0500, wall 250.7 s, meta git `29eabb9` |
| Arm A | started 2026-12-01 15:50:10 −0500, wall 5318.5 s, meta git `7c828f2` |
| Arm B | started 2026-12-03 17:23:28 −0500, wall 4223.6 s, meta git `3ffc89b` (launched at `ad06bfa`, see limitations) |
| `uptime` at arm B launch | `17:23 up 5:04, 1 user, load averages: 3.27 3.77 4.10` |
| `uptime` at arm B end | `18:34 up 6:15, 1 user, load averages: 2.92 3.64 3.54` |
| Repro2 | started 2026-12-03 17:17:38 −0500, wall 53.6 s, meta git `d617d7c`, bit-identical to PR #7 |
| Part C | started 2026-12-03 18:37:56 −0500, wall 2451.9 s, meta git `4cb13bf` (clean); `uptime` at launch `18:37 up 6:18, load averages: 2.74 3.79 3.66`, at end `19:18 up 6:59, load averages: 2.97 4.81 4.88` |

Training argv for arms A and B (only `--seeds` and `--output-json` differ):

```
--task pointer_chase --train-size 3500 --eval-size 600 --batch-size 64 --lr 3e-3 --max-steps 6 --ood-max-steps 10
--kl-beta 0.05 --prior-lambda 0.35 --task-loss halt --device cpu
--modes fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_fd,jgar_hutch,jgar_full --epochs 90
```

## Part C (exploratory) — 180 vs 90 epochs, seeds 0–4 (n = 5)

Everything in this section is **exploratory**, as pre-registered. Run file:
`tier1_pointer_chase_round4_partC_e180_s0-4.json` (20 runs; `fixed`, `pondernet`, `random_probe`, `jgar_fd`; same argv as
arms A/B except `--modes`, `--seeds 0,1,2,3,4`, `--epochs 180`). The 90-epoch comparison rows are PR #7's
`tier1_pointer_chase_epochs90_5seed.json`. **Prefix check:** for all 20 runs, the config and the first 90 `train_log` entries are
identical to the matching 90-epoch run (no LR schedule and no KL warmup, so the first 90 epochs follow the same trajectory).
Analysis: [`tier1_pointer_chase_round4_analysis_with_partC.md`](tier1_pointer_chase_round4_analysis_with_partC.md)
(its Part A/B sections are identical to the analysis above), per-seed values in
[`tier1_pointer_chase_round4_partC_per_seed_tests.json`](tier1_pointer_chase_round4_partC_per_seed_tests.json), per-arm
table in [`tier1_pointer_chase_round4_partC_arm_summary.md`](tier1_pointer_chase_round4_partC_arm_summary.md).

Adaptive = mean of `pondernet`, `random_probe`, `jgar_fd` within each seed.

| Quantity | 90 ep mean | 180 ep mean | Paired Δ (180 − 90, 95% t) | seeds up | Verdict |
|---|---:|---:|---:|---:|---|
| adaptive k=3 (prediction) | 63.9% | 68.5% | +4.5 ± 6.9 pp | 5/5 | not resolved |
| adaptive k=4 (prediction) | 60.5% | 62.5% | +2.0 ± 2.6 pp | 4/5 | not resolved |
| adaptive ID | 78.6% | 80.5% | +1.9 ± 2.2 pp | 5/5 | — |
| adaptive OOD (k=5–8) | 28.9% | 28.8% | -0.1 ± 1.3 pp | 3/5 | — |
| adaptive ρ | 0.676 | 0.729 | +0.053 ± 0.051 | 5/5 | — |
| `fixed` k=3 | 68.9% | 70.7% | +1.9 ± 4.2 pp | 3/5 | — |
| `fixed` k=4 | 65.0% | 69.6% | +4.6 ± 12.2 pp | 2/5 | — |
| `fixed` ID | 78.3% | 80.7% | +2.4 ± 4.0 pp | 3/5 | — |
| `fixed` OOD (k=5–8) | 25.3% | 26.5% | +1.2 ± 1.7 pp | 4/5 | — |

![Part C per-seed 180 − 90 differences](tier1_pointer_chase_round4_partC_tests.png)

**Prediction (adaptive k=3 and k=4 still rising, 180 − 90): not resolved.** Point estimates are positive (+4.5 pp and
+2.0 pp; 5/5 and 4/5 seeds up), but both intervals contain zero. The gains from 90 to 180 epochs are much smaller than
the 30 → 90 gains reported in PR #7 (adaptive k=3 +19.5 ± 7.0 pp, k=4 +10.6 ± 8.1 pp; note PR #7 averaged all 7
adaptive modes, not these 3, so the comparison is indicative only). No seed changed stall status
between 90 and 180 epochs in any of the four modes (stalled counts 2/5, 4/5, 2/5, 2/5 at both epoch counts for
`fixed`, `pondernet`, `random_probe`, `jgar_fd`).

**OOD dip.** Mean OOD (k=5–8), seeds 0–4, at 30 → 90 → 180 epochs (30-epoch values from `tier1_pointer_chase_halt_v02_5seed.json`):

| | 30 ep | 90 ep | 180 ep | 90 − 30 | 180 − 90 | 180 − 30 |
|---|---:|---:|---:|---:|---:|---:|
| adaptive mean | 30.6% | 28.9% | 28.8% | −1.7 ± 2.4 pp | −0.1 ± 1.3 pp | −1.7 ± 2.1 pp |
| `fixed` | 28.1% | 25.3% | 26.5% | −2.8 ± 2.5 pp | +1.2 ± 1.7 pp | −1.6 ± 2.0 pp |

The OOD dip does not grow from 90 to 180 epochs: the 180 − 90 change is −0.1 ± 1.3 pp (adaptive) and +1.2 ± 1.7 pp
(`fixed`), both intervals containing zero. OOD stays near 25–31% throughout, in every arm, so these models do not
extrapolate to k=5–8 at any of the three training lengths.

Part C limitations: n=5 (seeds 0–4 only), four modes, exploratory; the 30-epoch row of the OOD table and the
per-segment intervals are descriptive and were not part of the pre-registered Part C prediction.

## Proposal for round 5 (not pre-registered; for discussion)

Round 4 settles Part A (longer training helps `fixed` T=6 on k=3/k=4 and lowers its stall rate) and leaves H1/H2 as
underpowered nulls. Repeating the pooled 4-mode design at the n it needs (200 seeds for Δ = 5 pp ID) would cost about
200 × 679 s ≈ 38 h of CPU at arm-B speeds (sum of `random_probe` and the four JGAR modes per seed), which is not a good use
of the mini. A narrower, cheaper confirmatory test is possible:

- **One pre-specified pair, no pooling:** `jgar_fd` vs `random_probe` at 90 epochs. `jgar_fd` is the cheapest JGAR
  variant (76.9 s/seed in arm B vs 55.2 s for `random_probe`) and has the smallest ID gap to `random_probe` in round 4
  (secondary: −1.5 ± 14.4 pp).
- **n from round-4 SDs (post-hoc planning numbers, `analyze_tier1_round4.required_n`):** for `jgar_fd` − `random_probe`
  the paired SD is 25.9 pp (ID) and 0.279 (ρ), so 80% power needs n = 55 at Δ = 10 pp ID and n = 63 at Δ = 0.10 ρ
  (n = 214 at Δ = 5 pp ID is out of budget). Proposed **n = 64 fresh seeds (15–78)**, never including seeds 0–14, so the test
  does not reuse data that shaped the hypothesis. Cost ≈ 64 × 132 s ≈ 2.3 h.
- **Primary:** H2′ depth ρ (`jgar_fd` − `random_probe`, Δ target 0.10). **Co-primary:** H1′ ID accuracy at Δ target
  10 pp (an explicitly coarser target; a 5 pp effect would remain undetectable and must be stated as such).
- **Secondary:** grokked indicator (ID ≥ 85%) paired difference with exact McNemar, because round-4 outcomes are close to
  bimodal and a rate comparison matches the data's shape better than a mean.
- Same config, decision rule, and reproducibility check (re-run one seed-0 run bit-identically first) as round 4; write and
  commit the PREREG before any run.
