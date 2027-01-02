# Track E on MLX at 256 tokens

How much does a residual probe add to six fixed updates? If a cheaper
finite difference (FD) agrees closely with a Jacobian-vector product (JVP),
how often would the two still select different stopping steps?

This pilot for [#55](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/55)
uses frozen random weights and synthetic inputs. It measures diagnostic
cost and numerical agreement. The stopping analysis replays stored traces.
Training, a live controller, task accuracy and end-to-end speed remain open.

## Rebuild the tables offline

Run from the repository root with Python 3.11 or 3.12. Only the standard
library is needed to read the records or reproduce the stopping analysis.

```sh
export PYTHONPATH="$PWD/code"
python3 -m scripts.track_e_mlx.report
python3 -m scripts.track_e_mlx.report --json > track-e-mlx.json
python3 -m scripts.track_e_mlx.sensitivity > track-e-exits.csv
python3 code/tests/test_track_e_mlx.py -v
```

The JSON includes seed-level timings, paired overheads and FD errors.
The CSV includes all 48 fitted thresholds, calibration and held-out mean
steps, and counts of earlier and later stops.

## Protocol

- Reference [9c5c6ef](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/commit/9c5c6ef46b1017347f5b7e7b11c835ee2ba302e7),
  following the [M3 sweep](../track_e_m3_sweep/) for the frozen Track A
  setup. PyTorch 2.9.1 on CPU with four threads exports FP32 weights, an
  anchor and reference tensors for seeds 1, 2 and 3. For each model use
  the first 256 of 1024 random bytes generated with seed 10000 + model
  seed. Batch 1, width 256, eight heads, FFN 1024, zero prelude blocks,
  one tied recurrent block, dropout off.
- Apple M4 Pro, macOS 15.6, MLX 0.32.4 on GPU, Python 3.12.14, NumPy 2.6.0.
  Explicit masked attention is primary. The second path calls the MLX
  SDPA API. Kernel selection and fusion were not instrumented.
- Start at the anchor and update with h + G(h, anchor) six times.
  Hold the anchor fixed when differentiating F(h) = h + G(h). Divide
  each token's G by max(‖G‖, 1e-6) to form u. Apply the JVP to the full
  sequence, including causal cross-token effects. Compare J_F u − u to
  (G(h + εu) − G(h)) / ε with ε = 5e-4. For each token, κ is the norm
  of the resulting vector and ρ is its signed inner product with u.
- Compare against no probe for the same path and seed. Probe steps 1–5
  or 1, 3 and 5. FD reuses G and adds five or three G evaluations. Exact
  differentiation adds five or three JVP calls. These counts carry no
  assumption of equal FLOPs. Controls compute relative residual norms
  (`residual_only`) or draw three scalar fields per token
  (`random_probe`, two log-normal and one normal, as in the M3 sweep).
- For each seed, alternate path order by round. Within each path, rotate a
  seeded shuffle of nine settings and reshuffle every nine rounds. Each
  setting visits each slot two or three times over the 20 timed rounds.
  The five warmup rounds have a separate schedule.
- Reseed and synchronize before starting the clock. Include graph
  construction, random draws, evaluation of the final state and all
  diagnostics, and a final synchronization. Exclude setup, transfers,
  embedding, readout, finite checks, hashing and logging.
- Use the median and nearest-rank p95 within seed. Subtract that seed's
  no-probe median before summarizing added milliseconds. Percentages use
  the same paired baseline. Report mean ± sample SD across three seeds.
  The four runs reuse the same seeds on one machine.

## Observations

Added milliseconds for five probes and explicit attention are shown below.
The second pair used fresh environments. All four runs completed, including
both cadences and both controls.

| Run | No-probe median (ms) | JVP added (ms) | FD added (ms) |
| --- | ---: | ---: | ---: |
| first | 4.35 ± 1.57 | 6.47 ± 1.50 | 2.82 ± 0.16 |
| repeat | 5.51 ± 0.04 | 7.54 ± 0.10 | 2.95 ± 0.07 |
| clean1 | 4.73 ± 0.84 | 6.57 ± 0.24 | 2.62 ± 0.36 |
| clean2 | 3.79 ± 0.62 | 6.50 ± 0.95 | 2.94 ± 0.28 |

Timings varied substantially. For example, the three-probe FD overhead in
clean1 was 3.56 ± 3.72 ms. Load averages were sampled between seeds, with
no exclusivity or thermal control. Comparisons here stay within a run and
an attention path.

On shared CPU states and directions, maximum component error of the residual
JVP was 3.92e-8 or less. Free-running state error stayed below 6.7e-6.
The CPU parity guard is 1e-4 absolute. At step one, flipping the last
128 positions of state, anchor and direction left the first 128 residuals
and JVPs unchanged. Within each seed and path, final-state hashes agreed
across settings. For each path, 3,840 native JVP scalar pairs also matched
the published [CPU trajectory](../track_e_m3_sweep/L256/errors.csv) within
1e-6 including trajectory drift.

FD errors are measured separately on the native MLX trajectories. Worst
absolute differences over five steps, three seeds and all tokens were
7.55e-4 for κ and 6.47e-4 for ρ with explicit attention, rounded up.
The corresponding SDPA bounds were 7.81e-4 and 8.43e-4.

### Exploratory stopping sensitivity

Using the [Track A scores](../track_a_zeroshot_PREREG.md), stop at the
first score ≤ threshold, falling back to step six. For each path and score,
fit the threshold to the other two seeds' exact traces, minimizing absolute
error in the target mean depth and breaking ties towards smaller thresholds.
Apply this one threshold to both methods on the held-out seed. Count
positions with different stops across the three folds out of 768.

| Path and score | Target 2 | Target 3 | Target 4 | Target 5 |
| --- | ---: | ---: | ---: | ---: |
| Explicit κ | 8 | 6 | 3 | 3 |
| SDPA κ | 5 | 5 | 5 | 3 |
| Explicit abs(ρ) | 27 | 59 | 72 | 87 |
| SDPA abs(ρ) | 23 | 46 | 65 | 87 |

For explicit abs(ρ) at target 3, FD stopped earlier at 28 positions and
later at 31. Mean depth can hide much of that disagreement. These are
dependent tokens from three sequences. Exits have no feedback into the
saved states. This analysis was designed after the timing pilot.

## Repeat the pilot on Apple silicon

Use separate environments for the CPU export and the MLX run. The export
checks the source hashes of the three upstream reference modules. Both
commands require new output directories.

```sh
export PYTHONPATH="$PWD/code"
work=$(mktemp -d)
uv venv --python 3.12.14 "$work/torch"
uv pip install --python "$work/torch/bin/python" torch==2.9.1 numpy==2.6.0
uv venv --python 3.12.14 "$work/mlx"
uv pip install --python "$work/mlx/bin/python" mlx==0.32.4 mlx-metal==0.32.4 numpy==2.6.0
"$work/torch/bin/python" -m scripts.track_e_mlx.reference "$work/cpu"
"$work/mlx/bin/python" code/tests/test_track_e_mlx.py -v
"$work/mlx/bin/python" -m scripts.track_e_mlx.pilot "$work/cpu" "$work/run"
python3 -m scripts.track_e_mlx.report "$work/run" --json
python3 -m scripts.track_e_mlx.sensitivity "$work/run"
```

The [recorded tables](recorded/) contain all 5,400 timing rows including
warmups, 36 parity rows, 7,680 per-token rows and environment metadata.
The original per-seed files were combined losslessly, retaining one copy
of identical numerical traces and parity checks across runs. A fresh run
writes a single run label. The report rejects interrupted runs, duplicate
or missing trials, wrong probe counts and changes to final states within
a seed and path. New timings will vary.

OpenAI Codex assisted with implementation, local runs, clean-environment
checks, comparison against raw outputs and drafting this report.
