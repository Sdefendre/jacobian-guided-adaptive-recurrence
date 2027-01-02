# JGAR Reference Implementation (`code/`)

This directory provides a minimal, modular PyTorch reference implementation of **Jacobian-Guided Adaptive Recurrence (JGAR)** along with all critical baselines and Tier 1 synthetic variable-depth benchmarks from Section 6 of the paper.

## Layout

- [`jgar/probes.py`](./jgar/probes.py) — Matrix-free sensitivity estimators:
  - `directional_contraction_jvp` (Estimator 1: deterministic 1-JVP $\kappa^{(t)}$)
  - `hutchinson_frobenius_jvp` (Estimator 2: dimension-normalized $K$-JVP $\hat{\nu}_F^{(t)}$)
  - `amortized_power_iteration_step` (Estimator 3: amortized 1-JVP + 1-VJP spectral estimate)
  - `finite_difference_jvp` (FlashAttention-compatible directional surrogate)
  - `residual_jacobian_jvp`, `residual_jacobian_fd`, `residual_jacobian_direct_fd` (v0.2 identity-free residual-operator $J_G = J_F - I$ sensitivity $\kappa_G^{(t)}$ and signed Rayleigh $\rho_G^{(t)}$, including zero-cancellation direct-$G$ FD)
- [`jgar/model.py`](./jgar/model.py) — `JGARTransformer`, `HaltingController` (`concat`, `diag_only`, `gated`), and `compute_jgar_loss` with built-in ablation switches (`jgar_dir`, `jgar_hutch`, `jgar_full`, `jgar_fd`, `jgar_v2_dir`, `jgar_v2_fd`, `residual_only`, `random_probe`, `pondernet`, `fixed`).
- [`jgar/tasks.py`](./jgar/tasks.py) — Pure-Python Tier 1 variable-depth benchmark generators with exact ground-truth depth $d^*(x)$:
  - Variable-Density Binary Parity
  - Multi-Digit Addition stratified by carry-chain length
  - Iterative $k$-Hop Pointer Chasing
- [`jgar/maze.py`](./jgar/maze.py) — Tier 2 solvable $H \times W$ Grid Maze generator (exact BFS shortest path $d^*(x)$) + `JGARGridMazeModel` with per-cell sensitivity wavefront recording.
- [`jgar/lm.py`](./jgar/lm.py) — Tier 3 strictly causal `JGARLanguageModel` with **per-token adaptive halting** and per-token causal JVP/FD sensitivity probes.
- [`jgar/zeroshot.py`](./jgar/zeroshot.py) — Track A zero-shot test-time stopping engine (pure-Python Pareto frontier interpolation/AUC & FLOP-adjusted core-pass accounting, plus anytime Maze/LM trainers, trace collectors, and true causal state-freezing audit).
- [`scripts/`](./scripts/) — Training, evaluation, analysis, and plotting CLIs:
  - Training & evaluation: [`train_tier1.py`](./scripts/train_tier1.py), [`train_tier2_maze.py`](./scripts/train_tier2_maze.py), [`train_tier3_lm.py`](./scripts/train_tier3_lm.py), [`run_track_a_zeroshot.py`](./scripts/run_track_a_zeroshot.py)
  - Statistical analysis & exports: [`compare_tier1_arms.py`](./scripts/compare_tier1_arms.py), [`analyze_tier1_round4.py`](./scripts/analyze_tier1_round4.py), [`export_tier1_round4.py`](./scripts/export_tier1_round4.py), [`analyze_tier2_maze_round2.py`](./scripts/analyze_tier2_maze_round2.py), [`analyze_tier3_lm_round2.py`](./scripts/analyze_tier3_lm_round2.py), [`analyze_track_a_zeroshot.py`](./scripts/analyze_track_a_zeroshot.py)
  - Plotting: [`plot_tier1.py`](./scripts/plot_tier1.py), [`plot_tier2_tier3.py`](./scripts/plot_tier2_tier3.py), [`plot_v2_results.py`](./scripts/plot_v2_results.py)
  - The [D1.6 scripts](scripts/d16/) learn memory roles and stopping rules from maze answers. See the [results and reproduction steps](../experiments/d16/README.md).
  - The [D1.7 scripts](scripts/d17/) search for a cell-only solution to tied routes. See the [comparison and derivation](../experiments/d17/README.md).
  - The [D1.8 scripts](scripts/d18/) test [local search and gradient learning](../experiments/d18/README.md). The [structured neural follow-up](../experiments/d18/gradient-results.md) compares sampled and continuous symbol transitions on fresh mazes.
  - The [D1.9 scripts](scripts/d19/) train a local stopping rule from short answers. See the [timing tests and controls](../experiments/d19/README.md) and [side-by-side replay](../experiments/d19/replay.html).
  - The [D2.0 scripts](scripts/d20/) test Jacobian-guided stopping on soft paths. See the [report](../experiments/d20/README.md) and [interactive comparison](../experiments/d20/results.html).
  - The [D2.1 scripts](scripts/d21/) test nonlinear transport. See the [timings and controls](../experiments/d21/README.md), [route and gate bounds](../experiments/d21/bounds.md) and [offline comparison](../experiments/d21/results.html).
  - The [D2.2 scripts](scripts/d22/) test frozen routes on Apple Metal. See the [CPU and GPU measurements](../experiments/d22/README.md) and [offline maze explorer](../experiments/d22/results.html).
  - The [D2.3 scripts](scripts/d23/) time complete hybrid requests against serial and parallel CPU controls. See the [measurements and retest](../experiments/d23/README.md) and [offline timing explorer](../experiments/d23/results.html).
  - The [D2.4 scripts](scripts/d24/) measure whether adaptive CPU and Metal dispatch recovers calibration costs. See the [paired comparisons](../experiments/d24/README.md) and [interactive break-even calculator](../experiments/d24/results.html).
  - The [D2.5 scripts](scripts/d25/) replicate the one-worker CPU and Metal split at five batch sizes. See the [two-session results](../experiments/d25/README.md) and [interactive timing comparison](../experiments/d25/results.html).
  - The [D2.6 scripts](scripts/d26/) test density-based GPU assignment against two eight-worker CPU controls. See the [paired results and limits](../experiments/d26/README.md) and [offline comparison](../experiments/d26/results.html).
  - The [D2.7 scripts](scripts/d27/) compare random, fixed and input-based GPU assignments on shuffled mixtures. See the [room and island results](../experiments/d27/README.md) and [interactive comparison](../experiments/d27/results.html).
  - The [D2.8 scripts](scripts/d28/) compare CPU fallback with partial GPU batches. See the [registered results and transfer miss](../experiments/d28/README.md) and [interactive report](../experiments/d28/results.html).
  - The [D2.9 scripts](scripts/d29/) measure when raising the GPU quota helps on slalom and fork mixtures. See the [results and follow-up prediction](../experiments/d29/README.md) and [interactive timings](../experiments/d29/results.html).
  - The [D3.0 scripts](scripts/d30/) test the live GPU crossover and CPU queue ordering with repeated controls. See the [study results](../experiments/d30/README.md) and [interactive comparison](../experiments/d30/results.html).
  - The [D3.1 scripts](scripts/d31/) match the CPU queues across GPU quotas and isolate the effect of ordering cases on Metal. See the [study results](../experiments/d31/README.md) and [interactive comparison](../experiments/d31/results.html).
  - The [D3.2 scripts](scripts/d32/) test GPU tie ordering with adaptive quotas and repeated controls. See the [results and fresh S896 and S897 check](../experiments/d32/README.md) and [interactive comparison](../experiments/d32/results.html).
  - The [D3.3 scripts](scripts/d33/) isolate the earlier GPU allocation and repeat both GPU orders. See the [results and held-out quota prediction](../experiments/d33/README.md) and [interactive report](../experiments/d33/results.html).
  - The [D3.4 scripts](scripts/d34/) test jumping from 192 to 256 GPU cases with repeated live calls. See the [results and switch prediction](../experiments/d34/README.md) and [interactive report](../experiments/d34/results.html).
  - The [D3.5 scripts](scripts/d35/) test a switch at 640 and record CPU and Metal completion times. See the [results and timing caveat](../experiments/d35/README.md) and [interactive report](../experiments/d35/results.html).
  - The [D3.6 scripts](scripts/d36/) test whether independent CPU and Metal calibration predicts the faster allocation after charging for all six calls. See the [results and timing caveat](../experiments/d36/README.md) and [interactive report](../experiments/d36/results.html).
  - The [D3.7 scripts](scripts/d37/) compare two live calibration calls with six and two simple scheduling rules. See the [findings](../experiments/d37/README.md), [timing ledger](../experiments/d37/details.md) and [interactive report](../experiments/d37/results.html).
  - The [D3.8 scripts](scripts/d38/) test a minimum of 128 small mazes on Metal at the quota boundary. See the [findings](../experiments/d38/README.md), [timing ledger](../experiments/d38/details.md) and [interactive report](../experiments/d38/results.html).
- [`tests/`](./tests/) — Unit tests (`test_jgar.py`, `test_tier2_tier3.py`, `test_v2_residual_jacobian.py`, `test_zeroshot.py`) verifying task generators, BFS exactness, mathematical JVP and residual-$J_G$ identities, **strict LM causality under JVP/FD probes**, Track A zero-shot stopping, and end-to-end smoke tests across Tier 1, Tier 2, and Tier 3.

## Running a Tier 1 Experiment

```bash
PYTHONPATH=code python3 code/scripts/train_tier1.py \
  --task carry_add \
  --modes fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_fd \
  --seeds 0,1,2 \
  --epochs 15 \
  --output-json results_carry_add.json
```

### KL / compute-penalty warmup (Tier 1)

By default the KL-to-geometric-prior penalty is applied at full `--kl-beta` from step 0 (the Issue #1 setting). Two opt-in flags delay it so the backbone can learn deep compositions before compute pressure kicks in:

- `--kl-warmup-epochs W` — ramp the penalty linearly (per optimizer step) from 0 to `--kl-beta` over `W` epochs, then hold.
- `--kl-warmup-delay-epochs D` — hold it at exactly 0 for the first `D` epochs first ("pretrain-then-halt").

With both at 0 (the default), training is bit-for-bit identical to the code before these flags existed. When `--output-json out.json` is given, a reproducibility sidecar `out.meta.json` (CLI args, git commit, torch/python versions, device, wall time) is also written, and every result row carries a per-epoch `train_log` (effective `kl_beta`, task/KL loss, mean training steps).

### Task objective / deep supervision (Tier 1)

`--task-loss` selects the task term for halting modes (`fixed` always keeps its last-step CE):

- `halt` (default): `Σ_t p_t·CE_t`, the PonderNet expected loss. This is unchanged and bit-identical to earlier runs.
- `uniform`: `mean_t CE_t`, uniform deep supervision. In this mode the halting gate is trained only by the KL term.
- `mix`: `Σ_t p_t·CE_t + w·mean_t CE_t`, with `w = --uniform-weight` (default 1.0).

Every run also logs `step_accuracy`: the accuracy of each recurrent step's own readout, overall and per depth. It is an eval-only diagnostic that ignores the halting distribution. `compare_tier1_arms.py` turns it into final-step readout tables, paired deltas, and (with `--out-readout-png`) per-step readout curves.

Compare several runs of the same configuration (summary, per-depth table, paired per-seed deltas, and a 2×2 figure). Add `--grok-threshold 0.85` for a table counting runs that reach that ID accuracy:

```bash
python3 code/scripts/compare_tier1_arms.py \
  --arm "no warmup=experiments/tier1_pointer_chase_nowarmup_macmini_5seed.json" \
  --arm "warmup 10=experiments/tier1_pointer_chase_klwarmup10_5seed.json" \
  --paired "no warmup" "warmup 10" --out-md report.md --out-png compare.png
```

Or launch directly in Google Colab via [`notebooks/jgar_tier1_quickstart.ipynb`](../notebooks/jgar_tier1_quickstart.ipynb).

## Running Tests

Pure-Python tests (Tier 1 tasks + exact mathematical identities) run with zero external dependencies:

```bash
PYTHONPATH=code python3 -m unittest discover -s code/tests -v
```

To run the full PyTorch JVP & model tests:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
PYTHONPATH=code pytest code/tests -v
```

## Contributing Experiments

Please see [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`ROADMAP.md`](../ROADMAP.md) for the benchmark protocol, required ablations, and how to submit positive or negative experimental findings.
