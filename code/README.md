# JGAR Reference Implementation (`code/`)

This directory provides a minimal, modular PyTorch reference implementation of **Jacobian-Guided Adaptive Recurrence (JGAR)** along with all critical baselines and Tier 1 synthetic variable-depth benchmarks from Section 6 of the paper.

## Layout

- [`jgar/probes.py`](./jgar/probes.py) — Matrix-free sensitivity estimators:
  - `directional_contraction_jvp` (Estimator 1: deterministic 1-JVP $\kappa^{(t)}$)
  - `hutchinson_frobenius_jvp` (Estimator 2: dimension-normalized $K$-JVP $\hat{\nu}_F^{(t)}$)
  - `amortized_power_iteration_step` (Estimator 3: amortized 1-JVP + 1-VJP spectral estimate)
  - `finite_difference_jvp` (FlashAttention-compatible directional surrogate)
- [`jgar/model.py`](./jgar/model.py) — `JGARTransformer` + `compute_jgar_loss` with built-in ablation switches (`jgar_dir`, `jgar_hutch`, `jgar_full`, `jgar_fd`, `residual_only`, `random_probe`, `pondernet`, `fixed`).
- [`jgar/tasks.py`](./jgar/tasks.py) — Pure-Python Tier 1 variable-depth benchmark generators with exact ground-truth depth $d^*(x)$:
  - Variable-Density Binary Parity
  - Multi-Digit Addition stratified by carry-chain length
  - Iterative $k$-Hop Pointer Chasing
- [`scripts/train_tier1.py`](./scripts/train_tier1.py) — Reproducible multi-seed Tier 1 training & ablation CLI logging ID/OOD accuracy, mean steps, wall-clock latency, Spearman difficulty correlation $\rho(\mathbb{E}[T|x], d^*(x))$, and JSON trajectory traces.
- [`tests/test_jgar.py`](./tests/test_jgar.py) — Unit tests verifying task generators, mathematical JVP identities, the Tier 1 harness, and end-to-end forward/backward passes across all modes.

## Running a Tier 1 Experiment

```bash
PYTHONPATH=code python3 code/scripts/train_tier1.py \
  --task carry_add \
  --modes fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_fd \
  --seeds 0,1,2 \
  --epochs 15 \
  --output-json results_carry_add.json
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
