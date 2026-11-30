---
name: Experiment Report (Positive or Negative Result)
about: Share reproducible benchmark or ablation results testing the JGAR hypothesis
title: "[EXP] <Task / Tier> — <Short Summary>"
labels: ["experiment", "needs-review"]
---

> **Reminder:** Negative results, null margins over Residual-Only halting, and failure modes are just as valuable as positive results!

## 1. Hypothesis & Task Tested
- **Sub-hypothesis targeted:** (H1 / H2 / H3 / H4 / Ablation)
- **Benchmark & Tier:** (e.g., Tier 1 Carry-Chain Addition, Tier 2 Maze, Tier 3 WikiText-2)
- **Outcome Summary:** (Positive / Mixed / Negative / Inconclusive)

## 2. Experimental Setup & Reproducibility
- **Repo commit SHA / branch:**
- **Hardware:** (e.g., 1x RTX 4090, Apple M3 Max, CPU)
- **Framework & version:** (PyTorch / JAX / MLX version)
- **Parameter count (all models matched within ±5%?):**
- **Random seeds run (≥ 3 recommended):**

## 3. Results Table (Include Required Controls)

| Mode | Accuracy / Loss (mean ± std) | Mean Steps $\bar{T}$ | Effective FLOPs / Wall-Clock (incl. probes!) | Depth Correlation $\rho(\mathbb{E}[T\|x], d^*(x))$ | OOD Extrapolation |
|---|---|---|---|---|---|
| `fixed` | | | | N/A | |
| `pondernet` | | | | | |
| `residual_only` *(required)* | | | | | |
| `random_probe` *(required)* | | | | | |
| `jgar_dir` | | | | | |
| `jgar_hutch` / `jgar_fd` | | | | | |

## 4. Key Observations, Anomalies & Failure Modes
- Did halting collapse to $t=1$ or $T_{\max}$ under any hyperparameter settings?
- Did `detach_diagnostics=False` exhibit Jacobian gaming?
- Attach plots, logs, or link to a PR/notebook.
