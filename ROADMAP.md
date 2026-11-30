# JGAR Research Roadmap

This roadmap tracks the progression of **Jacobian-Guided Adaptive Recurrence (JGAR)** from its initial v0.1 conceptual proposal toward rigorous empirical validation (or falsification) in v1.0.

Want to claim an unchecked item? Open an issue or comment on an existing one so contributors can coordinate!

---

## Phase 0 — Conceptual Proposal & Reference Blueprint (v0.1) ✅

- [x] Synthesize the five pillars (Perceptrons, Backpropagation, Transformers, Recurrence, Jacobians) in an arXiv-style LaTeX preprint (`paper/jgar_paper.pdf`) with 26 verified academic citations.
- [x] Formalize matrix-free JVP estimators (1-JVP directional contraction $\kappa^{(t)}$, $K$-JVP normalized Hutchinson Frobenius $\hat{\nu}_F^{(t)}$, amortized power iteration, and finite-difference surrogate).
- [x] Derive analytical inference FLOP break-even bounds and failure-mode analysis.
- [x] Publish accompanying 14-slide 16:9 presentation deck (`slides/jgar_slides.pdf` & `slides/index.html`).
- [x] Provide minimal PyTorch reference implementation (`code/jgar/`) with all 8 ablation modes and Tier 1 synthetic task generators + unit tests.

---

## Phase 1 — Tier 1 Exact-Depth Synthetic Benchmarks (CPU / Single GPU) 🔬

*Goal: Test Hypotheses H1 (diagnostic informativeness), H2 (unsupervised difficulty rank correlation), and H3 (OOD depth extrapolation) with exact ground-truth $d^*(x)$.*

- [x] Add a clean, reproducible PyTorch training script (`code/scripts/train_tier1.py`) & 1-click Google Colab notebook (`notebooks/jgar_tier1_quickstart.ipynb`) logging steps, FLOPs/latency, Spearman $\rho(\mathbb{E}[T|x], d^*(x))$, and OOD accuracy.
- [ ] **Benchmark 1A — Variable-Density Binary Parity**: Run all 8 modes (`fixed`, `pondernet`, `residual_only`, `random_probe`, `jgar_dir`, `jgar_hutch`, `jgar_full`, `jgar_fd`) across $\ge 5$ seeds.
- [ ] **Benchmark 1B — Multi-Digit Carry-Chain Addition**: Stratify accuracy and halting depth by exact carry-chain length $c \in \{0, \dots, L\}$; evaluate OOD extrapolation to longer carry chains.
- [ ] **Benchmark 1C — Iterative $k$-Hop Pointer Chasing**: Train on $k \in \{1..6\}$, test OOD extrapolation on $k \in \{7..12\}$.
- [ ] **Ablation 1D — Jacobian Gaming Check**: Compare `detach_diagnostics=True` ($\operatorname{sg}(s^{(t)})$) vs. `detach_diagnostics=False` (coupled second-order gradients).
- [ ] **Ablation 1E — Sparse Cadence Sweep**: Benchmark $m \in \{1, 2, 4\}$ on both matched-step and matched-FLOP frontiers.

---

## Phase 2 — Systems & Kernel Efficiency Benchmarks ⚡

*Goal: Measure real wall-clock overhead across hardware backends and validate hardware-friendly proxies.*

- [ ] Profile `torch.func.jvp` vs. `finite_difference_jvp` vs. standard forward pass on CUDA (A100/RTX 4090) and Apple Silicon (MPS / MLX).
- [ ] Implement a JAX (`jax.jvp`) reference port and compare XLA-compiled JVP overhead against eager PyTorch.
- [ ] Investigate FlashAttention / SDPA forward-mode JVP compatibility and memory footprint at longer sequence lengths ($L \in \{256, 512, 1024\}$).

---

## Phase 3 — Tier 2 & Tier 3 Structured Reasoning and Language Modeling 🧠

*Goal: Test whether Tier 1 findings transfer beyond synthetic algorithmic tasks (proceed only if Tier 1 results are not cleanly falsified, or to diagnose domain-specific failure modes).*

- [ ] **Tier 2A — Grid Maze Shortest Path**: Visualize per-step sensitivity $\kappa^{(t)}$ along latent planning trajectories.
- [ ] **Tier 2B — Mini-Sudoku / Constraint Satisfaction**: Compare JGAR against fixed-depth and PonderNet baselines on multi-step constraint propagation.
- [ ] **Tier 3 — Small-Scale Language Modeling (10M–50M params)**: Enable per-token sensitivity $\kappa_i^{(t)}$ on WikiText-2 / TinyStories and correlate with token surprisal and syntactic boundaries.

---

## Phase 4 — Collaborative Empirical Paper (v1.0) 📄

- [ ] Synthesize all community-reproduced positive and negative findings into Section 7 (Empirical Evaluation) of `paper/main.tex`.
- [ ] Publish complete experiment logs, seed tables, and plotting scripts.
- [ ] Invite substantive contributors as co-authors and prepare formal arXiv submission.
