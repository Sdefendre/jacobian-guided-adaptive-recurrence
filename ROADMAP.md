# JGAR Research Roadmap

This roadmap tracks the progression of **Jacobian-Guided Adaptive Recurrence (JGAR)** from its initial v0.1 conceptual proposal through v0.2 preliminary multi-seed empirical testing and residual-operator analysis toward rigorous community validation (or falsification) in v1.0.

Want to claim an unchecked item? Open an issue or comment on an existing one so contributors can coordinate!

---

## Phase 0 — Conceptual Proposal & Reference Blueprint (v0.1) ✅

- [x] Synthesize the five pillars (Perceptrons, Backpropagation, Transformers, Recurrence, Jacobians) in an arXiv-style LaTeX preprint (`paper/jgar_paper.pdf`) with 26 verified academic citations.
- [x] Formalize matrix-free JVP estimators (1-JVP directional contraction $\kappa^{(t)}$, $K$-JVP normalized Hutchinson Frobenius $\hat{\nu}_F^{(t)}$, amortized power iteration, and finite-difference surrogate).
- [x] Derive analytical inference FLOP break-even bounds and failure-mode analysis.
- [x] Publish accompanying 16:9 presentation deck (`slides/jgar_slides.pdf` & `slides/index.html`) and live interactive 2D dynamical phase-space simulator (`site/index.html`).
- [x] Provide minimal PyTorch reference implementation (`code/jgar/`) with all ablation modes, Tier 1–3 harnesses, and unit tests.

---

## Phase 1 — Tier 1 Exact-Depth Synthetic Benchmarks & Diagnostics (v0.2) ✅

*Goal: Test Hypotheses H1 (diagnostic informativeness), H2 (unsupervised difficulty rank correlation), and H3 (OOD depth extrapolation) with exact ground-truth $d^*(x)$.*

- [x] Build reproducible PyTorch training script (`code/scripts/train_tier1.py`) & 1-click Google Colab notebook (`notebooks/jgar_tier1_quickstart.ipynb`).
- [x] **Pre-Flight Depth Separation (Issue #1)**: Verified that 1-layer global self-attention shortcuts `carry_add` ($99.0\%$ at $T=1$) and `parity` ($96.4\%$ at $T=1$), whereas `pointer_chase` ($N=8$, `pool="last"`) shows clean monotonic depth separation ($31.2\% \to 98.0\%$).
- [x] **Benchmark 1C — Iterative $k$-Hop Pointer Chasing (Issue #1)**: Ran all 8 modes across 5 seeds on Apple M4 Pro CPU (`experiments/tier1_pointer_chase_5seed.json`) — candid null margin over `residual_only` / `random_probe`.
- [x] **Ablation 1D & 1E — Jacobian Gaming & Sparse Cadence (Issue #1)**: Confirmed no Jacobian gaming at $\beta=0.05$ (`detach_diagnostics=False`, 3 seeds) and validated `+21%` overhead for `jgar_fd` at cadence $m=2$.
- [x] **KL-Warmup Follow-Up (PRs #3–#4)**: Ran 3-arm × 8-mode × 5-seed study (120 runs) falsifying the Issue #1 early-KL diagnosis — $\beta=0$ collapsed halting to step 1 ($\Delta\text{ID} = -12.9\text{ pp}$), showing the geometric prior supports depth.
- [ ] **Ablation 1F — Deep-Supervision Warmup & Longer Budget ($\ge 60$ epochs)**: Train uniform per-step CE during early epochs before activating PonderNet weighting so `fixed` and adaptive runs reliably grok 3–4 hops.

---

## Phase 2 — Tier 2 & Tier 3 Pilots + v0.2 Residual-Operator Redesign ($J_G = J_F - I$) ✅

*Goal: Scale to structured reasoning & causal LMs, diagnose v0.1 confounders, and test identity-free residual-operator probes.*

- [x] **Tier 2A & Tier 3 Pilot (Issue #2)**: Ran 3-seed $7\times 7$ Grid Maze (160K params) & real `Salesforce/wikitext` `wikitext-2-raw-v1` byte-level Causal LM (2.17M params) on Apple M4 Pro MPS GPU — uncovering **residual-identity saturation ($\kappa_F \to 1.000$)** and **hidden-state feature drowning**.
- [x] **Proposition 2 & v0.2 Implementation (Issue #5)**: Proved $(\kappa_F^{(t)})^2 = 1 + 2\rho_G^{(t)} + (\kappa_G^{(t)})^2$, implemented `residual_jacobian_jvp` / `residual_jacobian_fd` ($J_G = J_F - I$) plus `diag_only` and `gated` controllers (23/23 unit tests passing).
- [x] **v0.2 3-Seed MPS Evaluation (Issue #5)**: Confirmed $28.7\times$–$33.3\times$ sensitivity dynamic range, Maze vs. LM signed $\rho_G$ regime separation, $7\times$ stronger per-token LM surprisal correlation ($\rho = -0.276$), and promising (though high-variance) multi-metric gains for `gated jgar_v2_fd` across Maze & WikiText-2.
- [x] **v0.2 Preprint & Slides**: Folded Proposition 2, Section 7 empirical tables/plots, and candid verdicts into `paper/jgar_paper.pdf` (18 pp.) and `slides/jgar_slides.pdf` (16 slides).

---

## Phase 3 — High-Power Verification, Systems Scaling & Counterexamples 🔬 (Open for Contributors!)

*Goal: Resolve remaining 3-seed variance and test JGAR at realistic LM and hardware scales.*

- [ ] **High-Power `gated` $J_G$ Scaling ($n \ge 10$ seeds)**: Re-run Tier 2 Maze and Tier 3 LM comparing `gated` `jgar_v2_fd`/`jgar_v2_dir` against `residual_only` and `random_probe` with paired per-seed Student-$t$ intervals.
- [ ] **Tier 2B — Larger Mazes ($11\times 11$+) & Mini-Sudoku / CSP**: Test max/attention-pooled spatial diagnostics (to solve the sparse-frontier averaging issue in `diag_only`).
- [ ] **Tier 3B — Subword 10M–50M Causal LM (WikiText-2 / TinyStories / FineWeb-Edu)**: Evaluate per-token $(\kappa_G, \rho_G)$ on GPU (A100/H100/4090) with GPT-2 BPE tokenization.
- [ ] **Systems & Kernel Benchmarks**: Profile exact `torch.func.jvp`, `jax.jvp` (XLA), MLX, and higher-precision FD surrogates (fixing the late-step `fp32` FD cancellation floor) alongside FlashAttention at $L \in \{256, 512, 1024\}$.

---

## Phase 4 — Collaborative Empirical Paper (v1.0) 📄

- [ ] Synthesize high-power ($n \ge 10$) and 10M–50M LM positive and negative community findings into a definitive v1.0 empirical revision.
- [ ] Invite substantive contributors (empirical runs, negative counterexamples, systems benchmarks, theory) as co-authors and prepare formal arXiv submission.
