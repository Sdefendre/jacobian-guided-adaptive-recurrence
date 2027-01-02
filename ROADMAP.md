# JGAR Research Roadmap

This roadmap tracks the progression of **Jacobian-Guided Adaptive Recurrence (JGAR)** from its initial v0.1 conceptual proposal through v0.2 residual-operator discovery and v0.3 pre-registered $n=15$ confirmatory studies across all three benchmark tiers toward pivoted post-v0.3 open investigations and v1.0 synthesis.

Want to claim an unchecked item? Open an issue or comment on an existing one so contributors can coordinate!

---

## Phase 0 — Conceptual Proposal & Reference Blueprint (v0.1) ✅

- [x] Synthesize the five pillars (Perceptrons, Backpropagation, Transformers, Recurrence, Jacobians) in an arXiv-style LaTeX preprint (`paper/jgar_paper.pdf`) with 26 verified academic citations.
- [x] Formalize matrix-free JVP estimators (1-JVP directional contraction $\kappa^{(t)}$, $K$-JVP normalized Hutchinson Frobenius $\hat{\nu}_F^{(t)}$, amortized power iteration, and finite-difference surrogate).
- [x] Derive analytical inference FLOP break-even bounds and failure-mode analysis.
- [x] Publish accompanying 16:9 presentation deck (`slides/jgar_slides.pdf` & `slides/index.html`) and live interactive 2D dynamical phase-space simulator (`site/index.html`).
- [x] Provide minimal PyTorch reference implementation (`code/jgar/`) with all ablation modes, Tier 1–3 harnesses, and unit tests.

---

## Phase 1 — Tier 1 Exact-Depth Synthetic Benchmarks & Confirmatory Studies (v0.2–v0.3) ✅

*Goal: Test diagnostic informativeness, difficulty rank correlation, training-budget grokking, and OOD depth extrapolation with exact ground-truth $d^*(x)$.*

- [x] Build reproducible PyTorch training script (`code/scripts/train_tier1.py`) & 1-click Google Colab notebook (`notebooks/jgar_tier1_quickstart.ipynb`).
- [x] **Pre-Flight Depth Separation (Issue #1)**: Verified that 1-layer global self-attention shortcuts `carry_add` ($99.0\%$ at $T=1$) and `parity` ($96.4\%$ at $T=1$), whereas `pointer_chase` ($N=8$, `pool="last"`) shows clean monotonic depth separation ($31.2\% \to 98.0\%$).
- [x] **Benchmark 1C — Iterative $k$-Hop Pointer Chasing (Issue #1)**: Ran all 8 modes across 5 seeds on Apple M4 Pro CPU (`experiments/tier1_pointer_chase_5seed.json`) — candid null margin over `residual_only` / `random_probe`.
- [x] **Ablation 1D & 1E — Jacobian Gaming & Sparse Cadence (Issue #1)**: Confirmed no Jacobian gaming at $\beta=0.05$ (`detach_diagnostics=False`, 3 seeds) and validated `+21%` overhead for `jgar_fd` at cadence $m=2$.
- [x] **KL-Warmup Follow-Up (PRs #3–#4)**: Ran 3-arm × 8-mode × 5-seed study (120 runs) falsifying the Issue #1 early-KL diagnosis — $\beta=0$ collapsed halting to step 1 ($\Delta\text{ID} = -12.9\text{ pp}$), showing the geometric prior supports depth.
- [x] **Deep-Supervision Objective Ablation (PR #6)**: Tested `uniform` ($-1.7 \pm 8.9\text{ pp}$) and `mix` ($\lambda=1$, $+0.7 \pm 6.3\text{ pp}$) — deep-supervision hypothesis not supported.
- [x] **Training-Budget & Confirmatory $n=15$ Study (PRs #7–#8)**: Confirmed 90-epoch grokking on `fixed` ($k=3$: $+14.1 \pm 12.1\text{ pp}$, $k=4$: $+25.3 \pm 18.6\text{ pp}$; stall rate $11/15 \to 5/15$). Pooled v0.1 JGAR vs. `random_probe` returned an underpowered null ($-6.8 \pm 13.9\text{ pp}$); 180-epoch exploratory runs confirmed diminishing returns and flat OOD ($25\text{–}31\%$).

---

## Phase 2 — Tier 2 & Tier 3 Pilots, Proposition 2 & Pre-Registered $n=15$ Confirmation (v0.2–v0.3) ✅

*Goal: Scale to structured reasoning & causal LMs, fix v0.1 residual-identity saturation & `fp32` FD cancellation, and run pre-registered $n=15$ confirmatory paired tests.*

- [x] **Tier 2A & Tier 3 Pilot (Issue #2)**: Ran 3-seed $7\times 7$ Grid Maze (160K params) & `Salesforce/wikitext` `wikitext-2-raw-v1` byte-level Causal LM (2.17M params) — uncovering **residual-identity saturation ($\kappa_F \to 1.000$)** and **hidden-state feature drowning**.
- [x] **Proposition 2 & v0.2 Implementation (Issue #5)**: Proved $(\kappa_F^{(t)})^2 = 1 + 2\rho_G^{(t)} + (\kappa_G^{(t)})^2$, implemented `residual_jacobian_jvp` / `residual_jacobian_fd` ($J_G = J_F - I$) plus `diag_only` and `gated` controllers, and verified $28.7\times$–$33.3\times$ $\kappa_G$ dynamic range in 3-seed MPS pilots.
- [x] **Zero-Cancellation Direct-$G$ FD Probe (`751830f`)**: Added `residual_jacobian_direct_fd()` evaluating $G(h+\eta\hat{u}) - G(h)$ directly, reducing `fp32` error against exact JVP from $47\%$ to $<10^{-4}$ at zero extra FLOPs (37/37 unit tests passing).
- [x] **Tier 2 Maze Round 2 Confirmatory Study (Issue #10, $n=15$ fresh seeds `3–17`)**: Confirmed exact-JVP fidelity (`0.0481` vs. `0.0470`, $34.4\times$ range) and established **well-powered nulls across all four primary hypotheses** ($\Delta\text{ID}$ vs. `random_probe` $-0.57 \pm 0.68\text{ pp}$, $p=0.091$; vs. `residual_only` $-1.09 \pm 1.14\text{ pp}$, $p=0.058$; fully compute-matched).
- [x] **Tier 3 WikiText-2 LM Round 2 Confirmatory Study (Issue #11, $n=15$ fresh seeds `3–17`)**: **H3 SUPPORTED (Holm–Bonferroni rejected)**: `jgar_v2_fd` outperforms `random_probe` on per-token $\rho(\kappa_G, \text{surprisal})$ by $-0.114 \pm 0.081$ ($p=0.0094$, 13/15 seeds) with strictly contractive $\rho_G < 0$ ($18.2\times$ range). **H1 & H2 well-powered nulls** (Val PPL $\Delta = -0.015 \pm 0.073$, $p=0.675$; $\Delta = -0.030 \pm 0.074$, $p=0.402$; compute-matched) — cleanly triggering **Falsification Criterion 1** on learned PonderNet halting gates.
- [x] **v0.3 Preprint, Slides & Interactive Simulator**: Updated `paper/jgar_paper.pdf` (20 pp.), `slides/jgar_slides.pdf` (17 slides), and `site/index.html` (live `v0.1 κ_F` vs. `v0.2 (κ_G, ρ_G)` toggle).

---

## Phase 3 — Pivoted Post-v0.3 Open Research Tracks 🔬 (Open for Contributors!)

*Goal: Exploit the validated $(\kappa_G, \rho_G)$ residual-operator sensor WITHOUT learned PonderNet gates, and test whether $J_G$ geometry unlocks OOD extrapolation and larger-LM efficiency.*

- [x] **Track A — Zero-Shot Test-Time Stopping (No Learned Gate, $n=15$ fresh seeds `1–15`, [`track_a_zeroshot_report.md`](experiments/track_a_zeroshot_report.md))**: Pre-registered within-checkpoint paired Pareto study on frozen anytime-trained Tier 2 Maze & Tier 3 WikiText-2 (`0+1L`) backbones. **Signal science confirmed (6/8 Holm–Bonferroni supported):** removing learned PonderNet gates lets hidden-state $\kappa_G$ beat $\delta$ across both domains (Maze AUC `+0.34 ± 0.13 pp`, $p=6.5\times 10^{-5}$, 14/15; Maze depth $\rho$ `+0.124 ± 0.091`, $p=0.011$; LM Val NLL AUC `-0.00073 ± 0.00020 nats`, $p=1.4\times 10^{-6}$, 15/15), beat static `fixed_step` on all 15/15 LM seeds ($p=6.4\times 10^{-6}$, true causal state-freeze $\Delta\text{PPL}=+0.0006$), and avoid the catastrophic **aleatoric entropy trap** on LM (`-0.291 PPL` vs. `entropy`, $p=2.4\times 10^{-19}$). **Systems reality check:** charging exact direct-$G$ FD probe passes causes $\kappa_G$ to lose on total FLOPs (`-18.5 pp` Maze / `+0.0214 nats` LM at $m=1$), while `logit_kl` leads when unembedding is cheap — cleanly motivating **Track B** (training-time $J_G$ regularization) and **Track C** (large-vocab BPE LMs where intermediate readout heads are costly).
- [ ] **Track A follow-up — [Reevaluate sparse probing](experiments/track_a_zeroshot_report.md#sparse-probing-correction).** Recompute the secondary $m=2$ comparison for Maze and WikiText-2 on seeds 1–15, restricting threshold decisions to probed steps and forcing the final exit. Update the paired estimates, confidence intervals and plots, then report the outcome.
- [ ] **Track B — Training-Time Contractive $J_G$ Regularization for OOD Extrapolation**: Add a direct differentiable penalty on expanding trajectories ($\max(0, \rho_G^{(t)})$ or $(\kappa_G^{(t)} - \tau)_+^2$) during training to test whether enforcing local contractivity fixes the flat OOD ceiling ($25\text{–}31\%$ on Tier 1, $\sim 18\%$ on Tier 2).
- [ ] **Track C — Subword 10M–50M Causal LM (WikiText-2 / TinyStories / FineWeb-Edu)**: Evaluate per-token $(\kappa_G, \rho_G)$ on GPU (A100/H100/4090) with GPT-2 BPE tokenization, testing both zero-shot early exit and per-token compute allocation at subword scale.
- [ ] **Track D — Larger Structured Reasoning ($11\times 11$+ Mazes & Mini-Sudoku / CSP)**: Evaluate spatial max/attention-pooled $(\kappa_G, \rho_G)$ wavefront detectors where long-horizon propagation creates sharper frontier dynamics.
- [ ] **Track E — Systems & Kernel Benchmarks**: Profile exact `torch.func.jvp`, `jax.jvp` (XLA), MLX, and zero-cancellation direct-$G$ FD (`jgar_v2_fd`) alongside FlashAttention at $L \in \{256, 512, 1024\}$.

---

## Phase 4 — Collaborative Empirical Paper (v1.0) 📄

- [ ] Synthesize post-v0.3 zero-shot stopping, contractive regularization, and 10M–50M LM findings (positive and negative) into a definitive v1.0 empirical revision.
- [ ] Invite substantive contributors (empirical runs, negative counterexamples, systems benchmarks, theory) as co-authors and prepare formal arXiv submission.
