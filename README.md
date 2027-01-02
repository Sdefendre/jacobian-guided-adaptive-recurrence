# Jacobian-Guided Adaptive Recurrence (JGAR)

> **Working Paper · Open Research Preprint & Pre-Registered 3-Tier Confirmatory Evaluation (v0.3)** — *Jacobian-Guided Adaptive Recurrence (JGAR)* is an experimental open-science project tested under pre-registered, falsifiable protocols. Across **three $n=15$ confirmatory studies** (PRs [#6](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/6)–[#9](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/9), [Issue #10](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/10), [Issue #11](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/11)), our v0.3 findings establish a clean **empirical split**: the **residual-operator probe $J_G = J_F - I$** (with zero-cancellation direct-$G$ FD) is **validated** as a genuine internal-geometry sensor (Holm–Bonferroni confirmed on WikiText-2, $p = 0.0094$), while feeding detached sensitivity scalars into **learned PonderNet halting gates** returns **well-powered nulls** within pre-registered target margins (triggering Falsification Criterion 1). Positive results, negative results, zero-shot stopping tests, and training-time $J_G$ regularization experiments are all explicitly welcome.

[![Build Paper & Run Tests](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/actions/workflows/build-paper.yml/badge.svg)](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/actions/workflows/build-paper.yml)
[![Project Page & Simulator](https://img.shields.io/badge/Live%20Site-Simulator%20%26%20Slides-0f766e.svg)](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/)
[![Tier 1 Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sdefendre/jacobian-guided-adaptive-recurrence/blob/main/notebooks/jgar_tier1_quickstart.ipynb)
[![Tier 2 & 3 GPU Colab](https://img.shields.io/badge/Colab%20GPU-Tier%202%20Maze%20%26%20Tier%203%20LM-f9ab00.svg?logo=googlecolab)](https://colab.research.google.com/github/Sdefendre/jacobian-guided-adaptive-recurrence/blob/main/notebooks/jgar_tier2_tier3_colab_gpu.ipynb)
[![Paper PDF](https://img.shields.io/badge/Paper-arXiv--Style%20PDF-b31b1b.svg)](paper/jgar_paper.pdf)
[![Slides PDF](https://img.shields.io/badge/Slides-16%3A9%20PDF-1e3a8a.svg)](slides/jgar_slides.pdf)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Paper License: CC BY 4.0](https://img.shields.io/badge/Paper%20%26%20Slides-CC--BY--4.0-green.svg)](LICENSE)
[![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen.svg)](CONTRIBUTING.md)

---

## Central Hypothesis

> **Can a neural network learn to allocate its own computational resources by measuring the sensitivity and progress of its internal computations?**

JGAR synthesizes five foundational ideas in neural computation into a single adaptive loop:

1. **Rosenblatt's Perceptrons** (1958) — atomic linear + nonlinear computational units.
2. **Backpropagation** (1986) — reverse-mode automatic differentiation (VJPs) for end-to-end credit assignment, whose dual is forward-mode AD (JVPs).
3. **Transformers** (2017) — content-addressed multi-head self-attention as global information integrators.
4. **Recurrence as Internal Refinement** (ACT, Universal Transformers, DEQs, Looped Transformers, Recurrent Depth) — decoupling reasoning depth from parameter count.
5. **Jacobians as Sensitivity Instruments** — measuring whether the local transition operator $F_\theta$ is contracting toward a stable fixed point or still operating in an unstable/high-sensitivity regime.

Because materializing full state-to-state Jacobians scales as $\mathcal{O}(D^2)$ and is intractable for realistic sequence models, JGAR uses **matrix-free Jacobian–vector products (JVPs)** — centered on a deterministic, single-JVP *trajectory-aligned directional contraction ratio* $\kappa^{(t)} = \|J_h^{(t)} \hat{u}^{(t)}\|_2$, an unbiased $K$-probe Hutchinson Frobenius estimator $\hat{\nu}_F^{(t)}$, and a hardware-friendly finite-difference surrogate — paired with state-space progress $\delta^{(t)}$ to drive a detached probabilistic halting controller.

![JGAR Architecture](assets/jgar-architecture.svg)

---

## Artifacts in This Repository

| Artifact | Location | Description |
|---|---|---|
| **Live Project Page & Simulator** | [sdefendre.github.io/jacobian-guided-adaptive-recurrence](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/) ([`site/index.html`](site/index.html)) | Interactive 2D dynamical phase-space simulator with live **`v0.1 κ_F` vs. `v0.2 (κ_G, ρ_G)`** residual-operator probe toggle, inline links to slides & PDF |
| **arXiv-Style Research Paper (PDF)** | [`paper/jgar_paper.pdf`](paper/jgar_paper.pdf) | **20-page v0.3 preprint** with 26 verified references, Proposition 2 ($J_G = J_F - I$), zero-cancellation direct-$G$ FD, and complete pre-registered $n=15$ Tier 1–3 confirmatory evaluation |
| **LaTeX Source & arXiv Bundle** | [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib) | Full reproducible LaTeX + TikZ + empirical figures (`make pdf` and `make arxiv-tar` for direct arXiv upload) |
| **Accompanying Slides (PDF & Web)** | [`slides/jgar_slides.pdf`](slides/jgar_slides.pdf) · [Live Web Deck](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/slides/index.html) | **17-slide 16:9 v0.3 deck** covering the 5-pillar synthesis, Proposition 2, the 3-tier empirical split, and pivoted open research tracks |
| **Tier 1 Benchmark Harness & Colab** | [`code/scripts/train_tier1.py`](code/scripts/train_tier1.py) · [`notebooks/jgar_tier1_quickstart.ipynb`](notebooks/jgar_tier1_quickstart.ipynb) | Multi-seed Tier 1 CLI, deep-supervision & budget ablations, `compare_tier1_arms.py`, & Colab notebook ([Issue #1](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/1), [PRs #3–#8](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pulls?q=is%3Apr+is%3Aclosed)) |
| **Tier 2 Maze & Tier 3 Causal LM (GPU)** | [`code/scripts/train_tier2_maze.py`](code/scripts/train_tier2_maze.py) · [`code/scripts/train_tier3_lm.py`](code/scripts/train_tier3_lm.py) · [`notebooks/jgar_tier2_tier3_colab_gpu.ipynb`](notebooks/jgar_tier2_tier3_colab_gpu.ipynb) | Grid Maze & WikiText-2 Causal LM trainers, pre-registered $n=15$ paired-test analyzers (`analyze_tier2_maze_round2.py`, `analyze_tier3_lm_round2.py`), & GPU Colab ([Issue #2](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/2), [#5](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/5), [#10](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/10), [#11](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/11)) |
| **PyTorch Reference Code & Tests** | [`code/jgar/`](code/jgar/) · [`code/tests/`](code/tests/) | Matrix-free JVP, FD, direct-$G$ FD probes (`probes.py`), Track A zero-shot stopping engine (`zeroshot.py`), `JGARTransformer`, `JGARGridMazeModel`, `JGARLanguageModel`, and 44 passing unit tests |
| **Open Research Roadmap** | [`ROADMAP.md`](ROADMAP.md) | Completed 3-tier confirmatory milestones (v0.1–v0.3) and pivoted post-v0.3 open tracks (zero-shot stopping, contractive $J_G$ regularization, 10M–50M LM) |

---

## Empirical Snapshot (v0.3 — Pre-Registered 3-Tier Empirical Split)

All pre-registration protocols (`*_PREREG.md`), raw multi-seed JSON logs, paired Student-$t$ reports, and diagnostic figures live in [`experiments/`](experiments/):

| Study & Pre-Registration | Scope & Design | Primary Verdict |
|---|---|---|
| **Tier 1 `pointer_chase`** ([PR #6](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/6), [#7](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/7), [#8](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/8)) | $n=15$ confirmatory at 90 ep (+ 180 ep exploratory); deep-supervision ablations | **Training-budget hypothesis supported** (`fixed` $k=3$: $+14.1 \pm 12.1\text{ pp}$, $k=4$: $+25.3 \pm 18.6\text{ pp}$; stall rate $11/15 \to 5/15$). Deep supervision not supported. Pooled v0.1 JGAR vs. `random_probe`: underpowered null ($-6.8 \pm 13.9\text{ pp}$); OOD flat at $25\text{–}31\%$. |
| **Direct-$G$ FD Fix** ([`751830f`](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/commit/751830f)) | Evaluate $G(h+\eta\hat{u}) - G(h)$ directly (`residual_jacobian_direct_fd`) | **Eliminated `fp32` cancellation floor** at zero extra FLOPs: mismatch vs. exact JVP drops from $47\%$ to $<10^{-4}$; Tier 2 step-8 $\kappa_G$ matches exact JVP (`0.0481` vs. `0.0470`, **$34.4\times$ dynamic range**). |
| **Tier 2 $7\times 7$ Grid Maze Round 2** ([Issue #10](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/10)) | $n=15$ fresh seeds (`3–17`), `gated`, `160K` params, direct-$G$ FD | **Well-powered null across all 4 endpoints** within target margin ($\Delta\text{ID}$ vs. `random_probe` $-0.57 \pm 0.68\text{ pp}$, $p=0.091$; vs. `residual_only` $-1.09 \pm 1.14\text{ pp}$, $p=0.058$; alignment $\Delta\rho \in [-0.038, +0.010]$; compute-matched $\Delta\mathbb{E}[T] \le 0.031$). |
| **Tier 3 WikiText-2 Byte LM Round 2** ([Issue #11](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/11)) | $n=15$ fresh seeds (`3–17`), `gated`, `2.17M` params, direct-$G$ FD | **H3 SUPPORTED (Holm–Bonferroni rejected):** `jgar_v2_fd` achieves stronger $\rho(\kappa_G, \text{surprisal})$ than `random_probe` by **$-0.114 \pm 0.081$ ($p = 0.0094$, 13/15 seeds)** with strictly contractive $\rho_G < 0$ ($18.2\times$ $\kappa_G$ range). **H1 & H2 well-powered nulls:** Val PPL $\Delta = -0.015 \pm 0.073$ ($p=0.675$) and $-0.030 \pm 0.074$ ($p=0.402$); compute-matched ($\Delta\mathbb{E}[T] = -0.015$). |
| **Track A — Zero-Shot Stopping (No Gate)** ([`track_a_zeroshot_report.md`](experiments/track_a_zeroshot_report.md)) | $n=15$ fresh seeds (`1–15`), frozen anytime Maze ($7\times 7$) & LM (`0+1L`) | **6/8 primary hypotheses SUPPORTED (Holm–Bonferroni):** without learned gates, hidden-state $\kappa_G$ beats $\delta$ across both domains (Maze AUC `+0.34 pp`, $p=6.5\times 10^{-5}$; LM AUC `-0.00073 nats`, $p=1.4\times 10^{-6}$, 15/15), beats static `fixed_step` on 15/15 LM seeds ($p=6.4\times 10^{-6}$; state-freeze $\Delta\text{PPL}=+0.0006$), and beats `entropy` by **`-0.291 PPL`** ($p=2.4\times 10^{-19}$, exposing the aleatoric entropy trap). At matched core-pass budgets, $\kappa_G$ trails fixed depth on both tasks when probing every eligible step ($m=1$). We [withdraw the sparse comparison](experiments/track_a_zeroshot_report.md#sparse-probing-correction) ($m=2$) pending reevaluation. |

**Bottom line:** The **residual-operator sensor** $(\kappa_G, \rho_G)$ works cleanly and cheaply, confirming genuine local contraction/expansion geometry across tasks. However, **pre-committed Falsification Criterion 1 is triggered** for detached scalar inputs to learned PonderNet halting MLPs: downstream learned gates do not gain statistically significant accuracy or perplexity over matched `residual_only` and `random_probe` controls.

![Tier 2 Maze Round 2 Pre-Registered n=15 Confirmatory Study](assets/tier2_maze_v2_round2_tests.png)

![Tier 3 WikiText-2 LM Round 2 Pre-Registered n=15 Confirmatory Study](assets/tier3_lm_v2_round2_tests.png)

---

## Why Contribute? (Open-Science Invitation)

This repository is intentionally developed in the open so the community can collaboratively test, sharpen, or cleanly falsify JGAR. **Negative results and counterexamples are valued just as highly as positive results.**

### High-Impact Ways to Contribute (Pivoted Post-v0.3 Tracks)

Now that the $n=15$ confirmatory runs have closed the learned-PonderNet-gate question at small scale, the highest-leverage open tracks are:

- **Track A — Zero-Shot Test-Time Stopping (No Learned Gate):** Apply $(\kappa_G^{(t)}, \rho_G^{(t)})$ directly as a threshold/hysteresis stopping rule on frozen fixed-depth recurrent models, testing Pareto compute–quality frontiers without PonderNet optimization interference.
- **Track B — Training-Time Contractive $J_G$ Regularization:** Penalize positive $\rho_G^{(t)}$ or unbounded $\kappa_G^{(t)}$ during training (via smooth Jacobian penalties) to test whether enforcing local contractivity unlocks **OOD depth extrapolation** where Tier 1 ($25\text{–}31\%$) and Tier 2 ($18\%$) currently plateau.
- **Track C — Subword 10M–50M Causal LM Scaling (GPU):** Evaluate per-token $(\kappa_G, \rho_G)$ with GPT-2 BPE tokenization on WikiText-2 / TinyStories / FineWeb-Edu, testing both early-exit heuristics and per-token compute routing.
- **Track D — Systems & Fast-JVP Engineering:** Profile `torch.func.jvp`, `jax.jvp`, MLX, and direct-$G$ FD (`mode="jgar_v2_fd"`) alongside FlashAttention at sequence lengths $L \in \{256, 512, 1024\}$.
- **Co-Authorship Policy**: Contributors who submit reproducible empirical studies (positive or negative), substantial theoretical analyses, or core architectural improvements will be invited to join as **co-authors on the v1.0 empirical revision** of the paper.

Start by reading [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`ROADMAP.md`](ROADMAP.md), or open an issue using our templates:
- [Submit an Experiment Report](.github/ISSUE_TEMPLATE/experiment-report.md)
- [Submit a Theory Critique / Counterexample](.github/ISSUE_TEMPLATE/theory-critique.md)
- [Propose a Benchmark Task](.github/ISSUE_TEMPLATE/benchmark-proposal.md)

---

## Quick Start

### 1. Build the Paper or arXiv Submission Tarball Locally

```bash
cd paper
make pdf        # Compiles paper/jgar_paper.pdf (tectonic, latexmk, or pdflatex)
make arxiv-tar  # Packages main.tex + arxiv.sty + main.bbl + references.bib for arXiv upload
```

### 2. Run Reference Unit Tests & Tier 1 Benchmarks

Run these commands from the repository root. Use Python 3.11 to match [CI](.github/workflows/build-paper.yml). The Tier 1 task and mathematical identity tests run with the standard library. Tests that require PyTorch are skipped until its dependencies are installed.

```bash
PYTHONPATH=code python3 -m unittest discover -s code/tests -v
```

Run the full PyTorch JVP tests and Tier 1 multi-seed ablation harness:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
PYTHONPATH=code pytest code/tests -v

PYTHONPATH=code python3 code/scripts/train_tier1.py \
  --task carry_add \
  --modes fixed,pondernet,residual_only,random_probe,jgar_dir,jgar_fd \
  --seeds 0,1,2 \
  --epochs 15
```

### 3. Present the Slides Locally

```bash
open slides/index.html   # macOS (or open in any browser)
```

---

## Citation

If you reference this working paper, experimental protocol, or starter implementation, you can use GitHub's **"Cite this repository"** button (`CITATION.cff`) or the BibTeX entry below:

```bibtex
@misc{defendre2026jgar,
  title        = {Jacobian-Guided Adaptive Recurrence: Learning to Allocate Internal Computation via Local Sensitivity Diagnostics},
  author       = {Defendre, Steve},
  year         = {2026},
  month        = dec,
  howpublished = {Working Paper (v0.3), GitHub},
  url          = {https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence}
}
```

---

## Licensing

- **Code** (`code/`): Released under the [MIT License](LICENSE).
- **Paper, Figures, and Slides** (`paper/`, `slides/`, `assets/`): Released under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
