# Jacobian-Guided Adaptive Recurrence (JGAR)

> **Working Paper · Open Research Proposal & Preliminary Evaluation (v0.2)** — *Jacobian-Guided Adaptive Recurrence (JGAR)* remains an experimental architecture under active empirical testing, **not** an established or validated method. This v0.2 update incorporates multi-seed Tier 1–3 benchmarks, candid null margins, a falsified Tier 1 KL-warmup diagnosis, and our Proposition 2 residual-operator decomposition ($J_G = J_F - I$). Positive results, negative results, ablations, and mathematical critiques are all explicitly welcome.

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
| **Live Project Page & Simulator** | [sdefendre.github.io/jacobian-guided-adaptive-recurrence](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/) ([`site/index.html`](site/index.html)) | Interactive 2D dynamical phase-space simulator (live exact JVP saddle escape vs. residual-only trap), inline links to slides & PDF |
| **arXiv-Style Research Paper (PDF)** | [`paper/jgar_paper.pdf`](paper/jgar_paper.pdf) | **18-page v0.2 preprint** with 26 verified academic references, Proposition 2 ($J_G = J_F - I$), complexity bounds, and Section 7 multi-seed Tier 1–3 empirical evaluation |
| **LaTeX Source & arXiv Bundle** | [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib) | Full reproducible LaTeX + TikZ + empirical figures (`make pdf` and `make arxiv-tar` for direct arXiv upload) |
| **Accompanying Slides (PDF & Web)** | [`slides/jgar_slides.pdf`](slides/jgar_slides.pdf) · [Live Web Deck](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/slides/index.html) | **16-slide 16:9 v0.2 deck** including preliminary Tier 1–3 results and v0.2 residual-operator plots |
| **Tier 1 Benchmark Harness & Colab** | [`code/scripts/train_tier1.py`](code/scripts/train_tier1.py) · [`notebooks/jgar_tier1_quickstart.ipynb`](notebooks/jgar_tier1_quickstart.ipynb) | Multi-seed Tier 1 CLI, `compare_tier1_arms.py`, & Colab notebook ([Issue #1](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/1), [PR #3](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/3), [PR #4](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/4)) |
| **Tier 2 Maze & Tier 3 Causal LM (GPU)** | [`code/scripts/train_tier2_maze.py`](code/scripts/train_tier2_maze.py) · [`code/scripts/train_tier3_lm.py`](code/scripts/train_tier3_lm.py) · [`notebooks/jgar_tier2_tier3_colab_gpu.ipynb`](notebooks/jgar_tier2_tier3_colab_gpu.ipynb) | Grid Maze (per-cell sensitivity wavefronts), Per-Token Adaptive Causal LM on WikiText-2, and v0.2 `jgar_v2_dir`/`jgar_v2_fd` + `diag_only`/`gated` sweeps ([Issue #2](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/2), [Issue #5](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/5)) |
| **PyTorch Reference Code & Tests** | [`code/jgar/`](code/jgar/) · [`code/tests/`](code/tests/) | Matrix-free JVP & FD probes (`probes.py`, including v0.2 `residual_jacobian_jvp/fd`), `JGARTransformer`, `JGARGridMazeModel`, `JGARLanguageModel`, and 23 passing unit tests |
| **Open Research Roadmap** | [`ROADMAP.md`](ROADMAP.md) | Phased experimental milestones (Tiers 1–3, v0.2 $J_G$ analysis, & v1.0 open tests) |

---

## Preliminary Empirical Snapshot (v0.2 — Candid Summary)

All raw multi-seed JSON logs and plots live in [`experiments/`](experiments/):

- **[Issue #1](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/1) & [PR #3](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/3)/[#4](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/4) (Tier 1 `pointer_chase`, 5 seeds + 120-run KL-warmup study):** Raw v0.1 JGAR matched `residual_only` and `random_probe` within noise (`~61%` vs `56.5%`/`60.0%`), `jgar_fd` ran `1.9×` faster than exact JVP, and the 3-arm KL-warmup follow-up cleanly **falsified** the Issue #1 hypothesis that epoch-0 KL caused early halting (removing $\beta$ collapsed halting to step 1, $\Delta\text{ID} = -12.9\text{ pp}$).
- **[Issue #2](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/2) (Tier 2 $7\times 7$ Maze & Tier 3 WikiText-2 Byte LM, 3 seeds, M4 Pro MPS):** Adaptive controllers cut Maze steps by 51% with strong depth alignment ($\rho \approx +0.64$), but raw v0.1 probes again showed null margins over controls—exposing **residual-identity saturation ($\kappa_F \to 1.00$ under $J_F = I + J_G$)** and **hidden-state feature drowning** (`11.64` identical PPL across modes on WikiText-2).
- **[Issue #5](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/5) (v0.2 Residual-Operator $J_G = J_F - I$ & Controller Ablations, 3 seeds, M4 Pro MPS):** Subtracting $\hat{u}$ at zero extra probe cost confirmed **Proposition 2** ($\kappa_G$ spans **$28.7\times$** on Maze and **$33.3\times$** on WikiText-2; signed $\rho_G$ separates expanding planning from pure LM damping; per-token $\rho(\kappa_G, \text{surprisal}) = -0.276$, $7\times$ stronger than v0.1). Balanced **`gated` + `jgar_v2_fd`** cut WikiText-2 PPL to **`11.27`** (`2.43` vs `2.87` steps) and led both controls across Maze ID (`93.1%`), OOD (`18.2%`), and alignment (`ρ = +0.691`), **though 3-seed variance remains too wide to claim statistical significance**—making high-power ($n \ge 10$ seed) and 10M–50M LM verification the #1 next test!

![v0.2 Residual-Operator Jacobian Comparison](experiments/v2_residual_jacobian_comparison.png)

---

## Why Contribute? (Open-Science Invitation)

This repository is intentionally developed in the open so the community can collaboratively test, sharpen, or cleanly falsify JGAR. **Negative results and counterexamples are valued just as highly as positive results.**

### High-Impact Ways to Contribute

- **Run Tier 1–3 Benchmarks** (accessible on a single GPU or Apple Silicon Mac): Variable-Density Parity, Carry-Chain Addition, $k$-Hop Pointer Chasing, Maze/Sudoku, or small-scale LMs.
- **Test the Two Critical Ablations**:
  1. *Residual-Delta-Only Halting* (`mode="residual_only"`) — isolates whether JVP sensitivity adds real signal beyond $\|\Delta h^{(t)}\|$.
  2. *Random-Probe Control* (`mode="random_probe"`) — rules out extra controller parameters or noise artifacts.
- **Systems & Fast-JVP Engineering**: Benchmark `torch.func.jvp`, `jax.jvp`, MLX, and the finite-difference surrogate (`mode="jgar_fd"`) alongside FlashAttention.
- **Theory & Critique**: Tighten contraction bounds for self-attention, analyze probe variance, or construct non-contractive counterexamples.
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

Pure-Python Tier 1 task & mathematical identity tests require zero external packages:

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
  month        = nov,
  howpublished = {Working Paper (v0.2), GitHub},
  url          = {https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence}
}
```

---

## Licensing

- **Code** (`code/`): Released under the [MIT License](LICENSE).
- **Paper, Figures, and Slides** (`paper/`, `slides/`, `assets/`): Released under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
