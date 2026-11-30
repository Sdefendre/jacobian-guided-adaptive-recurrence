# Jacobian-Guided Adaptive Recurrence (JGAR)

> **Working Paper · Open Research Proposal (v0.1)** — *Jacobian-Guided Adaptive Recurrence (JGAR)* is a working name for a proposed experimental architecture, **not** an established or empirically validated research method. Positive results, negative results, ablations, and mathematical critiques are all explicitly welcome.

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
| **arXiv-Style Research Paper (PDF)** | [`paper/jgar_paper.pdf`](paper/jgar_paper.pdf) | 13-page preprint with 26 verified academic references, mathematical formulation, complexity break-even bounds, failure modes, and falsifiable experimental protocol |
| **LaTeX Source & arXiv Bundle** | [`paper/main.tex`](paper/main.tex), [`paper/references.bib`](paper/references.bib) | Full reproducible LaTeX + TikZ figures + `arxiv.sty` (`make pdf` and `make arxiv-tar` for direct arXiv upload) |
| **Accompanying Slides (PDF & Web)** | [`slides/jgar_slides.pdf`](slides/jgar_slides.pdf) · [Live Web Deck](https://sdefendre.github.io/jacobian-guided-adaptive-recurrence/slides/index.html) | 14-slide 16:9 presentation deck ready for talks, reading groups, and offline browser presenting |
| **Tier 1 Benchmark Harness & Colab** | [`code/scripts/train_tier1.py`](code/scripts/train_tier1.py) · [`notebooks/jgar_tier1_quickstart.ipynb`](notebooks/jgar_tier1_quickstart.ipynb) | Multi-seed Tier 1 CLI & Colab notebook + [First 5-seed pilot results (Issue #1)](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/issues/1) |
| **Tier 2 Maze & Tier 3 Causal LM (GPU)** | [`code/scripts/train_tier2_maze.py`](code/scripts/train_tier2_maze.py) · [`code/scripts/train_tier3_lm.py`](code/scripts/train_tier3_lm.py) · [`notebooks/jgar_tier2_tier3_colab_gpu.ipynb`](notebooks/jgar_tier2_tier3_colab_gpu.ipynb) | 1-click Colab A100/L4/T4 notebook for $9\times 9$ Grid Maze (with KL warmup & per-cell sensitivity wavefronts) and Per-Token Adaptive Causal LM on WikiText-2 / TinyStories |
| **Minimal PyTorch Reference Code** | [`code/jgar/`](code/jgar/) | JVP sensitivity probes (`probes.py`), `JGARTransformer` with all 8 ablation modes (`model.py`), Tier 1 exact-depth task generators (`tasks.py`), and unit tests |
| **Open Research Roadmap** | [`ROADMAP.md`](ROADMAP.md) | Phased experimental milestones (Tier 1–3) & falsification checklist |

---

## Why Contribute? (Open-Science Invitation)

This repository is intentionally released at **v0.1** prior to claiming any benchmark wins so the community can collaboratively test, sharpen, or cleanly falsify the idea. **Negative results and counterexamples are valued just as highly as positive results.**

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
  howpublished = {Working Paper (v0.1), GitHub},
  url          = {https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence}
}
```

---

## Licensing

- **Code** (`code/`): Released under the [MIT License](LICENSE).
- **Paper, Figures, and Slides** (`paper/`, `slides/`, `assets/`): Released under [Creative Commons Attribution 4.0 International (CC-BY-4.0)](https://creativecommons.org/licenses/by/4.0/).
