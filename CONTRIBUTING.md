# Contributing to Jacobian-Guided Adaptive Recurrence (JGAR)

Thank you for your interest in testing, critiquing, and extending **Jacobian-Guided Adaptive Recurrence (JGAR)**!

This project is run as an **open, falsifiable research collaboration**. JGAR is an experimental hypothesis—not a proven technique—and our primary goal is to find out the truth about whether local Jacobian sensitivity diagnostics genuinely help neural networks allocate internal compute.

> **Negative results are first-class contributions.** Showing cleanly that Residual-Only halting matches JGAR, or demonstrating a task where JVP overhead outweighs savings, is just as valuable as a positive result and will be credited and documented equally.

---

## Five Ways to Contribute

1. **Empirical Benchmarks (Tier 1–3):** Run experiments from Section 6 of the paper (`paper/jgar_paper.pdf`) using `code/jgar/` or your own JAX/MLX/PyTorch harness.
2. **Ablations & Negative Results:** Stress-test the non-negotiable controls (`residual_only`, `random_probe`, `jgar_fd`, coupled vs. detached `sg(s)`).
3. **Systems & Kernel Optimization:** Profile `torch.func.jvp` vs. `jax.jvp` vs. finite-difference surrogates on CUDA, Apple Silicon (MPS/MLX), or TPUs.
4. **Theoretical Analysis:** Tighten contraction bounds, analyze Hutchinson probe variance under adaptive stopping, or explore non-contractive/periodic reasoning dynamics.
5. **Paper & Slides Improvements:** Fix typos, add relevant citations to `paper/references.bib`, clarify notation, or improve diagrams in `paper/main.tex` and `slides/index.html`.

---

## Scientific Integrity & Reporting Standards

To keep empirical findings trustworthy and directly comparable across contributors, please follow these standards when submitting experiment results:

1. **Match parameter budgets** within $\pm 5\%$ across compared models (especially fixed-depth vs. weight-tied recurrent models).
2. **Run at least 3 random seeds** (5+ seeds for headline falsification claims) and report mean $\pm$ standard deviation.
3. **Include the two non-negotiable controls** alongside any JGAR variant:
   - `residual_only`: identical controller using state $h^{(t)}$ and progress $\delta^{(t)}$ without JVP features.
   - `random_probe`: identical controller with matched-scale Gaussian noise in place of JVP scalars.
4. **Charge probe FLOPs transparently:** Report both *recurrent steps* $\bar{T}$ AND *total effective FLOPs / wall-clock latency* including JVP or finite-difference probes.
5. **Log exact reproducibility details:** Git commit SHA, hardware (GPU/CPU/MPS), PyTorch/JAX version, hyperparameters, and seed list.
6. **Never cherry-pick or hide failed runs.** Document collapsed halting, NaNs, or unstable hyperparameters honestly.

---

## Pull Request Workflow

1. Fork the repository and create a descriptive branch (`exp/carry-addition-tier1`, `theory/hutchinson-variance`, `paper/add-citation-xyz`).
2. For **code changes**:
   - Keep code clean, typed, and well-documented.
   - Run unit tests locally:
     ```bash
     PYTHONPATH=code python3 -m unittest discover -s code/tests -v
     # And if PyTorch is installed:
     PYTHONPATH=code pytest code/tests -v
     ```
3. For **paper changes (`paper/`)**:
   - Verify every new citation in `paper/references.bib` against primary sources (exact authors, venue, year, arXiv ID / DOI).
   - Rebuild `paper/jgar_paper.pdf` via `cd paper && make pdf` and inspect changed pages visually.
4. For **slides changes (`slides/`)**:
   - Edit `slides/index.html` and re-export `slides/jgar_slides.pdf` (instructions in `slides/README.md`).
5. Open a Pull Request using our PR template!

---

## Open-Science Co-Authorship Policy

Contributors who make substantive, verifiable contributions—including reproducible Tier 1–3 empirical studies (positive or negative), rigorous theoretical results, or major architectural/systems improvements—will be invited to join as **co-authors on the v1.0 empirical revision** of the JGAR paper (and credited in the repository acknowledgments for smaller improvements).

---

## Code of Conduct

Be constructive, rigorous, and kind. Critique ideas and equations sharply, never people.
