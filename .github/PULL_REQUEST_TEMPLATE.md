## Summary

Briefly describe the experiment, theory update, code improvement, or paper/slide edit in this PR.

## Checklist

- [ ] **Scientific honesty:** Claims match actual reproduced measurements (or are clearly labeled analytical/conceptual).
- [ ] **Ablations (if empirical):** Includes `residual_only` and `random_probe` controls and transparently accounts for JVP/FD probe compute.
- [ ] **Code tests pass:** `PYTHONPATH=code python3 -m unittest discover -s code/tests -v` (and `pytest` if PyTorch is installed).
- [ ] **LaTeX builds cleanly (if editing `paper/`):** Compiled via `cd paper && make pdf` and inspected visually; all new BibTeX references verified.
- [ ] **Slides exported (if editing `slides/`):** `slides/jgar_slides.pdf` updated to match `slides/index.html`.
