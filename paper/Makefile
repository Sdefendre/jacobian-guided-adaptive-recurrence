.PHONY: pdf arxiv-tar clean

MAIN    = main
OUT     = jgar_paper.pdf
ARXIV   = jgar_arxiv_submission.tar.gz

pdf:
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile $(MAIN).tex --keep-logs && mv $(MAIN).pdf $(OUT); \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode $(MAIN).tex && cp $(MAIN).pdf $(OUT); \
	else \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		bibtex $(MAIN) && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		cp $(MAIN).pdf $(OUT); \
	fi

# Build a clean arXiv-ready source bundle (includes compiled .bbl as required by arXiv)
arxiv-tar:
	@if command -v tectonic >/dev/null 2>&1; then \
		tectonic -X compile $(MAIN).tex --keep-intermediates && rm -f $(MAIN).pdf; \
	elif command -v latexmk >/dev/null 2>&1; then \
		latexmk -pdf -interaction=nonstopmode $(MAIN).tex; \
	else \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		bibtex $(MAIN) && \
		pdflatex -interaction=nonstopmode $(MAIN).tex && \
		pdflatex -interaction=nonstopmode $(MAIN).tex; \
	fi
	COPYFILE_DISABLE=1 tar -czf $(ARXIV) $(MAIN).tex arxiv.sty $(MAIN).bbl references.bib figures
	@echo "Created arXiv submission bundle: paper/$(ARXIV)"

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).toc $(MAIN).pdf $(ARXIV)
