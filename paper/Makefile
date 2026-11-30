.PHONY: pdf clean

MAIN = main
OUT  = jgar_paper.pdf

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

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).toc $(MAIN).pdf
