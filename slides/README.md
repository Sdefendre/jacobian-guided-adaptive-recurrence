# JGAR Accompanying Slides

This folder contains the accompanying 16-slide widescreen (16:9) presentation deck (v0.2) for **Jacobian-Guided Adaptive Recurrence (JGAR)**.

- **[`jgar_slides.pdf`](./jgar_slides.pdf)** — Print-ready 16:9 presentation PDF.
- **[`index.html`](./index.html)** — Zero-dependency, self-contained interactive HTML/SVG slide deck (works completely offline).

## Presenting Locally

Open `slides/index.html` directly in any modern browser:

```bash
open slides/index.html   # macOS
```

### Keyboard Controls

| Key | Action |
|---|---|
| `→` / `Space` / `J` | Next slide |
| `←` / `K` | Previous slide |
| `G` | Toggle grid overview |
| `P` | Print / Export PDF |
| `Home` / `End` | Jump to first / last slide |

## Re-exporting the PDF

To regenerate `jgar_slides.pdf` after editing `index.html` (macOS with Google Chrome):

```bash
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=slides/jgar_slides.pdf \
  "file://$(pwd)/slides/index.html"
```
