# D2.8 · Interrupted recording

The first process at `2952388` used base 130000. Its working directory disappeared while it was saving the last fit's Balanced checkpoint. It exited with FileNotFoundError. The final session JSON was never written. No raw checkpoint files from this process were recovered. The following progress messages survived. They count both main and transfer batches together. The starting load reading after warmup was 7.8335 and the longest reference distance was 1,448.

| Fit | Elapsed seconds | Gate8 within limit / 12 | Flex8 within limit / 12 |
|---|---:|---:|---:|
| 110201 | 13.61 | 10 | 11 |
| 110202 | 27.09 | 12 | 12 |
| 110203 | 41.17 | 12 | 12 |
| 110204 | 56.25 | 12 | 12 |
| 110205 | 70.75 | 12 | 12 |
| 110206 | 84.52 | 11 | 12 |
| 110207 | 98.46 | 12 | 12 |

An interim inspection after four fits identified Gate8 misses on I448 and I511 and a Flex8 miss on Slalom-heavy, all on fit 110201. The last complete progress message was for fit 110207. The eighth fit has no full summary. These incomplete observations do not support recomputing paired times or the registered decisions. Keep them separate from all final totals.

## Recovery amendment before generating replacement inputs

Use a new checkout in a persistent directory with the same Python, NumPy and PyTorch versions. Regenerate the 24,704 original layouts only to exclude them under the same symmetry check. Do not retime any of them. Use base **132000** for the replacement first session and retain **131000** for the second session. Keep the original number of batches, strategies, model fits, score cutoff, controls, timing order, comparisons and pass thresholds. Both sessions must finish with complete raw records. This changes only input generation and the exclusion set. Expect 138,624 unique layouts including the interrupted set and earlier studies.
