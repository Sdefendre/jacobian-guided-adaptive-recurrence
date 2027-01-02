# D3.8 · Timing ledger

[Findings](README.md) · [Rules](protocol.md) · [Summary](summary.json)

One pair is a batch and a fit within one session. Mean times use the median of twelve calls per pair. Positive savings favor Floor128. Parentheses give batch wins over all eight fits. The two recordings have distinct layouts. Matched repeats use fresh calls in different positions.

## Decisions

| Test | Arithmetic | Confirmed |
|---|---|---|
| Natural target | yes | yes |
| Direct256 target | yes | yes |
| Q 127 at L 640 vs both 64 rules | yes | yes |
| Also beats 256 | yes | yes |
| Unconditioned change vs Direct256 | no | no |

## First session

Load gate passed yes. Median load 6.61. Above 32 on 0/448 starts. Longest interval 2.991 s. Largest clock difference 0.000033 s. Clean session yes.


### Original calls

Coverage counts pairs within 10% of the faster Flex8 or FixedAxes call in this measurement. Both candidate columns use the same reference.

| Group | Pairs | Changed | Floor ms | Direct ms | Flex ms | Axes ms | Floor coverage | Direct coverage | vs Direct | vs 64 | vs 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 8 | 8.036 | 8.043 | 8.643 | 8.309 | 96 | 96 | +0.08% (5/12) | +7.50% (12/12) | +3.28% (7/12) |
| Crossover | 128 | 0 | 6.767 | 6.749 | 6.778 | 7.632 | 120 | 122 | -0.27% (9/16) | +1.96% (13/16) | +11.34% (13/16) |
| Transfer | 64 | 0 | 10.231 | 10.252 | 10.602 | 10.515 | 64 | 64 | +0.21% (5/8) | +6.21% (7/8) | +2.69% (4/8) |
| Boundary | 160 | 72 | 6.766 | 6.905 | 6.924 | 7.429 | 159 | 160 | +2.01% (18/20) | +3.62% (19/20) | +8.91% (20/20) |
| Changed, unconditioned | 8 | 8 | 6.751 | 7.018 | 7.057 | 7.335 | 8 | 8 | +3.81% (1/1) | +3.15% (1/1) | +7.96% (1/1) |
| Same, unconditioned | 216 | 0 | 7.332 | 7.314 | 7.596 | 7.944 | 208 | 210 | -0.24% (13/27) | +4.70% (24/27) | +7.71% (19/27) |
| Q 127, L 639 | 8 | 0 | 7.050 | 6.998 | 7.051 | 7.485 | 8 | 8 | -0.74% (0/1) | -0.79% (0/1) | +5.81% (1/1) |
| Q 127, L 640 | 64 | 64 | 6.782 | 7.045 | 7.069 | 7.406 | 63 | 64 | +3.73% (8/8) | +3.74% (8/8) | +8.43% (8/8) |
| Q 127, L 641 | 8 | 8 | 6.738 | 6.954 | 7.029 | 7.430 | 8 | 8 | +3.11% (1/1) | +4.28% (1/1) | +9.31% (1/1) |
| Q 128, L 639 | 8 | 0 | 6.654 | 6.680 | 6.713 | 7.297 | 8 | 8 | +0.39% (1/1) | +3.97% (1/1) | +8.81% (1/1) |
| Q 128, L 640 | 64 | 0 | 6.732 | 6.789 | 6.783 | 7.458 | 64 | 64 | +0.83% (7/8) | +3.89% (8/8) | +9.73% (8/8) |
| Q 128, L 641 | 8 | 0 | 6.774 | 6.802 | 6.873 | 7.445 | 8 | 8 | +0.40% (1/1) | +3.81% (1/1) | +9.01% (1/1) |

### Repeat calls

Coverage counts pairs within 10% of the faster Flex8 or FixedAxes call in this measurement. Both candidate columns use the same reference.

| Group | Pairs | Changed | Floor ms | Direct ms | Flex ms | Axes ms | Floor coverage | Direct coverage | vs Direct | vs 64 | vs 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 8 | 7.998 | 8.045 | 8.487 | 8.296 | 95 | 96 | +0.59% (7/12) | +7.81% (12/12) | +3.59% (11/12) |
| Crossover | 128 | 0 | 6.760 | 6.773 | 6.721 | 7.648 | 121 | 122 | +0.20% (8/16) | +1.73% (13/16) | +11.61% (14/16) |
| Transfer | 64 | 0 | 10.182 | 10.219 | 10.527 | 10.532 | 62 | 62 | +0.36% (7/8) | +6.48% (7/8) | +3.33% (6/8) |
| Boundary | 160 | 72 | 6.775 | 6.892 | 6.890 | 7.410 | 160 | 159 | +1.71% (15/20) | +3.31% (19/20) | +8.57% (20/20) |
| Changed, unconditioned | 8 | 8 | 6.835 | 7.021 | 7.008 | 7.317 | 8 | 8 | +2.64% (1/1) | +2.31% (1/1) | +6.58% (1/1) |
| Same, unconditioned | 216 | 0 | 7.307 | 7.330 | 7.495 | 7.948 | 208 | 210 | +0.30% (14/27) | +4.76% (24/27) | +8.06% (24/27) |
| Q 127, L 639 | 8 | 0 | 7.047 | 7.050 | 7.046 | 7.457 | 8 | 8 | +0.05% (1/1) | -0.84% (0/1) | +5.50% (1/1) |
| Q 127, L 640 | 64 | 64 | 6.755 | 7.042 | 7.034 | 7.371 | 64 | 63 | +4.06% (8/8) | +3.99% (8/8) | +8.36% (8/8) |
| Q 127, L 641 | 8 | 8 | 6.732 | 6.975 | 7.014 | 7.353 | 8 | 8 | +3.48% (1/1) | +3.98% (1/1) | +8.43% (1/1) |
| Q 128, L 639 | 8 | 0 | 6.716 | 6.675 | 6.658 | 7.329 | 8 | 8 | -0.61% (0/1) | +2.32% (1/1) | +8.36% (1/1) |
| Q 128, L 640 | 64 | 0 | 6.775 | 6.755 | 6.748 | 7.447 | 64 | 64 | -0.30% (4/8) | +3.07% (8/8) | +9.03% (8/8) |
| Q 128, L 641 | 8 | 0 | 6.755 | 6.773 | 6.818 | 7.507 | 8 | 8 | +0.25% (1/1) | +4.19% (1/1) | +10.01% (1/1) |

### Controlled batches

Each row averages eight fits. Fixed64 and FixedAxes send 64 and 256 mazes. Floor128 sends 128 at L = 640. The two savings columns use Direct256 as the reference.

| Batch | Direct quota | Floor quota | 64 ms | Floor ms | 256 ms | vs Direct | Repeat vs Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q127-511 | 64 | 64 | 6.994 | 7.050 | 7.485 | -0.74% | +0.05% |
| Q127-512a | 64 | 128 | 7.062 | 6.742 | 7.295 | +4.59% | +3.41% |
| Q127-512b | 64 | 128 | 7.099 | 6.877 | 7.390 | +2.76% | +5.22% |
| Q127-512c | 64 | 128 | 6.887 | 6.691 | 7.343 | +3.86% | +3.40% |
| Q127-512d | 64 | 128 | 6.917 | 6.659 | 7.410 | +3.73% | +3.30% |
| Q127-512e | 64 | 128 | 7.308 | 7.078 | 7.537 | +3.33% | +3.44% |
| Q127-512f | 64 | 128 | 6.966 | 6.699 | 7.370 | +3.47% | +4.54% |
| Q127-512g | 64 | 128 | 7.077 | 6.730 | 7.470 | +4.38% | +4.32% |
| Q127-512h | 64 | 128 | 7.048 | 6.778 | 7.434 | +3.74% | +4.84% |
| Q127-513 | 64 | 128 | 7.040 | 6.738 | 7.430 | +3.11% | +3.48% |
| Q128-511 | 128 | 128 | 6.929 | 6.654 | 7.297 | +0.39% | -0.61% |
| Q128-512a | 128 | 128 | 6.878 | 6.618 | 7.412 | +0.46% | +0.46% |
| Q128-512b | 128 | 128 | 6.992 | 6.714 | 7.375 | +0.91% | -0.73% |
| Q128-512c | 128 | 128 | 6.984 | 6.675 | 7.448 | +1.28% | -1.37% |
| Q128-512d | 128 | 128 | 7.075 | 6.718 | 7.669 | +1.86% | +0.16% |
| Q128-512e | 128 | 128 | 7.063 | 6.837 | 7.322 | +0.95% | +0.56% |
| Q128-512f | 128 | 128 | 7.018 | 6.784 | 7.381 | -0.47% | -0.67% |
| Q128-512g | 128 | 128 | 6.966 | 6.738 | 7.582 | +0.62% | +0.18% |
| Q128-512h | 128 | 128 | 7.059 | 6.774 | 7.476 | +1.03% | -0.96% |
| Q128-513 | 128 | 128 | 7.042 | 6.774 | 7.445 | +0.40% | +0.25% |

### Host completion at L = 640

Mean of pair medians in ms, from the caller start. CPU last counts individual calls. Host return includes overhead and synchronization.

| Q | Measurement | Rule | CPU | Metal | Return | CPU last |
|---:|---|---|---:|---:|---:|---:|
| 127 | original | floor128 | 6.328 | 4.673 | 6.782 | 763/768 |
| 127 | original | direct256 | 6.589 | 2.777 | 7.045 | 768/768 |
| 127 | original | fixed64 | 6.589 | 2.794 | 7.046 | 768/768 |
| 127 | original | flex8 | 6.613 | 2.780 | 7.069 | 768/768 |
| 127 | original | fixedaxes | 5.536 | 6.935 | 7.406 | 19/768 |
| 127 | repeat | floorrepeat | 6.298 | 4.666 | 6.755 | 764/768 |
| 127 | repeat | directrepeat | 6.590 | 2.798 | 7.042 | 768/768 |
| 127 | repeat | fixed64repeat | 6.584 | 2.788 | 7.036 | 768/768 |
| 127 | repeat | flexrepeat | 6.579 | 2.767 | 7.034 | 768/768 |
| 127 | repeat | fixedrepeat | 5.520 | 6.899 | 7.371 | 21/768 |
| 128 | original | floor128 | 6.282 | 2.857 | 6.732 | 768/768 |
| 128 | original | direct256 | 6.333 | 2.862 | 6.789 | 768/768 |
| 128 | original | fixed64 | 6.549 | 2.866 | 7.004 | 768/768 |
| 128 | original | flex8 | 6.323 | 2.868 | 6.783 | 767/768 |
| 128 | original | fixedaxes | 5.508 | 6.989 | 7.458 | 13/768 |
| 128 | repeat | floorrepeat | 6.316 | 2.863 | 6.775 | 766/768 |
| 128 | repeat | directrepeat | 6.293 | 2.896 | 6.755 | 768/768 |
| 128 | repeat | fixed64repeat | 6.532 | 2.883 | 6.990 | 768/768 |
| 128 | repeat | flexrepeat | 6.292 | 2.864 | 6.748 | 768/768 |
| 128 | repeat | fixedrepeat | 5.523 | 6.978 | 7.447 | 14/768 |

### Repeat spreads above 10%

Count a spread when the larger median exceeds 1.1 times the smaller. Both calls use identical routing.

| Group | Pairs | flex8 | fixedaxes | direct256 | fixed64 | floor128 |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 0 | 0 | 1 | 0 | 0 |
| Crossover | 128 | 0 | 1 | 0 | 0 | 0 |
| Transfer | 64 | 0 | 0 | 0 | 0 | 0 |
| Boundary | 160 | 0 | 1 | 0 | 0 | 1 |
| Q 127, L 640 | 64 | 0 | 1 | 0 | 0 | 0 |
| Q 128, L 640 | 64 | 0 | 0 | 0 | 0 | 1 |
| All | 448 | 0 | 2 | 1 | 0 | 1 |

### Misses

All pairs where either candidate misses on original or matched repeat. An asterisk marks a miss. Same means both ordered lists match the faster control in that measurement. Spread compares candidate medians.

| Batch | Fit | Rule | Original ms | Faster control ms | Same | Repeat ms | Faster repeat ms | Same | Spread >10% |
|---|---:|---|---:|---|---|---:|---|---|---|
| Half forks | 110203 | floor128 | 10.029 | flex8 9.624 | no | 10.079 * | flexrepeat 8.919 | no | no |
| Half forks | 110203 | direct256 | 9.731 | flex8 9.624 | no | 9.822 * | flexrepeat 8.919 | no | no |
| Half forks | 110205 | floor128 | 10.195 | flex8 9.313 | no | 9.993 * | flexrepeat 9.011 | no | no |
| Half forks | 110205 | direct256 | 10.080 | flex8 9.313 | no | 10.310 * | flexrepeat 9.011 | no | no |
| Q127-512b | 110206 | direct256 | 7.960 | fixedaxes 7.374 | no | 8.619 * | fixedrepeat 7.290 | no | no |
| Q127-512e | 110206 | floor128 | 8.151 * | fixedaxes 7.215 | no | 7.495 | fixedrepeat 7.219 | no | no |
| S639-11 | 110207 | floor128 | 8.185 * | fixedaxes 7.368 | no | 7.974 | fixedrepeat 7.620 | no | no |
| S639-11 | 110207 | direct256 | 8.388 * | fixedaxes 7.368 | no | 7.941 | fixedrepeat 7.620 | no | no |
| S704 | 110201 | floor128 | 7.972 | fixedaxes 7.364 | yes | 8.255 * | fixedrepeat 7.284 | yes | no |
| S704-14 | 110201 | floor128 | 8.396 * | fixedaxes 7.425 | yes | 7.647 | fixedrepeat 7.839 | yes | no |
| S767-16 | 110201 | floor128 | 9.870 * | flex8 8.696 | no | 9.698 * | flexrepeat 8.365 | no | no |
| S767-16 | 110201 | direct256 | 9.526 | flex8 8.696 | no | 9.767 * | flexrepeat 8.365 | no | no |
| S767-16 | 110202 | floor128 | 8.787 | flex8 8.394 | no | 9.266 * | flexrepeat 8.183 | no | no |
| S767-16 | 110203 | floor128 | 9.440 * | flex8 8.159 | no | 9.608 * | flexrepeat 7.743 | no | no |
| S767-16 | 110203 | direct256 | 9.347 * | flex8 8.159 | no | 9.269 * | flexrepeat 7.743 | no | no |
| S767-16 | 110204 | floor128 | 9.800 * | flex8 8.756 | no | 9.982 * | flexrepeat 8.662 | no | no |
| S767-16 | 110204 | direct256 | 9.946 * | flex8 8.756 | no | 10.118 * | flexrepeat 8.662 | no | no |
| S767-16 | 110205 | floor128 | 9.777 * | flex8 8.477 | no | 9.929 * | flexrepeat 8.048 | no | no |
| S767-16 | 110205 | direct256 | 9.764 * | flex8 8.477 | no | 9.661 * | flexrepeat 8.048 | no | no |
| S767-16 | 110206 | floor128 | 9.180 * | flex8 7.777 | no | 9.407 * | flexrepeat 7.637 | no | no |
| S767-16 | 110206 | direct256 | 9.478 * | flex8 7.777 | no | 9.261 * | flexrepeat 7.637 | no | no |
| S767-16 | 110208 | floor128 | 10.229 * | flex8 8.426 | no | 10.017 * | flexrepeat 8.145 | no | no |
| S767-16 | 110208 | direct256 | 9.945 * | flex8 8.426 | no | 9.919 * | flexrepeat 8.145 | no | no |

## Second session

Load gate passed yes. Median load 5.24. Above 32 on 0/448 starts. Longest interval 3.214 s. Largest clock difference 0.000627 s. Clean session yes.


### Original calls

Coverage counts pairs within 10% of the faster Flex8 or FixedAxes call in this measurement. Both candidate columns use the same reference.

| Group | Pairs | Changed | Floor ms | Direct ms | Flex ms | Axes ms | Floor coverage | Direct coverage | vs Direct | vs 64 | vs 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 0 | 7.792 | 7.835 | 8.239 | 8.061 | 96 | 96 | +0.55% (10/12) | +6.09% (11/12) | +3.34% (5/12) |
| Crossover | 128 | 0 | 6.481 | 6.489 | 6.516 | 7.480 | 128 | 128 | +0.13% (7/16) | +2.49% (16/16) | +13.36% (14/16) |
| Transfer | 64 | 0 | 9.815 | 9.824 | 10.118 | 10.026 | 58 | 57 | +0.09% (2/8) | +6.04% (7/8) | +2.10% (3/8) |
| Boundary | 160 | 72 | 6.539 | 6.647 | 6.646 | 7.436 | 160 | 160 | +1.62% (14/20) | +3.23% (20/20) | +12.06% (20/20) |
| Changed, unconditioned | 0 | — | — | — | — | — | — | — | — | — | — |
| Same, unconditioned | 224 | 0 | 7.043 | 7.066 | 7.254 | 7.729 | 224 | 224 | +0.33% (17/28) | +4.23% (27/28) | +8.88% (19/28) |
| Q 127, L 639 | 8 | 0 | 6.755 | 6.774 | 6.757 | 7.390 | 8 | 8 | +0.27% (1/1) | +0.16% (1/1) | +8.58% (1/1) |
| Q 127, L 640 | 64 | 64 | 6.506 | 6.751 | 6.745 | 7.379 | 64 | 64 | +3.62% (8/8) | +3.50% (8/8) | +11.82% (8/8) |
| Q 127, L 641 | 8 | 8 | 6.507 | 6.773 | 6.720 | 7.461 | 8 | 8 | +3.92% (1/1) | +3.75% (1/1) | +12.78% (1/1) |
| Q 128, L 639 | 8 | 0 | 6.535 | 6.543 | 6.536 | 7.407 | 8 | 8 | +0.12% (1/1) | +3.09% (1/1) | +11.77% (1/1) |
| Q 128, L 640 | 64 | 0 | 6.556 | 6.549 | 6.561 | 7.510 | 64 | 64 | -0.11% (3/8) | +3.34% (8/8) | +12.70% (8/8) |
| Q 128, L 641 | 8 | 0 | 6.489 | 6.458 | 6.466 | 7.348 | 8 | 8 | -0.47% (0/1) | +2.89% (1/1) | +11.69% (1/1) |

### Repeat calls

Coverage counts pairs within 10% of the faster Flex8 or FixedAxes call in this measurement. Both candidate columns use the same reference.

| Group | Pairs | Changed | Floor ms | Direct ms | Flex ms | Axes ms | Floor coverage | Direct coverage | vs Direct | vs 64 | vs 256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 0 | 7.807 | 7.816 | 8.140 | 8.120 | 96 | 96 | +0.12% (7/12) | +6.03% (11/12) | +3.86% (9/12) |
| Crossover | 128 | 0 | 6.484 | 6.487 | 6.464 | 7.495 | 128 | 128 | +0.04% (11/16) | +2.33% (13/16) | +13.49% (11/16) |
| Transfer | 64 | 0 | 9.776 | 9.795 | 10.001 | 10.086 | 58 | 59 | +0.19% (5/8) | +6.91% (7/8) | +3.07% (5/8) |
| Boundary | 160 | 72 | 6.548 | 6.661 | 6.630 | 7.448 | 160 | 159 | +1.69% (16/20) | +3.27% (19/20) | +12.08% (20/20) |
| Changed, unconditioned | 0 | — | — | — | — | — | — | — | — | — | — |
| Same, unconditioned | 224 | 0 | 7.051 | 7.056 | 7.182 | 7.763 | 224 | 224 | +0.08% (18/28) | +4.12% (24/28) | +9.17% (20/28) |
| Q 127, L 639 | 8 | 0 | 6.758 | 6.771 | 6.747 | 7.393 | 8 | 8 | +0.19% (1/1) | -0.28% (0/1) | +8.59% (1/1) |
| Q 127, L 640 | 64 | 64 | 6.520 | 6.755 | 6.727 | 7.393 | 64 | 64 | +3.48% (8/8) | +3.43% (8/8) | +11.81% (8/8) |
| Q 127, L 641 | 8 | 8 | 6.517 | 6.767 | 6.743 | 7.464 | 8 | 8 | +3.70% (1/1) | +3.79% (1/1) | +12.69% (1/1) |
| Q 128, L 639 | 8 | 0 | 6.522 | 6.519 | 6.552 | 7.454 | 8 | 8 | -0.04% (0/1) | +3.46% (1/1) | +12.51% (1/1) |
| Q 128, L 640 | 64 | 0 | 6.568 | 6.582 | 6.533 | 7.519 | 64 | 63 | +0.21% (5/8) | +3.35% (8/8) | +12.65% (8/8) |
| Q 128, L 641 | 8 | 0 | 6.457 | 6.464 | 6.464 | 7.343 | 8 | 8 | +0.11% (1/1) | +4.05% (1/1) | +12.06% (1/1) |

### Controlled batches

Each row averages eight fits. Fixed64 and FixedAxes send 64 and 256 mazes. Floor128 sends 128 at L = 640. The two savings columns use Direct256 as the reference.

| Batch | Direct quota | Floor quota | 64 ms | Floor ms | 256 ms | vs Direct | Repeat vs Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| Q127-511 | 64 | 64 | 6.766 | 6.755 | 7.390 | +0.27% | +0.19% |
| Q127-512a | 64 | 128 | 6.756 | 6.532 | 7.483 | +3.27% | +3.30% |
| Q127-512b | 64 | 128 | 6.667 | 6.448 | 7.342 | +3.41% | +3.49% |
| Q127-512c | 64 | 128 | 6.755 | 6.496 | 7.482 | +3.96% | +3.85% |
| Q127-512d | 64 | 128 | 6.767 | 6.516 | 7.471 | +3.72% | +3.86% |
| Q127-512e | 64 | 128 | 6.784 | 6.532 | 7.238 | +3.56% | +3.29% |
| Q127-512f | 64 | 128 | 6.679 | 6.450 | 7.348 | +3.42% | +3.30% |
| Q127-512g | 64 | 128 | 6.750 | 6.513 | 7.327 | +3.60% | +2.98% |
| Q127-512h | 64 | 128 | 6.779 | 6.563 | 7.339 | +4.02% | +3.74% |
| Q127-513 | 64 | 128 | 6.761 | 6.507 | 7.461 | +3.92% | +3.70% |
| Q128-511 | 128 | 128 | 6.744 | 6.535 | 7.407 | +0.12% | -0.04% |
| Q128-512a | 128 | 128 | 6.773 | 6.535 | 7.415 | -0.01% | -0.51% |
| Q128-512b | 128 | 128 | 6.761 | 6.528 | 7.479 | -0.21% | +0.31% |
| Q128-512c | 128 | 128 | 6.737 | 6.504 | 7.533 | -0.21% | -0.42% |
| Q128-512d | 128 | 128 | 6.765 | 6.529 | 7.452 | +0.34% | +0.02% |
| Q128-512e | 128 | 128 | 6.733 | 6.497 | 7.572 | +0.40% | +0.71% |
| Q128-512f | 128 | 128 | 6.750 | 6.518 | 7.400 | -0.04% | -0.08% |
| Q128-512g | 128 | 128 | 6.989 | 6.808 | 7.624 | -1.33% | +1.51% |
| Q128-512h | 128 | 128 | 6.751 | 6.529 | 7.604 | +0.20% | +0.04% |
| Q128-513 | 128 | 128 | 6.682 | 6.489 | 7.348 | -0.47% | +0.11% |

### Host completion at L = 640

Mean of pair medians in ms, from the caller start. CPU last counts individual calls. Host return includes overhead and synchronization.

| Q | Measurement | Rule | CPU | Metal | Return | CPU last |
|---:|---|---|---:|---:|---:|---:|
| 127 | original | floor128 | 6.059 | 4.677 | 6.506 | 761/768 |
| 127 | original | direct256 | 6.305 | 2.913 | 6.751 | 768/768 |
| 127 | original | fixed64 | 6.297 | 2.899 | 6.742 | 768/768 |
| 127 | original | flex8 | 6.302 | 2.907 | 6.745 | 768/768 |
| 127 | original | fixedaxes | 5.324 | 6.914 | 7.379 | 4/768 |
| 127 | repeat | floorrepeat | 6.069 | 4.685 | 6.520 | 762/768 |
| 127 | repeat | directrepeat | 6.307 | 2.900 | 6.755 | 768/768 |
| 127 | repeat | fixed64repeat | 6.304 | 2.906 | 6.751 | 768/768 |
| 127 | repeat | flexrepeat | 6.287 | 2.896 | 6.727 | 768/768 |
| 127 | repeat | fixedrepeat | 5.328 | 6.929 | 7.393 | 2/768 |
| 128 | original | floor128 | 6.103 | 2.919 | 6.556 | 768/768 |
| 128 | original | direct256 | 6.096 | 2.928 | 6.549 | 768/768 |
| 128 | original | fixed64 | 6.331 | 2.870 | 6.782 | 768/768 |
| 128 | original | flex8 | 6.109 | 2.927 | 6.561 | 768/768 |
| 128 | original | fixedaxes | 5.359 | 7.032 | 7.510 | 10/768 |
| 128 | repeat | floorrepeat | 6.116 | 2.910 | 6.568 | 768/768 |
| 128 | repeat | directrepeat | 6.129 | 2.940 | 6.582 | 768/768 |
| 128 | repeat | fixed64repeat | 6.343 | 2.870 | 6.796 | 768/768 |
| 128 | repeat | flexrepeat | 6.081 | 2.910 | 6.533 | 768/768 |
| 128 | repeat | fixedrepeat | 5.367 | 7.050 | 7.519 | 8/768 |

### Repeat spreads above 10%

Count a spread when the larger median exceeds 1.1 times the smaller. Both calls use identical routing.

| Group | Pairs | flex8 | fixedaxes | direct256 | fixed64 | floor128 |
|---|---:|---:|---:|---:|---:|---:|
| Natural | 96 | 0 | 0 | 0 | 0 | 0 |
| Crossover | 128 | 0 | 0 | 0 | 0 | 0 |
| Transfer | 64 | 0 | 0 | 0 | 0 | 0 |
| Boundary | 160 | 0 | 0 | 1 | 0 | 0 |
| Q 127, L 640 | 64 | 0 | 0 | 0 | 0 | 0 |
| Q 128, L 640 | 64 | 0 | 0 | 1 | 0 | 0 |
| All | 448 | 0 | 0 | 1 | 0 | 0 |

### Misses

All pairs where either candidate misses on original or matched repeat. An asterisk marks a miss. Same means both ordered lists match the faster control in that measurement. Spread compares candidate medians.

| Batch | Fit | Rule | Original ms | Faster control ms | Same | Repeat ms | Faster repeat ms | Same | Spread >10% |
|---|---:|---|---:|---|---|---:|---|---|---|
| Edge 256 | 110205 | direct256 | 12.111 * | fixedaxes 10.835 | yes | 11.027 | fixedrepeat 10.700 | yes | no |
| Half forks | 110201 | floor128 | 10.046 * | flex8 8.792 | no | 9.999 * | flexrepeat 8.820 | no | no |
| Half forks | 110201 | direct256 | 9.969 * | flex8 8.792 | no | 10.077 * | flexrepeat 8.820 | no | no |
| Half forks | 110202 | floor128 | 9.848 * | flex8 8.807 | no | 9.639 | flexrepeat 8.764 | no | no |
| Half forks | 110202 | direct256 | 9.762 * | flex8 8.807 | no | 9.567 | flexrepeat 8.764 | no | no |
| Half forks | 110203 | floor128 | 9.723 * | flex8 8.624 | no | 9.885 * | flexrepeat 8.612 | no | no |
| Half forks | 110203 | direct256 | 9.888 * | flex8 8.624 | no | 9.724 * | flexrepeat 8.612 | no | no |
| Half forks | 110205 | floor128 | 10.136 | flex8 9.440 | no | 10.297 * | flexrepeat 9.261 | no | no |
| Half forks | 110206 | floor128 | 9.634 * | flex8 8.347 | no | 9.708 * | flexrepeat 8.298 | no | no |
| Half forks | 110206 | direct256 | 9.694 * | flex8 8.347 | no | 9.770 * | flexrepeat 8.298 | no | no |
| Half forks | 110207 | floor128 | 9.711 * | flex8 8.745 | no | 9.805 * | flexrepeat 8.386 | no | no |
| Half forks | 110207 | direct256 | 9.734 * | flex8 8.745 | no | 9.819 * | flexrepeat 8.386 | no | no |
| Half forks | 110208 | floor128 | 10.341 * | flex8 9.057 | no | 10.180 * | flexrepeat 8.937 | no | no |
| Half forks | 110208 | direct256 | 10.293 * | flex8 9.057 | no | 10.255 * | flexrepeat 8.937 | no | no |
| Q128-512g | 110202 | direct256 | 7.745 | fixedaxes 8.282 | no | 9.398 * | fixedrepeat 8.322 | no | yes |
