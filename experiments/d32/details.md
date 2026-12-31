# D3.2 · All paired comparisons

[Findings](README.md) · [Interactive results](results.html) · [Summary JSON](summary.json) · [Test plan](protocol.md)

## Every batch

Caller time in milliseconds, mean ± sample standard deviation across eight fits sharing the same layouts. Each fit contributes the median of ten calls. Q counts small grids with a score ≤5 and L counts those with a score ≤15. GPU F / S / G lists the GPU quotas for Flex8, StepAxes and Guard8. Step8 uses the StepAxes quota. Both fixed controls send 256. Moved S / F counts the GPU positions changed by Axes for StepAxes and FixedAxes respectively.

| Session | Batch | Q | L | GPU F / S / G | Moved S / F | Flex8 | FixedAxes | Fixed256 | StepAxes | Step8 | Guard8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 256 | 128 / 128 / 128 | 0 / 0 | 6.86 ± 2.32 | 8.04 ± 0.98 | 7.98 ± 1.08 | 6.40 ± 2.14 | 6.42 ± 2.03 | 6.52 ± 2.35 |
| First | S512 | 128 | 640 | 128 / 128 / 128 | 0 / 0 | 11.03 ± 2.95 | 10.56 ± 3.38 | 9.94 ± 2.67 | 11.08 ± 3.62 | 10.57 ± 2.91 | 10.39 ± 2.72 |
| First | S704 | 127 | 832 | 64 / 64 / 192 | 0 / 2 | 12.01 ± 3.02 | 10.58 ± 2.56 | 11.04 ± 2.11 | 11.96 ± 2.99 | 11.87 ± 3.35 | 11.08 ± 2.85 |
| First | S768 | 127 | 896 | 64 / 192 / 192 | 20 / 20 | 11.11 ± 1.85 | 10.21 ± 2.00 | 10.49 ± 1.34 | 10.50 ± 1.69 | 10.26 ± 1.49 | 10.50 ± 1.88 |
| First | S831 | 127 | 959 | 64 / 192 / 192 | 0 / 0 | 10.37 ± 1.05 | 10.72 ± 1.03 | 10.24 ± 0.61 | 9.80 ± 0.90 | 9.65 ± 0.95 | 9.72 ± 0.88 |
| First | S832 | 127 | 960 | 64 / 192 / 192 | 11 / 11 | 13.41 ± 4.83 | 11.70 ± 3.49 | 12.56 ± 4.58 | 12.37 ± 4.07 | 12.83 ± 5.26 | 12.17 ± 3.66 |
| First | S864 | 128 | 992 | 128 / 192 / 192 | 0 / 0 | 12.35 ± 3.51 | 11.23 ± 2.88 | 11.34 ± 2.66 | 11.82 ± 3.16 | 11.85 ± 3.34 | 11.80 ± 3.29 |
| First | S895 | 128 | 1023 | 128 / 192 / 192 | 0 / 0 | 11.84 ± 2.40 | 11.20 ± 2.38 | 11.09 ± 2.18 | 11.39 ± 2.27 | 11.46 ± 2.43 | 11.63 ± 2.51 |
| First | S896 | 128 | 1024 | 128 / 256 / 256 | 0 / 0 | 10.64 ± 1.55 | 9.93 ± 1.50 | 9.82 ± 1.61 | 9.79 ± 1.33 | 9.82 ± 1.40 | 9.88 ± 1.65 |
| First | S897 | 127 | 1025 | 64 / 256 / 256 | 6 / 6 | 11.60 ± 1.64 | 10.37 ± 1.64 | 10.56 ± 1.14 | 10.43 ± 1.65 | 10.79 ± 1.32 | 10.22 ± 1.49 |
| First | S960 | 128 | 1088 | 128 / 256 / 256 | 0 / 0 | 11.47 ± 1.20 | 10.73 ± 1.56 | 10.66 ± 1.81 | 10.59 ± 1.47 | 10.54 ± 1.46 | 10.64 ± 1.34 |
| First | S1792 | 128 | 1920 | 128 / 256 / 256 | 0 / 0 | 19.14 ± 3.84 | 18.67 ± 3.98 | 18.15 ± 3.52 | 18.59 ± 3.79 | 18.92 ± 4.03 | 18.13 ± 3.35 |
| Second | S128 | 128 | 256 | 128 / 128 / 128 | 0 / 0 | 6.18 ± 0.70 | 8.40 ± 0.60 | 8.14 ± 0.59 | 6.20 ± 0.58 | 6.06 ± 0.54 | 6.09 ± 0.33 |
| Second | S512 | 128 | 640 | 128 / 128 / 128 | 0 / 0 | 8.09 ± 0.98 | 8.17 ± 0.53 | 8.04 ± 0.58 | 7.97 ± 1.00 | 7.90 ± 0.98 | 7.94 ± 0.97 |
| Second | S704 | 128 | 832 | 128 / 128 / 192 | 0 / 0 | 9.13 ± 1.10 | 8.92 ± 1.03 | 8.80 ± 1.25 | 9.23 ± 1.29 | 9.27 ± 1.00 | 9.13 ± 1.11 |
| Second | S768 | 128 | 896 | 128 / 192 / 192 | 0 / 0 | 9.51 ± 1.40 | 9.02 ± 1.33 | 9.12 ± 2.01 | 9.29 ± 1.43 | 9.14 ± 1.25 | 9.59 ± 1.95 |
| Second | S831 | 127 | 959 | 64 / 192 / 192 | 7 / 7 | 10.44 ± 1.61 | 10.00 ± 1.78 | 10.58 ± 1.36 | 9.99 ± 1.53 | 10.24 ± 1.88 | 9.92 ± 1.37 |
| Second | S832 | 128 | 960 | 128 / 192 / 192 | 0 / 0 | 10.62 ± 2.32 | 9.90 ± 2.35 | 9.58 ± 2.13 | 9.95 ± 2.00 | 10.20 ± 2.40 | 9.90 ± 2.30 |
| Second | S864 | 127 | 992 | 64 / 192 / 192 | 9 / 9 | 10.40 ± 0.76 | 9.60 ± 0.85 | 10.06 ± 0.73 | 9.89 ± 0.87 | 9.87 ± 0.83 | 9.93 ± 0.70 |
| Second | S895 | 127 | 1023 | 64 / 192 / 192 | 10 / 10 | 10.10 ± 1.13 | 9.37 ± 1.14 | 10.04 ± 0.67 | 9.82 ± 1.20 | 9.53 ± 1.12 | 9.50 ± 1.24 |
| Second | S896 | 127 | 1024 | 64 / 256 / 256 | 14 / 14 | 10.79 ± 1.33 | 9.93 ± 1.28 | 10.51 ± 1.11 | 9.88 ± 1.31 | 10.81 ± 1.05 | 9.92 ± 1.11 |
| Second | S897 | 127 | 1025 | 64 / 256 / 256 | 2 / 2 | 10.21 ± 0.85 | 9.38 ± 0.91 | 10.21 ± 0.43 | 9.47 ± 1.05 | 10.67 ± 0.95 | 9.54 ± 0.99 |
| Second | S960 | 128 | 1088 | 128 / 256 / 256 | 0 / 0 | 10.53 ± 1.06 | 9.56 ± 0.88 | 9.63 ± 0.82 | 9.68 ± 0.92 | 9.61 ± 0.87 | 9.64 ± 0.85 |
| Second | S1792 | 127 | 1920 | 64 / 256 / 256 | 24 / 24 | 16.05 ± 2.65 | 15.08 ± 2.22 | 15.11 ± 2.53 | 15.43 ± 3.06 | 14.75 ± 1.94 | 15.44 ± 2.76 |
| First | Q127-895 | 127 | 1023 | 64 / 192 / 192 | 0 / 0 | 12.06 ± 2.37 | 10.92 ± 2.18 | 10.84 ± 2.23 | 11.13 ± 2.02 | 11.41 ± 2.28 | 11.38 ± 2.06 |
| First | Q128-895 | 128 | 1023 | 128 / 192 / 192 | 0 / 0 | 12.34 ± 4.30 | 11.62 ± 3.92 | 12.16 ± 5.57 | 12.18 ± 4.77 | 12.05 ± 4.01 | 12.07 ± 4.24 |
| First | Q127-896 | 127 | 1024 | 64 / 256 / 256 | 8 / 8 | 12.52 ± 3.32 | 11.65 ± 3.48 | 12.00 ± 3.19 | 11.34 ± 3.09 | 12.20 ± 3.52 | 11.67 ± 3.62 |
| First | Q128-896 | 128 | 1024 | 128 / 256 / 256 | 0 / 0 | 13.58 ± 3.38 | 12.32 ± 2.55 | 12.59 ± 3.38 | 12.55 ± 3.06 | 12.50 ± 3.36 | 12.35 ± 2.66 |
| Second | Q127-895 | 127 | 1023 | 64 / 192 / 192 | 8 / 8 | 10.30 ± 1.08 | 9.30 ± 0.82 | 10.39 ± 0.91 | 10.15 ± 1.51 | 10.03 ± 1.21 | 9.71 ± 1.08 |
| Second | Q128-895 | 128 | 1023 | 128 / 192 / 192 | 0 / 0 | 10.42 ± 1.09 | 9.94 ± 0.68 | 10.09 ± 1.07 | 10.22 ± 0.95 | 10.63 ± 0.84 | 10.14 ± 1.18 |
| Second | Q127-896 | 127 | 1024 | 64 / 256 / 256 | 14 / 14 | 10.50 ± 1.36 | 9.52 ± 1.21 | 10.21 ± 0.89 | 9.60 ± 1.56 | 10.32 ± 0.91 | 9.44 ± 1.29 |
| Second | Q128-896 | 128 | 1024 | 128 / 256 / 256 | 0 / 0 | 9.81 ± 1.07 | 9.28 ± 1.07 | 9.13 ± 0.97 | 9.10 ± 1.20 | 9.22 ± 1.01 | 9.00 ± 0.90 |
| First | Pure slalom | 0 | 2048 | 0 / 256 / 256 | 0 / 0 | 19.70 ± 2.99 | 17.88 ± 3.19 | 17.95 ± 3.65 | 17.96 ± 3.44 | 18.01 ± 3.47 | 18.11 ± 3.39 |
| First | Half forks | 0 | 1024 | 0 / 256 / 0 | 0 / 0 | 12.08 ± 2.47 | 11.28 ± 2.62 | 11.40 ± 2.51 | 11.10 ± 2.14 | 10.99 ± 1.78 | 12.18 ± 2.85 |
| First | Low 64 | 64 | 1792 | 64 / 256 / 256 | 0 / 0 | 16.32 ± 2.15 | 15.69 ± 2.14 | 15.03 ± 1.46 | 15.11 ± 1.68 | 15.11 ± 1.81 | 15.48 ± 2.04 |
| First | Low 192 | 190 | 576 | 128 / 128 / 128 | 0 / 0 | 9.24 ± 3.09 | 9.29 ± 2.48 | 9.28 ± 2.58 | 9.40 ± 3.77 | 9.16 ± 3.10 | 8.92 ± 2.49 |
| First | Edge 255 | 254 | 1791 | 192 / 256 / 256 | 0 / 0 | 17.67 ± 4.35 | 17.20 ± 4.27 | 17.12 ± 4.32 | 17.34 ± 4.38 | 17.50 ± 5.26 | 17.95 ± 4.69 |
| First | Edge 256 | 256 | 1792 | 256 / 256 / 256 | 0 / 0 | 15.01 ± 1.63 | 14.84 ± 1.24 | 14.84 ± 1.48 | 14.76 ± 1.20 | 14.78 ± 1.28 | 14.71 ± 1.32 |
| First | Islands 448 | 447 | 1248 | 384 / 384 / 384 | 0 / 0 | 11.82 ± 2.65 | 12.64 ± 3.32 | 12.76 ± 4.08 | 11.53 ± 2.92 | 11.62 ± 2.61 | 11.48 ± 2.08 |
| First | Balanced | 1019 | 1536 | 512 / 512 / 512 | 0 / 0 | 12.14 ± 3.07 | 13.58 ± 4.50 | 13.07 ± 3.58 | 11.95 ± 3.29 | 12.25 ± 3.82 | 12.00 ± 3.48 |
| Second | Pure slalom | 0 | 2048 | 0 / 256 / 256 | 0 / 0 | 16.64 ± 2.37 | 15.09 ± 1.89 | 15.39 ± 2.20 | 15.54 ± 2.35 | 15.15 ± 1.85 | 15.28 ± 1.96 |
| Second | Half forks | 0 | 1024 | 0 / 256 / 0 | 0 / 0 | 12.24 ± 2.14 | 11.24 ± 1.26 | 11.31 ± 1.17 | 11.47 ± 1.44 | 11.30 ± 0.94 | 12.07 ± 1.67 |
| Second | Low 64 | 64 | 1792 | 64 / 256 / 256 | 0 / 0 | 15.22 ± 0.96 | 13.93 ± 1.38 | 13.98 ± 1.37 | 13.90 ± 1.46 | 13.83 ± 1.25 | 14.07 ± 1.45 |
| Second | Low 192 | 190 | 576 | 128 / 128 / 128 | 0 / 4 | 7.35 ± 0.74 | 7.95 ± 0.52 | 7.99 ± 0.42 | 7.32 ± 0.74 | 7.42 ± 0.89 | 7.23 ± 0.65 |
| Second | Edge 255 | 255 | 1791 | 192 / 256 / 256 | 0 / 0 | 13.93 ± 0.96 | 14.05 ± 1.11 | 13.98 ± 1.06 | 14.00 ± 1.34 | 13.91 ± 1.06 | 14.10 ± 1.11 |
| Second | Edge 256 | 255 | 1792 | 192 / 256 / 256 | 0 / 0 | 14.03 ± 1.59 | 14.15 ± 1.73 | 14.02 ± 1.66 | 14.05 ± 1.81 | 14.02 ± 1.53 | 14.02 ± 1.79 |
| Second | Islands 448 | 448 | 1248 | 448 / 448 / 448 | 0 / 0 | 9.24 ± 0.78 | 9.82 ± 0.85 | 9.92 ± 0.90 | 9.22 ± 0.91 | 9.35 ± 0.96 | 9.35 ± 0.79 |
| Second | Balanced | 1021 | 1536 | 512 / 512 / 512 | 0 / 0 | 9.03 ± 0.91 | 9.82 ± 0.98 | 9.76 ± 0.85 | 8.93 ± 0.90 | 9.04 ± 0.78 | 8.96 ± 0.87 |

## Isolating ordering

Compare StepAxes with Step8 and FixedAxes with Fixed256. The GPU members and CPU order stay identical within each pair. A changed batch has at least one selected case in a different position. Stable columns use the original tie order. Saved and wins use caller time. Device-only times are in the last two columns. Each batch appears once per session with eight fits.

| Group | Session | Axes rule | Order | Batches | Stable ms | Axes ms | Saved | Wins | Stable GPU ms | Axes GPU ms |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | StepAxes | all | 12 | 11.249 | 11.227 | +0.19% | 45/96 | 4.611 | 4.354 |
| Main | First | StepAxes | changed | 3 | 11.294 | 11.101 | +1.72% | 11/24 | 6.206 | 5.250 |
| Main | First | StepAxes | same | 9 | 11.234 | 11.270 | -0.32% | 34/72 | 4.080 | 4.056 |
| Main | First | FixedAxes | all | 12 | 11.157 | 11.161 | -0.04% | 48/96 | 6.236 | 5.592 |
| Main | First | FixedAxes | changed | 4 | 11.162 | 10.714 | +4.01% | 23/32 | 7.213 | 5.323 |
| Main | First | FixedAxes | same | 8 | 11.154 | 11.385 | -2.07% | 25/64 | 5.747 | 5.727 |
| Main | Second | StepAxes | all | 12 | 9.837 | 9.733 | +1.05% | 49/96 | 4.999 | 4.499 |
| Main | Second | StepAxes | changed | 6 | 10.977 | 10.746 | +2.10% | 27/48 | 6.554 | 5.583 |
| Main | Second | StepAxes | same | 6 | 8.697 | 8.721 | -0.27% | 22/48 | 3.444 | 3.414 |
| Main | Second | FixedAxes | all | 12 | 9.984 | 9.778 | +2.06% | 52/96 | 6.454 | 5.705 |
| Main | Second | FixedAxes | changed | 6 | 11.083 | 10.561 | +4.71% | 33/48 | 7.406 | 5.768 |
| Main | Second | FixedAxes | same | 6 | 8.885 | 8.995 | -1.24% | 19/48 | 5.502 | 5.642 |
| Main | Both | StepAxes | all | 24 | 10.543 | 10.480 | +0.59% | 94/192 | 4.805 | 4.427 |
| Main | Both | StepAxes | changed | 9 | 11.083 | 10.864 | +1.97% | 38/72 | 6.438 | 5.472 |
| Main | Both | StepAxes | same | 15 | 10.219 | 10.250 | -0.30% | 56/120 | 3.825 | 3.799 |
| Main | Both | FixedAxes | all | 24 | 10.570 | 10.470 | +0.95% | 100/192 | 6.345 | 5.649 |
| Main | Both | FixedAxes | changed | 10 | 11.115 | 10.622 | +4.43% | 56/80 | 7.329 | 5.590 |
| Main | Both | FixedAxes | same | 14 | 10.182 | 10.361 | -1.76% | 44/112 | 5.642 | 5.691 |
| Boundary | First | StepAxes | all | 4 | 12.043 | 11.802 | +2.01% | 22/32 | 5.853 | 5.345 |
| Boundary | First | StepAxes | changed | 1 | 12.202 | 11.340 | +7.07% | 7/8 | 7.411 | 5.321 |
| Boundary | First | StepAxes | same | 3 | 11.990 | 11.955 | +0.29% | 15/24 | 5.334 | 5.354 |
| Boundary | First | FixedAxes | all | 4 | 11.898 | 11.629 | +2.26% | 16/32 | 5.950 | 5.415 |
| Boundary | First | FixedAxes | changed | 1 | 12.005 | 11.653 | +2.93% | 7/8 | 7.377 | 5.378 |
| Boundary | First | FixedAxes | same | 3 | 11.863 | 11.621 | +2.04% | 9/24 | 5.475 | 5.427 |
| Boundary | Second | StepAxes | all | 4 | 10.051 | 9.768 | +2.82% | 22/32 | 6.043 | 5.510 |
| Boundary | Second | StepAxes | changed | 2 | 10.174 | 9.877 | +2.92% | 10/16 | 6.419 | 5.554 |
| Boundary | Second | StepAxes | same | 2 | 9.928 | 9.660 | +2.70% | 12/16 | 5.667 | 5.466 |
| Boundary | Second | FixedAxes | all | 4 | 9.953 | 9.510 | +4.45% | 21/32 | 6.481 | 5.648 |
| Boundary | Second | FixedAxes | changed | 2 | 10.297 | 9.414 | +8.57% | 13/16 | 7.409 | 5.602 |
| Boundary | Second | FixedAxes | same | 2 | 9.609 | 9.606 | +0.03% | 8/16 | 5.552 | 5.695 |
| Boundary | Both | StepAxes | all | 8 | 11.047 | 10.785 | +2.37% | 44/64 | 5.948 | 5.428 |
| Boundary | Both | StepAxes | changed | 3 | 10.850 | 10.364 | +4.48% | 17/24 | 6.750 | 5.476 |
| Boundary | Both | StepAxes | same | 5 | 11.165 | 11.037 | +1.15% | 27/40 | 5.467 | 5.399 |
| Boundary | Both | FixedAxes | all | 8 | 10.926 | 10.570 | +3.26% | 37/64 | 6.216 | 5.532 |
| Boundary | Both | FixedAxes | changed | 3 | 10.866 | 10.161 | +6.49% | 20/24 | 7.399 | 5.527 |
| Boundary | Both | FixedAxes | same | 5 | 10.962 | 10.815 | +1.34% | 17/40 | 5.506 | 5.534 |
| Transfer | First | StepAxes | all | 8 | 13.677 | 13.643 | +0.25% | 36/64 | 5.311 | 5.318 |
| Transfer | First | StepAxes | same | 8 | 13.677 | 13.643 | +0.25% | 36/64 | 5.311 | 5.318 |
| Transfer | First | FixedAxes | all | 8 | 13.930 | 14.050 | -0.86% | 26/64 | 5.337 | 5.344 |
| Transfer | First | FixedAxes | same | 8 | 13.930 | 14.050 | -0.86% | 26/64 | 5.337 | 5.344 |
| Transfer | Second | StepAxes | all | 8 | 11.753 | 11.801 | -0.41% | 32/64 | 5.732 | 5.670 |
| Transfer | Second | StepAxes | same | 8 | 11.753 | 11.801 | -0.41% | 32/64 | 5.732 | 5.670 |
| Transfer | Second | FixedAxes | all | 8 | 12.043 | 12.006 | +0.31% | 36/64 | 5.606 | 5.540 |
| Transfer | Second | FixedAxes | changed | 1 | 7.994 | 7.952 | +0.52% | 5/8 | 5.699 | 5.456 |
| Transfer | Second | FixedAxes | same | 7 | 12.621 | 12.585 | +0.29% | 31/56 | 5.593 | 5.552 |
| Transfer | Both | StepAxes | all | 16 | 12.715 | 12.722 | -0.06% | 68/128 | 5.521 | 5.494 |
| Transfer | Both | StepAxes | same | 16 | 12.715 | 12.722 | -0.06% | 68/128 | 5.521 | 5.494 |
| Transfer | Both | FixedAxes | all | 16 | 12.987 | 13.028 | -0.32% | 62/128 | 5.472 | 5.442 |
| Transfer | Both | FixedAxes | changed | 1 | 7.994 | 7.952 | +0.52% | 5/8 | 5.699 | 5.456 |
| Transfer | Both | FixedAxes | same | 15 | 13.320 | 13.367 | -0.35% | 57/120 | 5.457 | 5.441 |

## Control variation

Compare each independent repeat with its own original control. Mean change is relative to the original mean. Absolute gaps and threshold counts compare each repeat with its paired original. The verdict uses only the originals.

| Group | Session | Control | Mean change | Median absolute | >10% slower | >10% faster | Max absolute |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | Flex8 | -0.19% | 3.21% | 4 | 4 | 14.55% |
| Main | First | FixedAxes | -1.38% | 2.58% | 1 | 8 | 19.19% |
| Main | Second | Flex8 | -0.29% | 2.56% | 1 | 4 | 15.66% |
| Main | Second | FixedAxes | -0.88% | 3.10% | 2 | 5 | 16.09% |
| Boundary | First | Flex8 | +1.14% | 3.40% | 3 | 2 | 23.87% |
| Boundary | First | FixedAxes | -0.51% | 2.29% | 0 | 2 | 11.49% |
| Boundary | Second | Flex8 | +0.44% | 2.20% | 1 | 0 | 11.20% |
| Boundary | Second | FixedAxes | -0.49% | 3.69% | 1 | 3 | 20.88% |
| Transfer | First | Flex8 | +0.11% | 2.54% | 3 | 3 | 24.14% |
| Transfer | First | FixedAxes | -1.48% | 2.13% | 0 | 4 | 12.91% |
| Transfer | Second | Flex8 | +0.30% | 1.72% | 1 | 0 | 14.44% |
| Transfer | Second | FixedAxes | -0.10% | 2.18% | 1 | 0 | 10.88% |

## Reference comparisons

Main has 192 pairs, boundary has 64 and transfer has 128. The faster control and faster repeat use the lower median for that individual pair. Positive savings mean less time for the candidate. Worst is the largest relative difference in caller time, positive for slower. Wins are strict and both 10% thresholds include equality.

| Group | Rule | Reference | Rule ms | Ref ms | Saved | Wins | Saved ≥10% | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | StepAxes | Faster control | 10.480 | 10.260 | -2.14% | 73 | 5 | 171 | +22.38% |
| Main | StepAxes | Faster repeat | 10.480 | 10.164 | -3.11% | 65 | 0 | 174 | +27.18% |
| Main | StepAxes | Flex8 | 10.480 | 10.996 | +4.69% | 156 | 28 | 190 | +12.58% |
| Main | StepAxes | FixedAxes | 10.480 | 10.470 | -0.10% | 83 | 21 | 171 | +22.38% |
| Main | StepAxes | Fixed256 | 10.480 | 10.570 | +0.85% | 95 | 26 | 176 | +34.89% |
| Main | StepAxes | CPU8 | 10.480 | 13.125 | +20.15% | 192 | 185 | 192 | -0.60% |
| Main | StepAxes | Metal | 10.480 | 57.260 | +81.70% | 192 | 192 | 192 | -64.27% |
| Main | StepAxes | Step8 | 10.480 | 10.543 | +0.59% | 94 | 13 | 184 | +20.78% |
| Main | StepAxes | Guard8 | 10.480 | 10.384 | -0.93% | 84 | 4 | 183 | +18.03% |
| Main | Step8 | Faster control | 10.543 | 10.260 | -2.75% | 74 | 5 | 168 | +38.15% |
| Main | Step8 | Faster repeat | 10.543 | 10.164 | -3.73% | 60 | 1 | 162 | +32.72% |
| Main | Step8 | Flex8 | 10.543 | 10.996 | +4.12% | 152 | 23 | 189 | +29.10% |
| Main | Step8 | FixedAxes | 10.543 | 10.470 | -0.70% | 81 | 26 | 168 | +38.15% |
| Main | Step8 | Fixed256 | 10.543 | 10.570 | +0.26% | 93 | 22 | 173 | +26.26% |
| Main | Step8 | CPU8 | 10.543 | 13.125 | +19.67% | 189 | 180 | 192 | +7.39% |
| Main | Step8 | Metal | 10.543 | 57.260 | +81.59% | 192 | 192 | 192 | -60.36% |
| Main | Step8 | StepAxes | 10.543 | 10.480 | -0.60% | 98 | 5 | 178 | +33.23% |
| Main | Step8 | Guard8 | 10.543 | 10.384 | -1.53% | 83 | 4 | 174 | +32.40% |
| Main | Guard8 | Faster control | 10.384 | 10.260 | -1.21% | 72 | 7 | 183 | +25.01% |
| Main | Guard8 | Faster repeat | 10.384 | 10.164 | -2.17% | 73 | 0 | 175 | +31.02% |
| Main | Guard8 | Flex8 | 10.384 | 10.996 | +5.57% | 163 | 27 | 191 | +25.01% |
| Main | Guard8 | FixedAxes | 10.384 | 10.470 | +0.82% | 82 | 26 | 183 | +21.82% |
| Main | Guard8 | Fixed256 | 10.384 | 10.570 | +1.76% | 102 | 33 | 182 | +22.21% |
| Main | Guard8 | CPU8 | 10.384 | 13.125 | +20.88% | 191 | 185 | 192 | +4.11% |
| Main | Guard8 | Metal | 10.384 | 57.260 | +81.87% | 192 | 192 | 192 | -64.38% |
| Main | Guard8 | Step8 | 10.384 | 10.543 | +1.51% | 109 | 16 | 187 | +20.17% |
| Main | Guard8 | StepAxes | 10.384 | 10.480 | +0.92% | 108 | 5 | 188 | +21.81% |
| Boundary | StepAxes | Faster control | 10.785 | 10.541 | -2.32% | 21 | 2 | 56 | +32.63% |
| Boundary | StepAxes | Faster repeat | 10.785 | 10.510 | -2.62% | 22 | 1 | 55 | +16.99% |
| Boundary | StepAxes | Flex8 | 10.785 | 11.442 | +5.74% | 54 | 17 | 61 | +11.22% |
| Boundary | StepAxes | FixedAxes | 10.785 | 10.570 | -2.04% | 21 | 3 | 56 | +32.63% |
| Boundary | StepAxes | Fixed256 | 10.785 | 10.926 | +1.29% | 30 | 8 | 62 | +13.55% |
| Boundary | StepAxes | CPU8 | 10.785 | 13.840 | +22.07% | 64 | 62 | 64 | -5.12% |
| Boundary | StepAxes | Metal | 10.785 | 59.486 | +81.87% | 64 | 64 | 64 | -60.74% |
| Boundary | StepAxes | Step8 | 10.785 | 11.047 | +2.37% | 44 | 8 | 60 | +14.52% |
| Boundary | StepAxes | Guard8 | 10.785 | 10.720 | -0.60% | 36 | 2 | 60 | +22.77% |
| Boundary | Step8 | Faster control | 11.047 | 10.541 | -4.80% | 13 | 2 | 49 | +18.24% |
| Boundary | Step8 | Faster repeat | 11.047 | 10.510 | -5.11% | 13 | 1 | 47 | +21.90% |
| Boundary | Step8 | Flex8 | 11.047 | 11.442 | +3.45% | 47 | 8 | 64 | +8.41% |
| Boundary | Step8 | FixedAxes | 11.047 | 10.570 | -4.52% | 14 | 2 | 49 | +18.24% |
| Boundary | Step8 | Fixed256 | 11.047 | 10.926 | -1.11% | 20 | 2 | 62 | +13.59% |
| Boundary | Step8 | CPU8 | 11.047 | 13.840 | +20.18% | 64 | 60 | 64 | -2.18% |
| Boundary | Step8 | Metal | 11.047 | 59.486 | +81.43% | 64 | 64 | 64 | -64.67% |
| Boundary | Step8 | StepAxes | 11.047 | 10.785 | -2.43% | 20 | 3 | 54 | +20.81% |
| Boundary | Step8 | Guard8 | 11.047 | 10.720 | -3.05% | 19 | 1 | 57 | +30.84% |
| Boundary | Guard8 | Faster control | 10.720 | 10.541 | -1.70% | 23 | 1 | 61 | +14.65% |
| Boundary | Guard8 | Faster repeat | 10.720 | 10.510 | -2.00% | 28 | 1 | 57 | +20.74% |
| Boundary | Guard8 | Flex8 | 10.720 | 11.442 | +6.31% | 55 | 18 | 64 | +8.84% |
| Boundary | Guard8 | FixedAxes | 10.720 | 10.570 | -1.42% | 24 | 2 | 61 | +14.65% |
| Boundary | Guard8 | Fixed256 | 10.720 | 10.926 | +1.88% | 36 | 8 | 62 | +15.39% |
| Boundary | Guard8 | CPU8 | 10.720 | 13.840 | +22.54% | 64 | 62 | 64 | -5.91% |
| Boundary | Guard8 | Metal | 10.720 | 59.486 | +81.98% | 64 | 64 | 64 | -64.08% |
| Boundary | Guard8 | Step8 | 10.720 | 11.047 | +2.96% | 45 | 6 | 63 | +16.90% |
| Boundary | Guard8 | StepAxes | 10.720 | 10.785 | +0.60% | 28 | 4 | 62 | +12.33% |
| Transfer | StepAxes | Faster control | 12.722 | 12.671 | -0.41% | 61 | 3 | 125 | +21.06% |
| Transfer | StepAxes | Faster repeat | 12.722 | 12.590 | -1.05% | 57 | 2 | 121 | +31.21% |
| Transfer | StepAxes | Flex8 | 12.722 | 13.229 | +3.83% | 88 | 15 | 127 | +12.73% |
| Transfer | StepAxes | FixedAxes | 12.722 | 13.028 | +2.35% | 85 | 16 | 125 | +21.06% |
| Transfer | StepAxes | Fixed256 | 12.722 | 12.987 | +2.04% | 81 | 15 | 124 | +18.21% |
| Transfer | StepAxes | CPU8 | 12.722 | 15.919 | +20.08% | 127 | 121 | 128 | +4.58% |
| Transfer | StepAxes | Metal | 12.722 | 59.590 | +78.65% | 128 | 128 | 128 | -57.65% |
| Transfer | StepAxes | Step8 | 12.722 | 12.715 | -0.06% | 68 | 3 | 123 | +20.02% |
| Transfer | StepAxes | Guard8 | 12.722 | 12.870 | +1.15% | 76 | 9 | 125 | +28.57% |
| Transfer | Step8 | Faster control | 12.715 | 12.671 | -0.35% | 58 | 5 | 125 | +28.84% |
| Transfer | Step8 | Faster repeat | 12.715 | 12.590 | -0.99% | 59 | 1 | 120 | +42.99% |
| Transfer | Step8 | Flex8 | 12.715 | 13.229 | +3.89% | 88 | 20 | 125 | +24.74% |
| Transfer | Step8 | FixedAxes | 12.715 | 13.028 | +2.41% | 83 | 20 | 127 | +28.84% |
| Transfer | Step8 | Fixed256 | 12.715 | 12.987 | +2.09% | 84 | 14 | 123 | +18.68% |
| Transfer | Step8 | CPU8 | 12.715 | 15.919 | +20.13% | 128 | 121 | 128 | -2.12% |
| Transfer | Step8 | Metal | 12.715 | 59.590 | +78.66% | 128 | 128 | 128 | -46.94% |
| Transfer | Step8 | StepAxes | 12.715 | 12.722 | +0.06% | 60 | 4 | 124 | +25.28% |
| Transfer | Step8 | Guard8 | 12.715 | 12.870 | +1.20% | 75 | 9 | 122 | +14.39% |
| Transfer | Guard8 | Faster control | 12.870 | 12.671 | -1.57% | 50 | 2 | 119 | +18.22% |
| Transfer | Guard8 | Faster repeat | 12.870 | 12.590 | -2.23% | 49 | 1 | 117 | +28.33% |
| Transfer | Guard8 | Flex8 | 12.870 | 13.229 | +2.72% | 82 | 12 | 126 | +13.34% |
| Transfer | Guard8 | FixedAxes | 12.870 | 13.028 | +1.22% | 78 | 13 | 120 | +18.22% |
| Transfer | Guard8 | Fixed256 | 12.870 | 12.987 | +0.90% | 73 | 15 | 121 | +15.43% |
| Transfer | Guard8 | CPU8 | 12.870 | 15.919 | +19.15% | 128 | 118 | 128 | -2.54% |
| Transfer | Guard8 | Metal | 12.870 | 59.590 | +78.40% | 128 | 128 | 128 | -52.38% |
| Transfer | Guard8 | Step8 | 12.870 | 12.715 | -1.22% | 53 | 5 | 119 | +22.54% |
| Transfer | Guard8 | StepAxes | 12.870 | 12.722 | -1.16% | 52 | 3 | 117 | +20.47% |

## All limit breaches

These cases exceeded 110% of the faster original control time. GPU counts refer to small grids. A negative value in the final column means the candidate beat both repeated controls. The repeats cannot change a verdict.

| Group | Session | Rule | Batch | Fit | Rule GPU | Winner | Winner GPU | Overhead | vs faster repeat |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | StepAxes | S512 | 110204 | 128 | FixedAxes | 256 | 22.38% | +24.48% |
| Main | First | StepAxes | S512 | 110207 | 128 | FixedAxes | 256 | 18.77% | +22.37% |
| Main | First | StepAxes | S512 | 110208 | 128 | FixedAxes | 256 | 12.96% | +13.85% |
| Main | First | StepAxes | S704 | 110201 | 64 | FixedAxes | 256 | 11.03% | +8.25% |
| Main | First | StepAxes | S704 | 110203 | 64 | FixedAxes | 256 | 12.22% | +2.27% |
| Main | First | StepAxes | S704 | 110204 | 64 | FixedAxes | 256 | 19.14% | +27.18% |
| Main | First | StepAxes | S704 | 110205 | 64 | FixedAxes | 256 | 10.06% | +11.11% |
| Main | First | StepAxes | S704 | 110206 | 64 | FixedAxes | 256 | 16.36% | +15.04% |
| Main | First | StepAxes | S704 | 110207 | 64 | FixedAxes | 256 | 10.24% | +11.39% |
| Main | First | StepAxes | S704 | 110208 | 64 | FixedAxes | 256 | 14.81% | +12.59% |
| Main | First | StepAxes | S768 | 110201 | 192 | FixedAxes | 256 | 11.94% | +11.03% |
| Main | First | StepAxes | S832 | 110203 | 192 | FixedAxes | 256 | 15.09% | -0.78% |
| Main | First | StepAxes | S1792 | 110208 | 256 | FixedAxes | 256 | 11.01% | +3.26% |
| Main | First | Step8 | S512 | 110208 | 128 | FixedAxes | 256 | 21.69% | +22.65% |
| Main | First | Step8 | S704 | 110201 | 64 | FixedAxes | 256 | 11.46% | +8.67% |
| Main | First | Step8 | S704 | 110203 | 64 | FixedAxes | 256 | 23.23% | +12.30% |
| Main | First | Step8 | S704 | 110204 | 64 | FixedAxes | 256 | 12.95% | +20.57% |
| Main | First | Step8 | S704 | 110206 | 64 | FixedAxes | 256 | 10.49% | +9.24% |
| Main | First | Step8 | S704 | 110207 | 64 | FixedAxes | 256 | 12.52% | +13.69% |
| Main | First | Step8 | S832 | 110203 | 192 | FixedAxes | 256 | 38.15% | +19.10% |
| Main | First | Step8 | S832 | 110204 | 192 | FixedAxes | 256 | 12.84% | +16.20% |
| Main | First | Step8 | S864 | 110202 | 192 | FixedAxes | 256 | 10.72% | +5.97% |
| Main | First | Step8 | S864 | 110208 | 192 | FixedAxes | 256 | 10.16% | +13.78% |
| Main | First | Step8 | S897 | 110206 | 256 | FixedAxes | 256 | 16.32% | +14.10% |
| Main | First | Guard8 | S128 | 110208 | 128 | FixedAxes | 256 | 14.88% | +12.56% |
| Main | First | Guard8 | S864 | 110204 | 192 | FixedAxes | 256 | 10.25% | +2.80% |
| Main | First | Guard8 | S895 | 110202 | 192 | FixedAxes | 256 | 10.75% | +9.27% |
| Main | Second | StepAxes | S704 | 110208 | 128 | FixedAxes | 256 | 11.85% | +6.60% |
| Main | Second | StepAxes | S768 | 110206 | 192 | FixedAxes | 256 | 10.91% | +7.48% |
| Main | Second | StepAxes | S768 | 110207 | 192 | FixedAxes | 256 | 13.29% | +6.63% |
| Main | Second | StepAxes | S832 | 110206 | 192 | FixedAxes | 256 | 11.44% | +6.02% |
| Main | Second | StepAxes | S895 | 110204 | 192 | FixedAxes | 256 | 14.90% | +2.36% |
| Main | Second | StepAxes | S895 | 110205 | 192 | FixedAxes | 256 | 10.87% | +9.66% |
| Main | Second | StepAxes | S895 | 110207 | 192 | FixedAxes | 256 | 11.98% | +7.23% |
| Main | Second | StepAxes | S1792 | 110204 | 256 | FixedAxes | 256 | 20.56% | +14.17% |
| Main | Second | Step8 | S831 | 110205 | 192 | FixedAxes | 256 | 12.18% | +5.85% |
| Main | Second | Step8 | S864 | 110203 | 192 | FixedAxes | 256 | 11.27% | +14.16% |
| Main | Second | Step8 | S864 | 110207 | 192 | FixedAxes | 256 | 14.17% | +4.38% |
| Main | Second | Step8 | S895 | 110204 | 192 | FixedAxes | 256 | 12.51% | +0.22% |
| Main | Second | Step8 | S896 | 110201 | 256 | Flex8 | 64 | 10.87% | +21.28% |
| Main | Second | Step8 | S896 | 110202 | 256 | FixedAxes | 256 | 20.27% | +16.92% |
| Main | Second | Step8 | S896 | 110205 | 256 | FixedAxes | 256 | 10.88% | +3.52% |
| Main | Second | Step8 | S896 | 110208 | 256 | FixedAxes | 256 | 17.03% | +21.91% |
| Main | Second | Step8 | S897 | 110201 | 256 | FixedAxes | 256 | 25.56% | +24.24% |
| Main | Second | Step8 | S897 | 110202 | 256 | FixedAxes | 256 | 10.89% | +6.58% |
| Main | Second | Step8 | S897 | 110203 | 256 | FixedAxes | 256 | 31.13% | +32.72% |
| Main | Second | Step8 | S897 | 110205 | 256 | FixedAxes | 256 | 17.68% | +18.35% |
| Main | Second | Step8 | S897 | 110208 | 256 | FixedAxes | 256 | 13.41% | +5.74% |
| Main | Second | Guard8 | S512 | 110203 | 128 | FixedAxes | 256 | 13.42% | +13.84% |
| Main | Second | Guard8 | S704 | 110205 | 192 | FixedAxes | 256 | 10.01% | +10.03% |
| Main | Second | Guard8 | S768 | 110205 | 192 | Flex8 | 128 | 25.01% | +31.02% |
| Main | Second | Guard8 | S864 | 110207 | 192 | FixedAxes | 256 | 12.31% | +2.68% |
| Main | Second | Guard8 | S897 | 110205 | 256 | FixedAxes | 256 | 12.27% | +12.91% |
| Main | Second | Guard8 | S1792 | 110204 | 256 | FixedAxes | 256 | 14.47% | +8.40% |
| Boundary | First | StepAxes | Q128-895 | 110208 | 192 | FixedAxes | 256 | 15.08% | +9.18% |
| Boundary | First | StepAxes | Q128-896 | 110203 | 256 | FixedAxes | 256 | 16.85% | +6.26% |
| Boundary | First | Step8 | Q127-895 | 110201 | 192 | FixedAxes | 256 | 18.24% | +13.60% |
| Boundary | First | Step8 | Q127-895 | 110208 | 192 | FixedAxes | 256 | 10.22% | +8.85% |
| Boundary | First | Step8 | Q127-896 | 110206 | 256 | FixedAxes | 256 | 14.41% | +14.86% |
| Boundary | First | Step8 | Q127-896 | 110208 | 256 | FixedAxes | 256 | 11.64% | +10.08% |
| Boundary | First | Step8 | Q128-896 | 110207 | 256 | FixedAxes | 256 | 14.53% | +17.69% |
| Boundary | First | Guard8 | Q128-896 | 110203 | 256 | FixedAxes | 256 | 14.65% | +4.26% |
| Boundary | Second | StepAxes | Q127-895 | 110202 | 192 | FixedAxes | 256 | 32.63% | +13.93% |
| Boundary | Second | StepAxes | Q127-895 | 110207 | 192 | FixedAxes | 256 | 11.06% | +6.88% |
| Boundary | Second | StepAxes | Q127-895 | 110208 | 192 | FixedAxes | 256 | 12.08% | +16.99% |
| Boundary | Second | StepAxes | Q128-895 | 110205 | 192 | FixedAxes | 256 | 12.23% | +4.53% |
| Boundary | Second | StepAxes | Q127-896 | 110204 | 256 | FixedAxes | 256 | 21.79% | +14.07% |
| Boundary | Second | StepAxes | Q128-896 | 110203 | 256 | Flex8 | 128 | 11.22% | +9.83% |
| Boundary | Second | Step8 | Q127-895 | 110202 | 192 | FixedAxes | 256 | 17.30% | +0.76% |
| Boundary | Second | Step8 | Q127-895 | 110204 | 192 | FixedAxes | 256 | 10.19% | +8.36% |
| Boundary | Second | Step8 | Q127-895 | 110208 | 192 | FixedAxes | 256 | 15.29% | +20.34% |
| Boundary | Second | Step8 | Q128-895 | 110205 | 192 | FixedAxes | 256 | 12.51% | +4.78% |
| Boundary | Second | Step8 | Q128-895 | 110207 | 192 | FixedAxes | 256 | 15.57% | +13.07% |
| Boundary | Second | Step8 | Q128-895 | 110208 | 192 | FixedAxes | 256 | 10.90% | +10.56% |
| Boundary | Second | Step8 | Q127-896 | 110201 | 256 | FixedAxes | 256 | 13.00% | +10.35% |
| Boundary | Second | Step8 | Q127-896 | 110202 | 256 | FixedAxes | 256 | 16.18% | +17.91% |
| Boundary | Second | Step8 | Q127-896 | 110204 | 256 | FixedAxes | 256 | 12.10% | +4.99% |
| Boundary | Second | Step8 | Q127-896 | 110208 | 256 | FixedAxes | 256 | 14.16% | +5.74% |
| Boundary | Second | Guard8 | Q127-895 | 110202 | 192 | FixedAxes | 256 | 14.12% | -1.97% |
| Boundary | Second | Guard8 | Q128-895 | 110208 | 192 | FixedAxes | 256 | 12.71% | +12.36% |
| Transfer | First | StepAxes | Low 192 | 110203 | 128 | FixedAxes | 256 | 20.62% | +31.21% |
| Transfer | First | Step8 | Edge 255 | 110202 | 256 | FixedAxes | 256 | 28.84% | +42.99% |
| Transfer | First | Step8 | Balanced | 110204 | 512 | Flex8 | 512 | 14.22% | +17.87% |
| Transfer | First | Guard8 | Half forks | 110202 | 0 | FixedAxes | 256 | 15.58% | +16.09% |
| Transfer | First | Guard8 | Half forks | 110203 | 0 | FixedAxes | 256 | 15.65% | +13.20% |
| Transfer | First | Guard8 | Half forks | 110204 | 0 | FixedAxes | 256 | 16.00% | +15.50% |
| Transfer | First | Guard8 | Edge 255 | 110202 | 256 | FixedAxes | 256 | 15.63% | +28.33% |
| Transfer | First | Guard8 | Edge 255 | 110203 | 256 | FixedAxes | 256 | 11.20% | +6.09% |
| Transfer | First | Guard8 | Balanced | 110203 | 512 | Flex8 | 512 | 13.34% | +6.08% |
| Transfer | Second | StepAxes | Pure slalom | 110205 | 256 | FixedAxes | 256 | 11.75% | +4.58% |
| Transfer | Second | StepAxes | Half forks | 110207 | 256 | FixedAxes | 256 | 21.06% | +14.97% |
| Transfer | Second | Step8 | Low 192 | 110207 | 128 | Flex8 | 128 | 10.27% | +5.60% |
| Transfer | Second | Guard8 | Half forks | 110203 | 0 | FixedAxes | 256 | 10.41% | +12.33% |
| Transfer | Second | Guard8 | Half forks | 110207 | 0 | FixedAxes | 256 | 18.22% | +12.27% |
| Transfer | Second | Guard8 | Half forks | 110208 | 0 | FixedAxes | 256 | 10.01% | +7.05% |
