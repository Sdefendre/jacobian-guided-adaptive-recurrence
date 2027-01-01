# D3.6 · Timing ledger

[Findings](README.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Unrounded results](summary.json)

All times are milliseconds unless marked otherwise. Each fit uses its own six calibration calls. The full price includes the decision and is spread over 528 calls. Recovery is the minimum number of requests per fit to cover the charge at the observed raw mean saving over Direct256 across all 44 batches. A dash indicates no positive saving.

## Independent calibration

| Run | Fit | CPU 128 | Metal 256 | Pick | Price | Charge µs | Recovery | Repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 110201 | 9.6549 | 9.4742 | 256 | 67.7663 | 128.35 | 165 | 1790 |
| first | 110202 | 17.9396 | 10.6315 | 256 | 97.7706 | 185.17 | 253 | — |
| first | 110203 | 13.7397 | 10.2918 | 256 | 78.0891 | 147.90 | 1265 | 1653 |
| first | 110204 | 6.5246 | 7.0714 | 128 | 44.0853 | 83.49 | — | — |
| first | 110205 | 9.0101 | 7.7940 | 256 | 57.6076 | 109.11 | — | — |
| first | 110206 | 6.2255 | 6.8572 | 128 | 42.3325 | 80.18 | 526 | 2387 |
| first | 110207 | 8.0369 | 6.6875 | 256 | 48.1054 | 91.11 | 179 | 201 |
| first | 110208 | 11.8568 | 7.4733 | 256 | 71.1465 | 134.75 | 361 | 239 |
| second | 110201 | 11.3364 | 7.3500 | 256 | 67.7952 | 128.40 | 222 | 202 |
| second | 110202 | 8.6330 | 6.6754 | 256 | 52.7372 | 99.88 | 193 | 166 |
| second | 110203 | 7.3407 | 6.8760 | 256 | 45.5821 | 86.33 | 198 | 219 |
| second | 110204 | 10.2347 | 7.6407 | 256 | 60.9938 | 115.52 | 189 | 280 |
| second | 110205 | 7.1385 | 6.8569 | 256 | 45.0379 | 85.30 | 202 | 237 |
| second | 110206 | 9.2567 | 7.0361 | 256 | 56.7873 | 107.55 | 228 | 295 |
| second | 110207 | 7.4742 | 6.8163 | 256 | 45.6518 | 86.46 | 321 | 238 |
| second | 110208 | 8.7543 | 11.4150 | 128 | 76.3728 | 144.65 | 7106 | 3101 |

## Recording quality

| Run | Settled | Load > 32 | Median load | Longest interval s | Max skew s | Gaps | Clean |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | False | 302 | 52.30 | 929.609 | 925.0125 | 2 | False |
| second | True | 8 | 10.26 | 4.289 | 0.0000 | 0 | True |

Intervals include work between completed blocks, starting immediately before the first calibration. See the JSON summary for every flagged interval and its zero-based block index.

## Savings over Direct256

Positive percentages favor calibration. Changed counts pairs where the device split differed. Unchanged includes choices that agreed with Direct256 in the disputed range. Outside excludes the entire disputed range. Controlled scores only L = 640. Crossover includes only the disputed range. Rows can overlap. Wins count lower charged batch means. Repeats compare CalRepeat with DirectRepeat.

| Run | Group | Call | Pairs | Changed | Raw | Charged | Wins | Recovery |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| first | main | original | 96 | 8 | +0.35% | -0.77% | 5/12 | 1680 |
| first | main | repeat | 96 | 8 | -0.59% | -1.72% | 2/12 | — |
| first | extra | original | 128 | 22 | +1.90% | +0.57% | 8/16 | 369 |
| first | extra | repeat | 128 | 22 | +1.72% | +0.39% | 9/16 | 410 |
| first | transfer | original | 64 | 0 | +0.67% | -0.22% | 1/8 | 703 |
| first | transfer | repeat | 64 | 0 | -1.66% | -2.55% | 0/8 | — |
| first | boundary | original | 64 | 42 | +4.01% | +2.76% | 5/8 | 165 |
| first | boundary | repeat | 64 | 42 | +1.88% | +0.61% | 5/8 | 356 |
| first | controlled | original | 32 | 28 | +3.85% | +2.59% | 2/4 | 174 |
| first | controlled | repeat | 32 | 28 | +3.46% | +2.18% | 3/4 | 195 |
| first | crossover | original | 24 | 22 | +7.67% | +6.44% | 3/3 | 85 |
| first | crossover | repeat | 24 | 22 | +8.48% | +7.25% | 3/3 | 77 |
| first | main unchanged | original | 88 | 0 | +0.17% | -0.94% | 4/11 | 3431 |
| first | main unchanged | repeat | 88 | 0 | -1.00% | -2.10% | 1/11 | — |
| first | main outside | original | 88 | 0 | +0.17% | -0.94% | 4/11 | 3431 |
| first | main outside | repeat | 88 | 0 | -1.00% | -2.10% | 1/11 | — |
| first | extra unchanged | original | 106 | 0 | +0.42% | -0.93% | 5/14 | 1703 |
| first | extra unchanged | repeat | 106 | 0 | -0.07% | -1.43% | 6/14 | — |
| first | extra outside | original | 104 | 0 | +0.43% | -0.92% | 5/13 | 1672 |
| first | extra outside | repeat | 104 | 0 | -0.02% | -1.38% | 6/13 | — |
| first | transfer unchanged | original | 64 | 0 | +0.67% | -0.22% | 1/8 | 703 |
| first | transfer unchanged | repeat | 64 | 0 | -1.66% | -2.55% | 0/8 | — |
| first | transfer outside | original | 64 | 0 | +0.67% | -0.22% | 1/8 | 703 |
| first | transfer outside | repeat | 64 | 0 | -1.66% | -2.55% | 0/8 | — |
| first | boundary unchanged | original | 22 | 0 | +1.62% | +0.48% | 3/5 | 372 |
| first | boundary unchanged | repeat | 22 | 0 | -0.15% | -1.29% | 1/5 | — |
| first | boundary outside | original | 16 | 0 | +1.73% | +0.54% | 1/2 | 363 |
| first | boundary outside | repeat | 16 | 0 | +0.75% | -0.43% | 1/2 | 832 |
| second | main | original | 96 | 7 | +1.01% | -0.03% | 1/12 | 546 |
| second | main | repeat | 96 | 7 | +0.88% | -0.16% | 2/12 | 623 |
| second | extra | original | 128 | 23 | +2.61% | +1.35% | 3/16 | 256 |
| second | extra | repeat | 128 | 23 | +2.22% | +0.95% | 3/16 | 302 |
| second | transfer | original | 64 | 0 | -0.26% | -1.06% | 0/8 | — |
| second | transfer | repeat | 64 | 0 | +0.23% | -0.57% | 3/8 | 1842 |
| second | boundary | original | 64 | 45 | +7.43% | +6.21% | 6/8 | 87 |
| second | boundary | repeat | 64 | 45 | +7.09% | +5.86% | 6/8 | 92 |
| second | controlled | original | 32 | 30 | +9.41% | +8.18% | 4/4 | 69 |
| second | controlled | repeat | 32 | 30 | +9.12% | +7.89% | 4/4 | 72 |
| second | crossover | original | 24 | 23 | +11.66% | +10.52% | 3/3 | 52 |
| second | crossover | repeat | 24 | 23 | +11.64% | +10.51% | 3/3 | 52 |
| second | main unchanged | original | 89 | 0 | +0.29% | -0.74% | 0/12 | 1858 |
| second | main unchanged | repeat | 89 | 0 | +0.19% | -0.85% | 1/12 | 2881 |
| second | main outside | original | 88 | 0 | +0.30% | -0.73% | 0/11 | 1814 |
| second | main outside | repeat | 88 | 0 | +0.18% | -0.85% | 1/11 | 3047 |
| second | extra unchanged | original | 105 | 0 | +0.22% | -1.09% | 0/14 | 3182 |
| second | extra unchanged | repeat | 105 | 0 | -0.28% | -1.59% | 0/14 | — |
| second | extra outside | original | 104 | 0 | +0.22% | -1.08% | 0/13 | 3143 |
| second | extra outside | repeat | 104 | 0 | -0.28% | -1.58% | 0/13 | — |
| second | transfer unchanged | original | 64 | 0 | -0.26% | -1.06% | 0/8 | — |
| second | transfer unchanged | repeat | 64 | 0 | +0.23% | -0.57% | 3/8 | 1842 |
| second | transfer outside | original | 64 | 0 | -0.26% | -1.06% | 0/8 | — |
| second | transfer outside | repeat | 64 | 0 | +0.23% | -0.57% | 3/8 | 1842 |
| second | boundary unchanged | original | 19 | 0 | -0.73% | -2.12% | 0/5 | — |
| second | boundary unchanged | repeat | 19 | 0 | -1.09% | -2.48% | 0/5 | — |
| second | boundary outside | original | 16 | 0 | -0.65% | -1.92% | 0/2 | — |
| second | boundary outside | repeat | 16 | 0 | -1.27% | -2.55% | 0/2 | — |

## Main batches

Each entry averages eight fit medians. Q and L count scores at most five and 15. The last two columns count calibrated pairs within 10% of the faster matched control, out of eight. Repeats use the repeat controls.

| Run | Batch | Q | L | Changed | Flex8 | 128 | 256 | Direct | Cal | Direct rep | Cal rep | Inside | Rep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S128 | 128 | 256 | 0 | 7.410 | 7.413 | 8.660 | 7.517 | 7.392 | 7.685 | 7.709 | 7 | 6 |
| first | S512 | 125 | 640 | 8 | 9.285 | 9.167 | 8.483 | 8.989 | 8.859 | 8.980 | 8.675 | 6 | 7 |
| first | S704 | 127 | 832 | 0 | 10.924 | 10.714 | 10.041 | 9.887 | 9.962 | 9.996 | 10.288 | 8 | 7 |
| first | S768 | 128 | 896 | 0 | 10.375 | 10.184 | 9.504 | 9.513 | 9.726 | 9.469 | 9.713 | 7 | 8 |
| first | S831 | 128 | 959 | 0 | 11.558 | 11.391 | 10.754 | 10.289 | 10.712 | 10.126 | 11.259 | 8 | 7 |
| first | S832 | 127 | 960 | 0 | 12.143 | 12.117 | 11.215 | 11.262 | 11.420 | 11.142 | 11.291 | 8 | 8 |
| first | S864 | 128 | 992 | 0 | 11.097 | 10.681 | 10.057 | 9.785 | 10.076 | 10.103 | 10.191 | 8 | 8 |
| first | S895 | 128 | 1023 | 0 | 11.571 | 11.587 | 11.055 | 10.734 | 10.666 | 10.760 | 10.959 | 8 | 7 |
| first | S896 | 126 | 1024 | 0 | 11.377 | 10.837 | 10.723 | 10.436 | 10.856 | 10.785 | 10.878 | 8 | 7 |
| first | S897 | 128 | 1025 | 0 | 11.373 | 11.250 | 10.306 | 10.730 | 10.377 | 10.365 | 10.668 | 8 | 6 |
| first | S960 | 128 | 1088 | 0 | 12.665 | 12.575 | 11.517 | 11.557 | 11.777 | 11.664 | 11.848 | 8 | 8 |
| first | S1792 | 127 | 1920 | 0 | 18.174 | 17.815 | 16.911 | 16.907 | 16.769 | 17.107 | 16.905 | 8 | 8 |
| second | S128 | 127 | 256 | 0 | 6.107 | 5.835 | 7.658 | 6.128 | 6.250 | 6.131 | 6.239 | 8 | 8 |
| second | S512 | 128 | 640 | 7 | 9.142 | 9.233 | 8.363 | 9.130 | 8.338 | 9.128 | 8.353 | 8 | 8 |
| second | S704 | 127 | 832 | 0 | 9.387 | 9.363 | 9.091 | 9.082 | 9.195 | 9.174 | 9.203 | 8 | 8 |
| second | S768 | 128 | 896 | 0 | 10.366 | 10.229 | 10.043 | 9.940 | 10.084 | 9.958 | 10.077 | 8 | 8 |
| second | S831 | 128 | 959 | 0 | 10.798 | 10.754 | 9.991 | 10.087 | 10.129 | 10.051 | 10.139 | 8 | 8 |
| second | S832 | 128 | 960 | 0 | 10.187 | 10.202 | 9.532 | 9.609 | 9.640 | 9.603 | 9.642 | 8 | 8 |
| second | S864 | 128 | 992 | 0 | 10.655 | 10.685 | 9.826 | 9.813 | 9.945 | 9.820 | 9.927 | 8 | 8 |
| second | S895 | 128 | 1023 | 0 | 11.609 | 11.448 | 10.440 | 10.420 | 10.464 | 10.414 | 10.453 | 8 | 8 |
| second | S896 | 128 | 1024 | 0 | 11.410 | 11.430 | 10.398 | 10.379 | 10.384 | 10.329 | 10.475 | 8 | 8 |
| second | S897 | 128 | 1025 | 0 | 11.336 | 11.315 | 10.252 | 10.275 | 10.373 | 10.268 | 10.377 | 8 | 8 |
| second | S960 | 127 | 1088 | 0 | 11.272 | 10.955 | 10.107 | 10.144 | 10.184 | 10.144 | 10.125 | 8 | 8 |
| second | S1792 | 128 | 1920 | 0 | 18.421 | 18.671 | 18.262 | 18.299 | 18.360 | 18.176 | 18.382 | 8 | 8 |

### Main misses

| Run | Batch | Fit | Arm | GPU | Control | Best | Time | Excess |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| first | S128 | 110201 | calibrated | 128 | flex8 | 9.442 | 11.404 | 20.78% |
| first | S128 | 110201 | direct256 | 128 | flex8 | 9.442 | 11.804 | 25.02% |
| first | S128 | 110201 | calrepeat | 128 | fixedrepeat | 10.277 | 11.534 | 12.23% |
| first | S128 | 110201 | directrepeat | 128 | fixedrepeat | 10.277 | 12.699 | 23.57% |
| first | S128 | 110202 | calrepeat | 128 | fixedrepeat | 12.369 | 13.698 | 10.74% |
| first | S128 | 110202 | directrepeat | 128 | fixedrepeat | 12.369 | 13.849 | 11.96% |
| first | S128 | 110203 | direct256 | 128 | flex8 | 5.127 | 5.912 | 15.32% |
| first | S512 | 110201 | direct256 | 64 | fixedaxes | 9.247 | 10.343 | 11.85% |
| first | S512 | 110201 | directrepeat | 64 | fixedrepeat | 9.202 | 10.438 | 13.44% |
| first | S512 | 110202 | direct256 | 64 | fixedaxes | 8.692 | 9.594 | 10.38% |
| first | S512 | 110202 | directrepeat | 64 | fixedrepeat | 8.586 | 9.697 | 12.94% |
| first | S512 | 110203 | calibrated | 256 | flex8 | 6.823 | 7.537 | 10.47% |
| first | S512 | 110204 | direct256 | 64 | fixedaxes | 7.691 | 8.460 | 10.01% |
| first | S512 | 110205 | calibrated | 256 | flex8 | 6.795 | 7.661 | 12.74% |
| first | S512 | 110205 | calrepeat | 256 | flexrepeat | 6.732 | 7.688 | 14.20% |
| first | S512 | 110206 | direct256 | 64 | fixedaxes | 9.907 | 11.102 | 12.06% |
| first | S512 | 110206 | directrepeat | 64 | fixedrepeat | 9.493 | 10.775 | 13.50% |
| first | S512 | 110207 | direct256 | 64 | fixedaxes | 9.087 | 10.857 | 19.48% |
| first | S512 | 110207 | directrepeat | 64 | fixedrepeat | 9.301 | 10.845 | 16.60% |
| first | S704 | 110203 | calrepeat | 256 | fixedrepeat | 10.555 | 14.004 | 32.68% |
| first | S704 | 110203 | directrepeat | 256 | fixedrepeat | 10.555 | 13.120 | 24.30% |
| first | S768 | 110206 | calibrated | 256 | fixedaxes | 7.790 | 9.455 | 21.37% |
| first | S768 | 110206 | direct256 | 256 | fixedaxes | 7.790 | 8.902 | 14.27% |
| first | S831 | 110201 | calrepeat | 256 | flexrepeat | 17.891 | 21.699 | 21.28% |
| first | S895 | 110202 | calrepeat | 256 | fixedrepeat | 14.594 | 16.320 | 11.83% |
| first | S895 | 110207 | directrepeat | 256 | fixedrepeat | 11.755 | 13.214 | 12.41% |
| first | S896 | 110201 | calrepeat | 256 | fixedrepeat | 11.624 | 13.154 | 13.16% |
| first | S896 | 110202 | directrepeat | 256 | fixedrepeat | 15.276 | 16.973 | 11.11% |
| first | S897 | 110201 | direct256 | 256 | fixedaxes | 12.902 | 15.317 | 18.72% |
| first | S897 | 110201 | calrepeat | 256 | fixedrepeat | 11.580 | 14.211 | 22.73% |
| first | S897 | 110201 | directrepeat | 256 | fixedrepeat | 11.580 | 13.239 | 14.33% |
| first | S897 | 110203 | calrepeat | 256 | fixedrepeat | 12.150 | 13.372 | 10.05% |
| second | S512 | 110207 | directrepeat | 128 | fixedrepeat | 8.067 | 9.218 | 14.27% |
| second | S512 | 110206 | direct256 | 128 | fixedaxes | 7.946 | 9.039 | 13.76% |
| second | S512 | 110206 | directrepeat | 128 | fixedrepeat | 7.973 | 9.042 | 13.41% |
| second | S512 | 110204 | direct256 | 128 | fixedaxes | 7.944 | 8.894 | 11.96% |
| second | S512 | 110204 | directrepeat | 128 | fixedrepeat | 7.919 | 8.758 | 10.60% |
| second | S512 | 110203 | directrepeat | 128 | fixedrepeat | 8.056 | 8.898 | 10.45% |
| second | S512 | 110202 | direct256 | 128 | fixedaxes | 8.757 | 10.233 | 16.86% |
| second | S512 | 110202 | directrepeat | 128 | fixedrepeat | 8.978 | 10.324 | 15.00% |
| second | S512 | 110201 | direct256 | 128 | fixedaxes | 10.387 | 11.891 | 14.47% |
| second | S512 | 110201 | directrepeat | 128 | fixedrepeat | 10.358 | 11.788 | 13.81% |

## Extra batches

Each entry averages eight fit medians. Q and L count scores at most five and 15. The last two columns count calibrated pairs within 10% of the faster matched control, out of eight. Repeats use the repeat controls.

| Run | Batch | Q | L | Changed | Flex8 | 128 | 256 | Direct | Cal | Direct rep | Cal rep | Inside | Rep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | S160-1 | 127 | 288 | 0 | 6.839 | 6.683 | 8.089 | 6.905 | 6.964 | 6.947 | 6.872 | 8 | 8 |
| first | S192-2 | 128 | 320 | 0 | 7.645 | 7.284 | 8.693 | 7.301 | 7.778 | 7.236 | 7.626 | 5 | 6 |
| first | S256-3 | 128 | 384 | 0 | 7.540 | 8.139 | 8.839 | 7.996 | 7.934 | 7.958 | 7.653 | 6 | 8 |
| first | S320-4 | 128 | 448 | 0 | 7.437 | 7.400 | 8.316 | 7.617 | 7.714 | 7.701 | 7.676 | 7 | 6 |
| first | S383-5 | 128 | 511 | 0 | 8.478 | 8.143 | 8.478 | 8.382 | 8.529 | 8.045 | 8.310 | 6 | 6 |
| first | S384-6 | 128 | 512 | 0 | 8.243 | 8.143 | 8.693 | 8.279 | 8.038 | 7.971 | 8.237 | 8 | 8 |
| first | S416-7 | 128 | 544 | 0 | 9.287 | 9.349 | 9.559 | 9.161 | 8.956 | 9.790 | 9.435 | 7 | 6 |
| first | S448-8 | 127 | 576 | 0 | 8.930 | 8.812 | 8.756 | 9.517 | 9.455 | 9.021 | 9.507 | 5 | 4 |
| first | S512-9 | 125 | 640 | 8 | 10.086 | 9.727 | 9.454 | 10.292 | 9.219 | 10.461 | 9.029 | 8 | 8 |
| first | S576-10 | 127 | 704 | 8 | 9.058 | 9.227 | 8.957 | 9.432 | 8.876 | 9.108 | 8.640 | 8 | 8 |
| first | S639-11 | 128 | 767 | 6 | 9.687 | 9.734 | 9.212 | 9.727 | 9.458 | 9.839 | 9.606 | 6 | 7 |
| first | S640-12 | 128 | 768 | 0 | 10.495 | 10.541 | 9.550 | 9.678 | 9.943 | 9.539 | 10.010 | 7 | 8 |
| first | S672-13 | 128 | 800 | 0 | 10.261 | 10.050 | 9.175 | 9.290 | 9.420 | 9.287 | 9.380 | 7 | 8 |
| first | S704-14 | 128 | 832 | 0 | 10.308 | 10.721 | 9.903 | 9.922 | 10.005 | 9.538 | 10.262 | 7 | 7 |
| first | S736-15 | 127 | 864 | 0 | 11.445 | 10.848 | 10.307 | 10.431 | 10.958 | 10.529 | 10.186 | 7 | 8 |
| first | S767-16 | 127 | 895 | 0 | 11.483 | 11.494 | 10.333 | 10.953 | 10.804 | 10.474 | 10.461 | 7 | 7 |
| second | S160-1 | 128 | 288 | 0 | 6.433 | 6.426 | 7.582 | 6.445 | 6.562 | 6.437 | 6.571 | 8 | 8 |
| second | S192-2 | 128 | 320 | 0 | 6.370 | 6.255 | 7.653 | 6.292 | 6.406 | 6.241 | 6.378 | 8 | 8 |
| second | S256-3 | 128 | 384 | 0 | 7.224 | 7.253 | 7.706 | 7.225 | 7.312 | 7.227 | 7.342 | 7 | 7 |
| second | S320-4 | 127 | 448 | 0 | 7.111 | 6.862 | 7.530 | 7.083 | 7.188 | 7.116 | 7.216 | 7 | 8 |
| second | S383-5 | 128 | 511 | 0 | 8.155 | 8.064 | 7.773 | 8.172 | 8.239 | 8.150 | 8.201 | 5 | 4 |
| second | S384-6 | 128 | 512 | 0 | 7.863 | 7.800 | 7.761 | 7.822 | 7.969 | 7.796 | 7.969 | 5 | 5 |
| second | S416-7 | 127 | 544 | 0 | 8.455 | 8.159 | 9.133 | 8.470 | 8.592 | 8.479 | 8.585 | 8 | 7 |
| second | S448-8 | 128 | 576 | 0 | 8.039 | 7.973 | 7.685 | 8.100 | 8.149 | 7.953 | 8.190 | 4 | 3 |
| second | S512-9 | 128 | 640 | 7 | 8.487 | 8.472 | 8.030 | 8.506 | 8.022 | 8.485 | 7.970 | 7 | 7 |
| second | S576-10 | 127 | 704 | 8 | 9.738 | 9.749 | 8.337 | 9.749 | 8.385 | 9.753 | 8.422 | 8 | 8 |
| second | S639-11 | 127 | 767 | 8 | 9.927 | 9.932 | 8.739 | 10.042 | 8.912 | 9.989 | 8.869 | 8 | 8 |
| second | S640-12 | 128 | 768 | 0 | 8.882 | 8.911 | 8.046 | 8.067 | 8.153 | 8.068 | 8.162 | 7 | 8 |
| second | S672-13 | 128 | 800 | 0 | 9.570 | 9.538 | 8.583 | 8.684 | 8.719 | 8.603 | 8.732 | 8 | 8 |
| second | S704-14 | 128 | 832 | 0 | 10.361 | 10.309 | 10.188 | 10.189 | 10.304 | 10.140 | 10.328 | 8 | 8 |
| second | S736-15 | 128 | 864 | 0 | 9.949 | 9.967 | 9.739 | 9.792 | 9.831 | 9.753 | 9.839 | 8 | 8 |
| second | S767-16 | 127 | 895 | 0 | 11.308 | 10.857 | 10.298 | 10.421 | 10.493 | 10.400 | 10.532 | 7 | 8 |

### Extra misses

| Run | Batch | Fit | Arm | GPU | Control | Best | Time | Excess |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| first | S160-1 | 110201 | direct256 | 64 | fixedaxes | 9.364 | 10.840 | 15.76% |
| first | S160-1 | 110201 | directrepeat | 64 | fixedrepeat | 9.284 | 11.038 | 18.89% |
| first | S192-2 | 110201 | calibrated | 128 | fixedaxes | 8.922 | 9.893 | 10.89% |
| first | S192-2 | 110202 | calrepeat | 128 | fixedrepeat | 12.420 | 14.633 | 17.82% |
| first | S192-2 | 110207 | calibrated | 128 | fixedaxes | 7.814 | 9.156 | 17.18% |
| first | S192-2 | 110207 | direct256 | 128 | fixedaxes | 7.814 | 8.965 | 14.73% |
| first | S192-2 | 110207 | calrepeat | 128 | fixedrepeat | 7.948 | 9.146 | 15.07% |
| first | S192-2 | 110207 | directrepeat | 128 | fixedrepeat | 7.948 | 9.144 | 15.04% |
| first | S192-2 | 110208 | calibrated | 128 | flex8 | 7.180 | 8.114 | 13.01% |
| first | S256-3 | 110203 | calibrated | 128 | flex8 | 11.559 | 14.065 | 21.68% |
| first | S256-3 | 110203 | direct256 | 128 | flex8 | 11.559 | 13.990 | 21.03% |
| first | S256-3 | 110208 | calibrated | 128 | flex8 | 6.237 | 7.033 | 12.76% |
| first | S320-4 | 110202 | calibrated | 128 | fixedaxes | 10.621 | 11.957 | 12.58% |
| first | S320-4 | 110202 | direct256 | 128 | fixedaxes | 10.621 | 12.153 | 14.42% |
| first | S320-4 | 110202 | calrepeat | 128 | fixedrepeat | 10.866 | 12.200 | 12.28% |
| first | S320-4 | 110202 | directrepeat | 128 | fixedrepeat | 10.866 | 12.961 | 19.28% |
| first | S320-4 | 110203 | calrepeat | 128 | fixedrepeat | 8.455 | 9.675 | 14.42% |
| first | S383-5 | 110201 | calibrated | 128 | fixedaxes | 8.342 | 10.832 | 29.86% |
| first | S383-5 | 110201 | direct256 | 128 | fixedaxes | 8.342 | 9.609 | 15.19% |
| first | S383-5 | 110201 | calrepeat | 128 | fixedrepeat | 8.520 | 9.623 | 12.94% |
| first | S383-5 | 110201 | directrepeat | 128 | fixedrepeat | 8.520 | 9.376 | 10.04% |
| first | S383-5 | 110202 | direct256 | 128 | fixedaxes | 12.750 | 14.553 | 14.15% |
| first | S383-5 | 110203 | calibrated | 128 | flex8 | 6.529 | 7.429 | 13.78% |
| first | S383-5 | 110204 | calrepeat | 128 | flexrepeat | 7.298 | 8.068 | 10.56% |
| first | S383-5 | 110206 | direct256 | 128 | flex8 | 7.690 | 8.723 | 13.43% |
| first | S384-6 | 110201 | direct256 | 128 | flex8 | 10.237 | 11.402 | 11.38% |
| first | S384-6 | 110202 | direct256 | 128 | fixedaxes | 9.863 | 11.223 | 13.79% |
| first | S416-7 | 110201 | direct256 | 128 | fixedaxes | 11.598 | 13.004 | 12.13% |
| first | S416-7 | 110201 | directrepeat | 128 | fixedrepeat | 12.563 | 16.837 | 34.02% |
| first | S416-7 | 110202 | calrepeat | 128 | fixedrepeat | 12.837 | 15.761 | 22.78% |
| first | S416-7 | 110202 | directrepeat | 128 | fixedrepeat | 12.837 | 15.253 | 18.82% |
| first | S416-7 | 110203 | calibrated | 128 | fixedaxes | 7.941 | 9.581 | 20.65% |
| first | S416-7 | 110203 | calrepeat | 128 | fixedrepeat | 8.138 | 9.149 | 12.42% |
| first | S416-7 | 110207 | direct256 | 128 | fixedaxes | 10.453 | 11.777 | 12.66% |
| first | S416-7 | 110207 | directrepeat | 128 | fixedrepeat | 10.878 | 12.179 | 11.96% |
| first | S448-8 | 110201 | calibrated | 64 | fixedaxes | 9.404 | 10.696 | 13.74% |
| first | S448-8 | 110201 | direct256 | 64 | fixedaxes | 9.404 | 11.628 | 23.65% |
| first | S448-8 | 110201 | calrepeat | 64 | fixedrepeat | 9.436 | 11.478 | 21.64% |
| first | S448-8 | 110201 | directrepeat | 64 | fixedrepeat | 9.436 | 11.233 | 19.04% |
| first | S448-8 | 110202 | calibrated | 64 | fixedaxes | 9.768 | 14.170 | 45.07% |
| first | S448-8 | 110202 | direct256 | 64 | fixedaxes | 9.768 | 12.889 | 31.95% |
| first | S448-8 | 110202 | calrepeat | 64 | fixedrepeat | 10.295 | 12.721 | 23.57% |
| first | S448-8 | 110207 | direct256 | 64 | fixedaxes | 8.584 | 9.782 | 13.96% |
| first | S448-8 | 110207 | calrepeat | 64 | fixedrepeat | 8.189 | 9.782 | 19.46% |
| first | S448-8 | 110207 | directrepeat | 64 | fixedrepeat | 8.189 | 9.035 | 10.34% |
| first | S448-8 | 110208 | calibrated | 64 | fixedaxes | 11.887 | 14.118 | 18.77% |
| first | S448-8 | 110208 | direct256 | 64 | fixedaxes | 11.887 | 14.118 | 18.77% |
| first | S448-8 | 110208 | calrepeat | 64 | fixedrepeat | 12.001 | 14.016 | 16.79% |
| first | S448-8 | 110208 | directrepeat | 64 | fixedrepeat | 12.001 | 14.051 | 17.08% |
| first | S512-9 | 110201 | direct256 | 64 | fixedaxes | 8.199 | 9.648 | 17.67% |
| first | S512-9 | 110201 | directrepeat | 64 | fixedrepeat | 8.488 | 9.550 | 12.51% |
| first | S512-9 | 110202 | direct256 | 64 | fixedaxes | 12.556 | 15.038 | 19.77% |
| first | S512-9 | 110202 | directrepeat | 64 | fixedrepeat | 12.338 | 14.690 | 19.06% |
| first | S512-9 | 110203 | direct256 | 64 | fixedaxes | 11.940 | 15.113 | 26.57% |
| first | S512-9 | 110203 | directrepeat | 64 | fixedrepeat | 12.227 | 15.360 | 25.63% |
| first | S512-9 | 110205 | directrepeat | 64 | fixedrepeat | 8.453 | 9.768 | 15.56% |
| first | S512-9 | 110206 | directrepeat | 64 | fixedrepeat | 7.841 | 8.929 | 13.88% |
| first | S512-9 | 110207 | directrepeat | 64 | fixedrepeat | 8.726 | 10.051 | 15.18% |
| first | S576-10 | 110201 | direct256 | 64 | fixedaxes | 9.018 | 10.068 | 11.63% |
| first | S576-10 | 110201 | directrepeat | 64 | fixedrepeat | 9.263 | 10.368 | 11.93% |
| first | S576-10 | 110202 | direct256 | 64 | flex8 | 15.278 | 17.631 | 15.40% |
| first | S576-10 | 110202 | directrepeat | 64 | fixedrepeat | 13.547 | 14.992 | 10.67% |
| first | S576-10 | 110207 | direct256 | 64 | fixedaxes | 7.840 | 9.053 | 15.48% |
| first | S576-10 | 110207 | directrepeat | 64 | fixedrepeat | 7.779 | 9.184 | 18.06% |
| first | S576-10 | 110208 | direct256 | 64 | fixedaxes | 8.131 | 9.251 | 13.78% |
| first | S576-10 | 110208 | directrepeat | 64 | fixedrepeat | 8.095 | 8.969 | 10.80% |
| first | S639-11 | 110201 | calrepeat | 256 | fixedrepeat | 10.104 | 12.641 | 25.12% |
| first | S639-11 | 110201 | directrepeat | 128 | fixedrepeat | 10.104 | 11.896 | 17.74% |
| first | S639-11 | 110202 | calibrated | 256 | fixedaxes | 9.387 | 10.444 | 11.26% |
| first | S639-11 | 110203 | directrepeat | 128 | fixedrepeat | 10.772 | 12.614 | 17.09% |
| first | S639-11 | 110204 | calibrated | 128 | fixedaxes | 8.011 | 8.972 | 12.00% |
| first | S640-12 | 110202 | calibrated | 256 | fixedaxes | 12.753 | 14.985 | 17.50% |
| first | S672-13 | 110206 | calibrated | 256 | fixedaxes | 7.682 | 8.481 | 10.39% |
| first | S704-14 | 110203 | calrepeat | 256 | fixedrepeat | 10.832 | 12.971 | 19.76% |
| first | S704-14 | 110206 | calibrated | 256 | fixedaxes | 10.031 | 11.075 | 10.41% |
| first | S704-14 | 110206 | direct256 | 256 | fixedaxes | 10.031 | 11.218 | 11.84% |
| first | S736-15 | 110201 | calibrated | 256 | fixedaxes | 13.697 | 17.286 | 26.20% |
| first | S767-16 | 110203 | calibrated | 256 | fixedaxes | 15.540 | 18.169 | 16.92% |
| first | S767-16 | 110203 | direct256 | 256 | fixedaxes | 15.540 | 18.893 | 21.58% |
| first | S767-16 | 110203 | calrepeat | 256 | fixedrepeat | 16.002 | 17.765 | 11.02% |
| first | S767-16 | 110206 | direct256 | 256 | fixedaxes | 9.834 | 11.417 | 16.10% |
| second | S256-3 | 110202 | calibrated | 128 | fixedaxes | 7.790 | 8.877 | 13.95% |
| second | S256-3 | 110202 | direct256 | 128 | fixedaxes | 7.790 | 8.617 | 10.62% |
| second | S256-3 | 110202 | calrepeat | 128 | fixedrepeat | 7.582 | 8.773 | 15.70% |
| second | S256-3 | 110202 | directrepeat | 128 | fixedrepeat | 7.582 | 8.606 | 13.50% |
| second | S320-4 | 110204 | calibrated | 64 | fixedaxes | 7.865 | 8.882 | 12.93% |
| second | S320-4 | 110204 | direct256 | 64 | fixedaxes | 7.865 | 8.719 | 10.85% |
| second | S383-5 | 110207 | direct256 | 128 | fixedaxes | 8.407 | 9.471 | 12.65% |
| second | S383-5 | 110206 | calibrated | 128 | fixedaxes | 7.324 | 8.175 | 11.61% |
| second | S383-5 | 110206 | direct256 | 128 | fixedaxes | 7.324 | 8.101 | 10.60% |
| second | S383-5 | 110206 | calrepeat | 128 | fixedrepeat | 7.405 | 8.231 | 11.16% |
| second | S383-5 | 110204 | calibrated | 128 | fixedaxes | 7.843 | 8.942 | 14.01% |
| second | S383-5 | 110204 | direct256 | 128 | fixedaxes | 7.843 | 8.826 | 12.53% |
| second | S383-5 | 110204 | calrepeat | 128 | fixedrepeat | 7.822 | 8.900 | 13.79% |
| second | S383-5 | 110204 | directrepeat | 128 | fixedrepeat | 7.822 | 8.825 | 12.83% |
| second | S383-5 | 110202 | calrepeat | 128 | fixedrepeat | 7.535 | 8.342 | 10.71% |
| second | S383-5 | 110201 | calibrated | 128 | fixedaxes | 8.330 | 9.538 | 14.50% |
| second | S383-5 | 110201 | direct256 | 128 | fixedaxes | 8.330 | 9.445 | 13.39% |
| second | S383-5 | 110201 | calrepeat | 128 | fixedrepeat | 8.345 | 9.546 | 14.39% |
| second | S383-5 | 110201 | directrepeat | 128 | fixedrepeat | 8.345 | 9.402 | 12.66% |
| second | S384-6 | 110204 | calibrated | 128 | fixedaxes | 7.974 | 9.009 | 12.98% |
| second | S384-6 | 110204 | direct256 | 128 | fixedaxes | 7.974 | 8.887 | 11.45% |
| second | S384-6 | 110204 | calrepeat | 128 | fixedrepeat | 8.136 | 9.113 | 12.01% |
| second | S384-6 | 110202 | calibrated | 128 | fixedaxes | 7.469 | 8.402 | 12.50% |
| second | S384-6 | 110202 | direct256 | 128 | fixedaxes | 7.469 | 8.270 | 10.73% |
| second | S384-6 | 110202 | calrepeat | 128 | fixedrepeat | 7.440 | 8.360 | 12.37% |
| second | S384-6 | 110202 | directrepeat | 128 | fixedrepeat | 7.440 | 8.345 | 12.17% |
| second | S384-6 | 110201 | calibrated | 128 | fixedaxes | 8.316 | 9.503 | 14.28% |
| second | S384-6 | 110201 | direct256 | 128 | fixedaxes | 8.316 | 9.393 | 12.96% |
| second | S384-6 | 110201 | calrepeat | 128 | fixedrepeat | 8.293 | 9.496 | 14.50% |
| second | S384-6 | 110201 | directrepeat | 128 | fixedrepeat | 8.293 | 9.373 | 13.02% |
| second | S416-7 | 110201 | calrepeat | 64 | fixedrepeat | 9.339 | 10.307 | 10.36% |
| second | S448-8 | 110207 | calibrated | 128 | fixedaxes | 7.882 | 8.989 | 14.04% |
| second | S448-8 | 110207 | direct256 | 128 | fixedaxes | 7.882 | 8.717 | 10.59% |
| second | S448-8 | 110207 | calrepeat | 128 | fixedrepeat | 7.670 | 8.816 | 14.95% |
| second | S448-8 | 110207 | directrepeat | 128 | fixedrepeat | 7.670 | 8.616 | 12.33% |
| second | S448-8 | 110204 | direct256 | 128 | fixedaxes | 7.728 | 8.554 | 10.69% |
| second | S448-8 | 110204 | calrepeat | 128 | fixedrepeat | 7.762 | 8.677 | 11.79% |
| second | S448-8 | 110203 | calibrated | 128 | fixedaxes | 7.712 | 8.554 | 10.91% |
| second | S448-8 | 110203 | direct256 | 128 | fixedaxes | 7.712 | 8.839 | 14.61% |
| second | S448-8 | 110203 | calrepeat | 128 | fixedrepeat | 7.724 | 8.721 | 12.90% |
| second | S448-8 | 110203 | directrepeat | 128 | fixedrepeat | 7.724 | 8.790 | 13.79% |
| second | S448-8 | 110202 | calibrated | 128 | fixedaxes | 7.762 | 8.885 | 14.47% |
| second | S448-8 | 110202 | direct256 | 128 | fixedaxes | 7.762 | 8.778 | 13.08% |
| second | S448-8 | 110202 | calrepeat | 128 | fixedrepeat | 7.807 | 8.914 | 14.17% |
| second | S448-8 | 110202 | directrepeat | 128 | fixedrepeat | 7.807 | 8.771 | 12.34% |
| second | S448-8 | 110201 | calibrated | 128 | fixedaxes | 7.833 | 9.058 | 15.64% |
| second | S448-8 | 110201 | direct256 | 128 | fixedaxes | 7.833 | 8.919 | 13.87% |
| second | S448-8 | 110201 | calrepeat | 128 | fixedrepeat | 7.856 | 9.060 | 15.31% |
| second | S512-9 | 110207 | calibrated | 256 | flex8 | 6.705 | 7.480 | 11.56% |
| second | S512-9 | 110207 | calrepeat | 256 | flexrepeat | 6.686 | 7.452 | 11.46% |
| second | S512-9 | 110206 | direct256 | 128 | fixedaxes | 7.961 | 9.043 | 13.58% |
| second | S512-9 | 110206 | directrepeat | 128 | fixedrepeat | 7.968 | 8.972 | 12.61% |
| second | S512-9 | 110204 | direct256 | 128 | fixedaxes | 8.733 | 9.910 | 13.47% |
| second | S512-9 | 110204 | directrepeat | 128 | fixedrepeat | 8.755 | 9.847 | 12.47% |
| second | S512-9 | 110202 | direct256 | 128 | fixedaxes | 8.160 | 9.267 | 13.57% |
| second | S512-9 | 110202 | directrepeat | 128 | fixedrepeat | 8.151 | 9.142 | 12.17% |
| second | S512-9 | 110201 | direct256 | 128 | fixedaxes | 9.133 | 10.495 | 14.91% |
| second | S512-9 | 110201 | directrepeat | 128 | fixedrepeat | 9.142 | 10.455 | 14.37% |
| second | S576-10 | 110207 | direct256 | 64 | fixedaxes | 9.463 | 11.369 | 20.14% |
| second | S576-10 | 110207 | directrepeat | 64 | fixedrepeat | 9.550 | 11.307 | 18.40% |
| second | S576-10 | 110206 | direct256 | 64 | fixedaxes | 7.679 | 9.144 | 19.08% |
| second | S576-10 | 110206 | directrepeat | 64 | fixedrepeat | 7.665 | 9.137 | 19.20% |
| second | S576-10 | 110205 | direct256 | 64 | fixedaxes | 7.452 | 8.909 | 19.55% |
| second | S576-10 | 110205 | directrepeat | 64 | fixedrepeat | 7.557 | 8.872 | 17.41% |
| second | S576-10 | 110204 | direct256 | 64 | fixedaxes | 8.491 | 10.118 | 19.15% |
| second | S576-10 | 110204 | directrepeat | 64 | fixedrepeat | 8.538 | 10.162 | 19.02% |
| second | S576-10 | 110203 | direct256 | 64 | fixedaxes | 7.456 | 8.720 | 16.95% |
| second | S576-10 | 110203 | directrepeat | 64 | fixedrepeat | 7.355 | 8.759 | 19.10% |
| second | S576-10 | 110202 | direct256 | 64 | fixedaxes | 8.605 | 10.306 | 19.77% |
| second | S576-10 | 110202 | directrepeat | 64 | fixedrepeat | 8.607 | 10.312 | 19.81% |
| second | S576-10 | 110201 | direct256 | 64 | fixedaxes | 9.830 | 11.754 | 19.58% |
| second | S576-10 | 110201 | directrepeat | 64 | fixedrepeat | 9.813 | 11.789 | 20.14% |
| second | S639-11 | 110207 | direct256 | 64 | fixedaxes | 8.105 | 9.327 | 15.07% |
| second | S639-11 | 110207 | directrepeat | 64 | fixedrepeat | 8.005 | 9.304 | 16.22% |
| second | S639-11 | 110206 | direct256 | 64 | fixedaxes | 8.907 | 10.114 | 13.55% |
| second | S639-11 | 110206 | directrepeat | 64 | fixedrepeat | 8.767 | 10.094 | 15.15% |
| second | S639-11 | 110205 | direct256 | 64 | fixedaxes | 7.778 | 9.013 | 15.87% |
| second | S639-11 | 110205 | directrepeat | 64 | fixedrepeat | 7.711 | 9.023 | 17.01% |
| second | S639-11 | 110204 | direct256 | 64 | fixedaxes | 9.688 | 11.367 | 17.33% |
| second | S639-11 | 110204 | directrepeat | 64 | fixedrepeat | 9.702 | 11.300 | 16.47% |
| second | S639-11 | 110203 | direct256 | 64 | fixedaxes | 8.397 | 9.665 | 15.10% |
| second | S639-11 | 110203 | directrepeat | 64 | fixedrepeat | 8.320 | 9.601 | 15.39% |
| second | S639-11 | 110202 | direct256 | 64 | fixedaxes | 9.116 | 11.032 | 21.02% |
| second | S639-11 | 110202 | directrepeat | 64 | fixedrepeat | 9.265 | 10.963 | 18.33% |
| second | S639-11 | 110201 | direct256 | 64 | fixedaxes | 10.268 | 11.956 | 16.44% |
| second | S639-11 | 110201 | directrepeat | 64 | fixedrepeat | 10.258 | 11.889 | 15.90% |
| second | S640-12 | 110208 | calibrated | 256 | flex8 | 7.282 | 8.066 | 10.77% |
| second | S767-16 | 110201 | calibrated | 256 | fixedaxes | 12.126 | 13.367 | 10.23% |

## Transfer batches

Each entry averages eight fit medians. Q and L count scores at most five and 15. The last two columns count calibrated pairs within 10% of the faster matched control, out of eight. Repeats use the repeat controls.

| Run | Batch | Q | L | Changed | Flex8 | 128 | 256 | Direct | Cal | Direct rep | Cal rep | Inside | Rep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Pure slalom | 0 | 2048 | 0 | 19.391 | 18.461 | 17.442 | 17.428 | 17.614 | 17.034 | 18.092 | 8 | 6 |
| first | Half forks | 0 | 1024 | 0 | 13.144 | 12.700 | 12.371 | 12.783 | 12.918 | 12.515 | 12.926 | 4 | 4 |
| first | Low 64 | 64 | 1792 | 0 | 18.554 | 17.914 | 16.838 | 16.541 | 16.763 | 16.790 | 17.032 | 8 | 8 |
| first | Low 192 | 192 | 576 | 0 | 9.337 | 9.480 | 9.301 | 9.206 | 9.293 | 9.558 | 9.718 | 6 | 7 |
| first | Edge 255 | 255 | 1791 | 0 | 15.855 | 15.991 | 14.995 | 15.257 | 15.292 | 15.522 | 15.590 | 8 | 8 |
| first | Edge 256 | 255 | 1792 | 0 | 16.414 | 16.791 | 16.233 | 16.987 | 16.346 | 16.380 | 16.809 | 7 | 7 |
| first | Islands 448 | 448 | 1248 | 0 | 9.943 | 11.041 | 10.473 | 9.900 | 10.052 | 9.805 | 9.913 | 8 | 7 |
| first | Balanced | 1020 | 1536 | 0 | 9.794 | 11.242 | 11.001 | 9.882 | 9.944 | 9.756 | 10.022 | 8 | 7 |
| second | Pure slalom | 0 | 2048 | 0 | 18.630 | 18.212 | 17.966 | 17.877 | 18.089 | 18.066 | 17.951 | 8 | 8 |
| second | Half forks | 0 | 1024 | 0 | 12.719 | 11.542 | 11.203 | 11.051 | 11.084 | 11.098 | 11.067 | 8 | 8 |
| second | Low 64 | 64 | 1792 | 0 | 19.282 | 19.278 | 16.271 | 16.376 | 16.482 | 16.270 | 16.361 | 8 | 8 |
| second | Low 192 | 192 | 576 | 0 | 7.471 | 7.956 | 7.556 | 7.495 | 7.581 | 7.480 | 7.578 | 8 | 8 |
| second | Edge 255 | 255 | 1791 | 0 | 17.113 | 17.534 | 16.069 | 16.064 | 16.552 | 16.238 | 16.662 | 8 | 8 |
| second | Edge 256 | 256 | 1792 | 0 | 15.941 | 17.625 | 15.733 | 15.922 | 15.935 | 15.950 | 15.970 | 8 | 8 |
| second | Islands 448 | 448 | 1248 | 0 | 10.649 | 12.038 | 11.511 | 10.672 | 10.803 | 10.622 | 10.761 | 8 | 8 |
| second | Balanced | 1021 | 1536 | 0 | 11.299 | 13.155 | 12.502 | 11.282 | 11.346 | 11.321 | 11.304 | 8 | 8 |

### Transfer misses

| Run | Batch | Fit | Arm | GPU | Control | Best | Time | Excess |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| first | Pure slalom | 110202 | calrepeat | 256 | flexrepeat | 27.697 | 30.559 | 10.33% |
| first | Pure slalom | 110204 | calrepeat | 256 | fixedrepeat | 15.496 | 17.141 | 10.61% |
| first | Half forks | 110201 | calibrated | 256 | fixedaxes | 12.574 | 14.393 | 14.47% |
| first | Half forks | 110201 | direct256 | 256 | fixedaxes | 12.574 | 14.032 | 11.60% |
| first | Half forks | 110201 | calrepeat | 256 | fixedrepeat | 11.904 | 14.377 | 20.77% |
| first | Half forks | 110201 | directrepeat | 256 | fixedrepeat | 11.904 | 13.127 | 10.27% |
| first | Half forks | 110203 | calibrated | 256 | flex8 | 9.390 | 10.376 | 10.50% |
| first | Half forks | 110203 | direct256 | 256 | flex8 | 9.390 | 10.442 | 11.21% |
| first | Half forks | 110203 | calrepeat | 256 | flexrepeat | 9.408 | 10.434 | 10.91% |
| first | Half forks | 110204 | calibrated | 256 | flex8 | 9.247 | 10.506 | 13.61% |
| first | Half forks | 110204 | direct256 | 256 | flex8 | 9.247 | 10.604 | 14.67% |
| first | Half forks | 110204 | calrepeat | 256 | flexrepeat | 9.325 | 10.594 | 13.60% |
| first | Half forks | 110204 | directrepeat | 256 | flexrepeat | 9.325 | 10.708 | 14.82% |
| first | Half forks | 110205 | calibrated | 256 | flex8 | 8.853 | 10.646 | 20.25% |
| first | Half forks | 110205 | direct256 | 256 | flex8 | 8.853 | 10.577 | 19.47% |
| first | Half forks | 110205 | calrepeat | 256 | flexrepeat | 8.816 | 10.607 | 20.31% |
| first | Half forks | 110205 | directrepeat | 256 | flexrepeat | 8.816 | 10.469 | 18.76% |
| first | Low 192 | 110201 | calibrated | 192 | fixedaxes | 12.948 | 14.734 | 13.80% |
| first | Low 192 | 110201 | direct256 | 192 | fixedaxes | 12.948 | 14.622 | 12.93% |
| first | Low 192 | 110202 | calibrated | 192 | fixedaxes | 12.725 | 15.077 | 18.48% |
| first | Low 192 | 110202 | direct256 | 192 | fixedaxes | 12.725 | 14.998 | 17.85% |
| first | Low 192 | 110202 | calrepeat | 192 | flexrepeat | 13.902 | 16.085 | 15.70% |
| first | Edge 255 | 110201 | direct256 | 256 | fixedaxes | 19.664 | 21.667 | 10.19% |
| first | Edge 255 | 110201 | directrepeat | 256 | flexrepeat | 20.092 | 22.876 | 13.85% |
| first | Edge 256 | 110202 | calibrated | 256 | fixedaxes | 23.309 | 25.856 | 10.92% |
| first | Edge 256 | 110202 | direct256 | 256 | fixedaxes | 23.309 | 29.448 | 26.34% |
| first | Edge 256 | 110202 | calrepeat | 256 | fixedrepeat | 24.462 | 27.584 | 12.76% |
| first | Islands 448 | 110201 | calrepeat | 448 | flexrepeat | 10.409 | 11.466 | 10.16% |
| first | Balanced | 110201 | calrepeat | 512 | flexrepeat | 10.823 | 12.813 | 18.39% |

## Boundary batches

Each entry averages eight fit medians. Q and L count scores at most five and 15. The last two columns count calibrated pairs within 10% of the faster matched control, out of eight. Repeats use the repeat controls.

| Run | Batch | Q | L | Changed | Flex8 | 128 | 256 | Direct | Cal | Direct rep | Cal rep | Inside | Rep |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | Q127-511 | 127 | 639 | 0 | 9.504 | 9.255 | 8.810 | 9.434 | 9.545 | 9.647 | 9.804 | 5 | 4 |
| first | Q127-512a | 127 | 640 | 8 | 8.826 | 8.607 | 8.661 | 8.768 | 8.408 | 8.829 | 8.573 | 7 | 5 |
| first | Q127-512b | 127 | 640 | 8 | 9.773 | 9.294 | 9.197 | 9.658 | 8.959 | 9.619 | 9.160 | 7 | 8 |
| first | Q127-513 | 127 | 641 | 8 | 8.940 | 8.699 | 8.556 | 9.288 | 8.662 | 8.639 | 8.537 | 6 | 7 |
| first | Q128-511 | 128 | 639 | 0 | 11.181 | 10.626 | 10.124 | 10.805 | 10.585 | 10.710 | 10.641 | 7 | 6 |
| first | Q128-512a | 128 | 640 | 6 | 10.085 | 9.600 | 9.627 | 9.387 | 9.405 | 9.358 | 9.140 | 7 | 7 |
| first | Q128-512b | 128 | 640 | 6 | 10.139 | 10.248 | 9.659 | 10.101 | 10.162 | 9.863 | 9.973 | 5 | 6 |
| first | Q128-513 | 128 | 641 | 6 | 9.428 | 9.834 | 8.930 | 9.495 | 9.083 | 9.295 | 9.666 | 5 | 6 |
| second | Q127-511 | 127 | 639 | 0 | 8.101 | 8.015 | 7.705 | 8.145 | 8.308 | 8.084 | 8.293 | 4 | 4 |
| second | Q127-512a | 127 | 640 | 8 | 9.039 | 8.778 | 8.116 | 8.995 | 8.089 | 8.967 | 8.108 | 8 | 8 |
| second | Q127-512b | 127 | 640 | 8 | 9.376 | 9.122 | 8.399 | 9.338 | 8.378 | 9.318 | 8.442 | 8 | 7 |
| second | Q127-513 | 127 | 641 | 8 | 9.174 | 8.893 | 8.152 | 9.135 | 8.076 | 9.116 | 8.118 | 8 | 8 |
| second | Q128-511 | 128 | 639 | 0 | 8.574 | 8.634 | 7.928 | 8.594 | 8.752 | 8.565 | 8.780 | 2 | 2 |
| second | Q128-512a | 128 | 640 | 7 | 8.065 | 8.047 | 7.750 | 8.035 | 7.637 | 8.034 | 7.660 | 7 | 7 |
| second | Q128-512b | 128 | 640 | 7 | 8.531 | 8.511 | 7.861 | 8.503 | 7.912 | 8.489 | 7.853 | 8 | 8 |
| second | Q128-513 | 128 | 641 | 7 | 9.065 | 8.985 | 8.270 | 8.996 | 8.258 | 8.962 | 8.205 | 8 | 8 |

### Boundary misses

| Run | Batch | Fit | Arm | GPU | Control | Best | Time | Excess |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| first | Q127-511 | 110202 | calibrated | 64 | fixedaxes | 10.719 | 12.415 | 15.83% |
| first | Q127-511 | 110202 | direct256 | 64 | fixedaxes | 10.719 | 12.237 | 14.16% |
| first | Q127-511 | 110202 | calrepeat | 64 | fixedrepeat | 11.781 | 13.703 | 16.31% |
| first | Q127-511 | 110203 | calibrated | 64 | fixedaxes | 7.520 | 8.922 | 18.65% |
| first | Q127-511 | 110203 | direct256 | 64 | fixedaxes | 7.520 | 8.682 | 15.46% |
| first | Q127-511 | 110203 | calrepeat | 64 | fixedrepeat | 7.536 | 8.528 | 13.17% |
| first | Q127-511 | 110203 | directrepeat | 64 | fixedrepeat | 7.536 | 9.109 | 20.88% |
| first | Q127-511 | 110207 | calibrated | 64 | fixedaxes | 11.820 | 13.985 | 18.31% |
| first | Q127-511 | 110207 | direct256 | 64 | fixedaxes | 11.820 | 14.156 | 19.76% |
| first | Q127-511 | 110207 | calrepeat | 64 | fixedrepeat | 11.734 | 14.420 | 22.89% |
| first | Q127-511 | 110207 | directrepeat | 64 | fixedrepeat | 11.734 | 14.314 | 21.98% |
| first | Q127-511 | 110208 | calrepeat | 64 | fixedrepeat | 7.792 | 8.731 | 12.05% |
| first | Q127-511 | 110208 | directrepeat | 64 | fixedrepeat | 7.792 | 8.919 | 14.46% |
| first | Q127-512a | 110201 | direct256 | 64 | fixedaxes | 7.840 | 8.928 | 13.89% |
| first | Q127-512a | 110201 | directrepeat | 64 | fixedrepeat | 7.783 | 8.696 | 11.73% |
| first | Q127-512a | 110202 | calrepeat | 256 | fixedrepeat | 8.933 | 10.116 | 13.24% |
| first | Q127-512a | 110203 | calrepeat | 256 | flexrepeat | 6.781 | 7.590 | 11.94% |
| first | Q127-512a | 110205 | calibrated | 256 | flex8 | 6.977 | 7.776 | 11.45% |
| first | Q127-512a | 110205 | calrepeat | 256 | flexrepeat | 6.762 | 7.637 | 12.95% |
| first | Q127-512a | 110208 | direct256 | 64 | fixedaxes | 14.168 | 15.886 | 12.12% |
| first | Q127-512a | 110208 | directrepeat | 64 | fixedrepeat | 13.346 | 16.414 | 22.99% |
| first | Q127-512b | 110201 | direct256 | 64 | fixedaxes | 9.266 | 10.750 | 16.02% |
| first | Q127-512b | 110201 | directrepeat | 64 | fixedrepeat | 9.204 | 10.462 | 13.67% |
| first | Q127-512b | 110206 | calibrated | 128 | fixedaxes | 7.241 | 8.013 | 10.66% |
| first | Q127-512b | 110206 | direct256 | 64 | fixedaxes | 7.241 | 7.996 | 10.43% |
| first | Q127-512b | 110207 | direct256 | 64 | fixedaxes | 8.013 | 9.818 | 22.52% |
| first | Q127-512b | 110207 | directrepeat | 64 | fixedrepeat | 8.304 | 9.720 | 17.05% |
| first | Q127-513 | 110201 | calibrated | 256 | fixedaxes | 10.479 | 11.770 | 12.32% |
| first | Q127-513 | 110201 | direct256 | 64 | fixedaxes | 10.479 | 13.998 | 33.58% |
| first | Q127-513 | 110202 | direct256 | 64 | fixedaxes | 11.145 | 14.211 | 27.51% |
| first | Q127-513 | 110203 | calibrated | 256 | flex8 | 6.736 | 7.739 | 14.88% |
| first | Q127-513 | 110203 | calrepeat | 256 | flexrepeat | 6.919 | 7.819 | 13.01% |
| first | Q127-513 | 110208 | direct256 | 64 | fixedaxes | 8.480 | 9.464 | 11.61% |
| first | Q127-513 | 110208 | directrepeat | 64 | fixedrepeat | 8.211 | 9.325 | 13.57% |
| first | Q128-511 | 110201 | direct256 | 128 | fixedaxes | 17.093 | 20.150 | 17.89% |
| first | Q128-511 | 110203 | calibrated | 128 | fixedaxes | 12.926 | 14.984 | 15.92% |
| first | Q128-511 | 110203 | direct256 | 128 | fixedaxes | 12.926 | 15.524 | 20.10% |
| first | Q128-511 | 110206 | calrepeat | 128 | fixedrepeat | 9.446 | 10.452 | 10.65% |
| first | Q128-511 | 110207 | calrepeat | 128 | fixedrepeat | 8.955 | 9.996 | 11.63% |
| first | Q128-511 | 110207 | directrepeat | 128 | fixedrepeat | 8.955 | 10.076 | 12.53% |
| first | Q128-512a | 110201 | direct256 | 128 | fixedaxes | 7.785 | 8.678 | 11.46% |
| first | Q128-512a | 110204 | calibrated | 128 | fixedaxes | 8.119 | 9.195 | 13.25% |
| first | Q128-512a | 110205 | calrepeat | 256 | flexrepeat | 6.920 | 7.799 | 12.71% |
| first | Q128-512b | 110201 | direct256 | 128 | fixedaxes | 9.752 | 11.363 | 16.52% |
| first | Q128-512b | 110201 | directrepeat | 128 | fixedrepeat | 10.145 | 12.279 | 21.03% |
| first | Q128-512b | 110202 | calibrated | 256 | fixedaxes | 14.040 | 15.792 | 12.48% |
| first | Q128-512b | 110203 | calibrated | 256 | flex8 | 6.402 | 7.583 | 18.44% |
| first | Q128-512b | 110203 | calrepeat | 256 | flexrepeat | 6.575 | 7.629 | 16.03% |
| first | Q128-512b | 110205 | calibrated | 256 | flex8 | 6.528 | 7.780 | 19.16% |
| first | Q128-512b | 110205 | calrepeat | 256 | flexrepeat | 6.529 | 7.731 | 18.40% |
| first | Q128-512b | 110208 | direct256 | 128 | fixedaxes | 14.799 | 17.866 | 20.73% |
| first | Q128-513 | 110201 | calibrated | 256 | fixedaxes | 11.220 | 12.503 | 11.44% |
| first | Q128-513 | 110201 | direct256 | 128 | fixedaxes | 11.220 | 14.277 | 27.25% |
| first | Q128-513 | 110201 | calrepeat | 256 | fixedrepeat | 11.664 | 14.988 | 28.50% |
| first | Q128-513 | 110202 | directrepeat | 128 | fixedrepeat | 12.799 | 14.424 | 12.69% |
| first | Q128-513 | 110205 | calibrated | 256 | flex8 | 6.469 | 7.658 | 18.37% |
| first | Q128-513 | 110205 | calrepeat | 256 | flexrepeat | 6.493 | 7.761 | 19.52% |
| first | Q128-513 | 110206 | calibrated | 128 | fixedaxes | 7.929 | 9.089 | 14.63% |
| first | Q128-513 | 110206 | direct256 | 128 | fixedaxes | 7.929 | 9.262 | 16.81% |
| first | Q128-513 | 110207 | direct256 | 128 | fixedaxes | 7.388 | 8.220 | 11.26% |
| first | Q128-513 | 110207 | directrepeat | 128 | fixedrepeat | 7.463 | 8.409 | 12.67% |
| second | Q127-511 | 110204 | calibrated | 64 | fixedaxes | 7.763 | 9.137 | 17.70% |
| second | Q127-511 | 110204 | direct256 | 64 | fixedaxes | 7.763 | 8.810 | 13.48% |
| second | Q127-511 | 110204 | calrepeat | 64 | fixedrepeat | 7.906 | 9.104 | 15.15% |
| second | Q127-511 | 110203 | calibrated | 64 | fixedaxes | 7.294 | 8.163 | 11.91% |
| second | Q127-511 | 110203 | direct256 | 64 | fixedaxes | 7.294 | 8.076 | 10.72% |
| second | Q127-511 | 110203 | calrepeat | 64 | fixedrepeat | 7.390 | 8.145 | 10.23% |
| second | Q127-511 | 110202 | calibrated | 64 | fixedaxes | 8.081 | 9.537 | 18.02% |
| second | Q127-511 | 110202 | direct256 | 64 | fixedaxes | 8.081 | 9.421 | 16.59% |
| second | Q127-511 | 110202 | calrepeat | 64 | fixedrepeat | 8.125 | 9.519 | 17.14% |
| second | Q127-511 | 110202 | directrepeat | 64 | fixedrepeat | 8.125 | 9.412 | 15.84% |
| second | Q127-511 | 110201 | calibrated | 64 | fixedaxes | 8.285 | 9.526 | 14.98% |
| second | Q127-511 | 110201 | direct256 | 64 | fixedaxes | 8.285 | 9.176 | 10.76% |
| second | Q127-511 | 110201 | calrepeat | 64 | fixedrepeat | 8.071 | 9.567 | 18.53% |
| second | Q127-511 | 110201 | directrepeat | 64 | fixedrepeat | 8.071 | 9.007 | 11.60% |
| second | Q127-512a | 110207 | direct256 | 64 | fixedaxes | 9.127 | 10.621 | 16.38% |
| second | Q127-512a | 110207 | directrepeat | 64 | fixedrepeat | 9.120 | 10.378 | 13.79% |
| second | Q127-512a | 110204 | direct256 | 64 | fixedaxes | 8.008 | 9.296 | 16.08% |
| second | Q127-512a | 110204 | directrepeat | 64 | fixedrepeat | 8.002 | 9.140 | 14.22% |
| second | Q127-512a | 110203 | direct256 | 64 | fixedaxes | 8.162 | 9.556 | 17.08% |
| second | Q127-512a | 110203 | directrepeat | 64 | fixedrepeat | 8.169 | 9.547 | 16.87% |
| second | Q127-512a | 110202 | direct256 | 64 | fixedaxes | 8.284 | 9.599 | 15.87% |
| second | Q127-512a | 110202 | directrepeat | 64 | fixedrepeat | 8.531 | 9.599 | 12.52% |
| second | Q127-512a | 110201 | direct256 | 64 | fixedaxes | 8.301 | 9.776 | 17.76% |
| second | Q127-512a | 110201 | directrepeat | 64 | fixedrepeat | 8.306 | 9.759 | 17.49% |
| second | Q127-512b | 110206 | direct256 | 64 | fixedaxes | 8.838 | 10.366 | 17.28% |
| second | Q127-512b | 110206 | directrepeat | 64 | fixedrepeat | 8.840 | 10.370 | 17.31% |
| second | Q127-512b | 110205 | direct256 | 64 | fixedaxes | 8.273 | 9.255 | 11.88% |
| second | Q127-512b | 110205 | directrepeat | 64 | fixedrepeat | 8.220 | 9.257 | 12.61% |
| second | Q127-512b | 110204 | direct256 | 64 | fixedaxes | 9.581 | 11.295 | 17.89% |
| second | Q127-512b | 110204 | directrepeat | 64 | fixedrepeat | 9.619 | 11.282 | 17.28% |
| second | Q127-512b | 110203 | direct256 | 64 | fixedaxes | 8.148 | 9.607 | 17.91% |
| second | Q127-512b | 110203 | directrepeat | 64 | fixedrepeat | 8.183 | 9.486 | 15.93% |
| second | Q127-512b | 110202 | direct256 | 64 | fixedaxes | 8.151 | 9.507 | 16.62% |
| second | Q127-512b | 110202 | calrepeat | 256 | fixedrepeat | 8.198 | 9.047 | 10.36% |
| second | Q127-512b | 110202 | directrepeat | 64 | fixedrepeat | 8.198 | 9.507 | 15.96% |
| second | Q127-512b | 110201 | direct256 | 64 | fixedaxes | 9.253 | 10.839 | 17.14% |
| second | Q127-512b | 110201 | directrepeat | 64 | fixedrepeat | 9.271 | 10.850 | 17.02% |
| second | Q127-513 | 110207 | direct256 | 64 | fixedaxes | 8.848 | 10.316 | 16.58% |
| second | Q127-513 | 110207 | directrepeat | 64 | fixedrepeat | 8.850 | 10.262 | 15.96% |
| second | Q127-513 | 110206 | direct256 | 64 | fixedaxes | 7.374 | 8.508 | 15.38% |
| second | Q127-513 | 110206 | directrepeat | 64 | fixedrepeat | 7.347 | 8.509 | 15.81% |
| second | Q127-513 | 110205 | direct256 | 64 | fixedaxes | 8.392 | 9.757 | 16.27% |
| second | Q127-513 | 110205 | directrepeat | 64 | fixedrepeat | 8.309 | 9.730 | 17.11% |
| second | Q127-513 | 110204 | direct256 | 64 | fixedaxes | 7.932 | 9.301 | 17.26% |
| second | Q127-513 | 110204 | directrepeat | 64 | fixedrepeat | 7.845 | 9.273 | 18.21% |
| second | Q127-513 | 110203 | directrepeat | 64 | fixedrepeat | 7.319 | 8.082 | 10.41% |
| second | Q127-513 | 110202 | direct256 | 64 | fixedaxes | 8.199 | 9.477 | 15.58% |
| second | Q127-513 | 110202 | directrepeat | 64 | fixedrepeat | 8.140 | 9.513 | 16.86% |
| second | Q127-513 | 110201 | direct256 | 64 | fixedaxes | 9.335 | 10.836 | 16.08% |
| second | Q127-513 | 110201 | directrepeat | 64 | fixedrepeat | 9.354 | 10.796 | 15.41% |
| second | Q128-511 | 110207 | calibrated | 128 | fixedaxes | 7.457 | 8.469 | 13.57% |
| second | Q128-511 | 110207 | direct256 | 128 | fixedaxes | 7.457 | 8.323 | 11.62% |
| second | Q128-511 | 110207 | calrepeat | 128 | fixedrepeat | 7.439 | 8.664 | 16.46% |
| second | Q128-511 | 110207 | directrepeat | 128 | fixedrepeat | 7.439 | 8.237 | 10.73% |
| second | Q128-511 | 110206 | calibrated | 128 | fixedaxes | 7.906 | 9.071 | 14.73% |
| second | Q128-511 | 110206 | direct256 | 128 | fixedaxes | 7.906 | 8.994 | 13.77% |
| second | Q128-511 | 110206 | calrepeat | 128 | fixedrepeat | 7.888 | 9.117 | 15.57% |
| second | Q128-511 | 110206 | directrepeat | 128 | fixedrepeat | 7.888 | 8.944 | 13.38% |
| second | Q128-511 | 110204 | calibrated | 128 | fixedaxes | 7.417 | 8.580 | 15.68% |
| second | Q128-511 | 110204 | direct256 | 128 | fixedaxes | 7.417 | 8.451 | 13.93% |
| second | Q128-511 | 110204 | calrepeat | 128 | fixedrepeat | 7.507 | 8.539 | 13.74% |
| second | Q128-511 | 110204 | directrepeat | 128 | fixedrepeat | 7.507 | 8.412 | 12.04% |
| second | Q128-511 | 110203 | calibrated | 128 | fixedaxes | 7.804 | 8.640 | 10.70% |
| second | Q128-511 | 110203 | calrepeat | 128 | fixedrepeat | 7.754 | 8.611 | 11.05% |
| second | Q128-511 | 110203 | directrepeat | 128 | fixedrepeat | 7.754 | 8.540 | 10.13% |
| second | Q128-511 | 110202 | calibrated | 128 | fixedaxes | 8.125 | 9.357 | 15.16% |
| second | Q128-511 | 110202 | direct256 | 128 | fixedaxes | 8.125 | 9.271 | 14.10% |
| second | Q128-511 | 110202 | calrepeat | 128 | fixedrepeat | 8.109 | 9.378 | 15.64% |
| second | Q128-511 | 110202 | directrepeat | 128 | fixedrepeat | 8.109 | 9.201 | 13.45% |
| second | Q128-511 | 110201 | calibrated | 128 | fixedaxes | 9.228 | 10.581 | 14.66% |
| second | Q128-511 | 110201 | direct256 | 128 | fixedaxes | 9.228 | 10.476 | 13.53% |
| second | Q128-511 | 110201 | calrepeat | 128 | fixedrepeat | 9.185 | 10.583 | 15.22% |
| second | Q128-511 | 110201 | directrepeat | 128 | fixedrepeat | 9.185 | 10.453 | 13.81% |
| second | Q128-512a | 110207 | calibrated | 256 | flex8 | 6.554 | 7.391 | 12.77% |
| second | Q128-512a | 110207 | calrepeat | 256 | flexrepeat | 6.461 | 7.456 | 15.39% |
| second | Q128-512a | 110204 | direct256 | 128 | fixedaxes | 8.280 | 9.109 | 10.02% |
| second | Q128-512a | 110204 | directrepeat | 128 | fixedrepeat | 7.999 | 9.111 | 13.91% |
| second | Q128-512a | 110202 | direct256 | 128 | fixedaxes | 8.064 | 9.171 | 13.72% |
| second | Q128-512a | 110202 | directrepeat | 128 | fixedrepeat | 8.122 | 9.199 | 13.26% |
| second | Q128-512a | 110201 | direct256 | 128 | fixedaxes | 8.317 | 9.502 | 14.24% |
| second | Q128-512a | 110201 | directrepeat | 128 | fixedrepeat | 8.291 | 9.507 | 14.68% |
| second | Q128-512b | 110207 | direct256 | 128 | fixedaxes | 8.726 | 9.864 | 13.04% |
| second | Q128-512b | 110207 | directrepeat | 128 | fixedrepeat | 8.733 | 9.831 | 12.56% |
| second | Q128-512b | 110206 | direct256 | 128 | fixedaxes | 7.412 | 8.270 | 11.58% |
| second | Q128-512b | 110202 | direct256 | 128 | fixedaxes | 8.116 | 9.279 | 14.34% |
| second | Q128-512b | 110202 | directrepeat | 128 | fixedrepeat | 8.127 | 9.263 | 13.97% |
| second | Q128-512b | 110201 | direct256 | 128 | fixedaxes | 8.327 | 9.499 | 14.09% |
| second | Q128-512b | 110201 | directrepeat | 128 | fixedrepeat | 8.314 | 9.445 | 13.60% |
| second | Q128-513 | 110206 | direct256 | 128 | fixedaxes | 7.868 | 8.952 | 13.79% |
| second | Q128-513 | 110206 | directrepeat | 128 | fixedrepeat | 7.958 | 8.953 | 12.51% |
| second | Q128-513 | 110205 | direct256 | 128 | fixedaxes | 8.950 | 10.333 | 15.46% |
| second | Q128-513 | 110205 | directrepeat | 128 | fixedrepeat | 9.080 | 10.030 | 10.46% |
| second | Q128-513 | 110204 | directrepeat | 128 | fixedrepeat | 8.814 | 9.964 | 13.05% |
| second | Q128-513 | 110202 | direct256 | 128 | fixedaxes | 8.103 | 9.162 | 13.07% |
| second | Q128-513 | 110202 | directrepeat | 128 | fixedrepeat | 8.091 | 9.191 | 13.60% |
| second | Q128-513 | 110201 | direct256 | 128 | fixedaxes | 9.231 | 10.561 | 14.40% |
| second | Q128-513 | 110201 | directrepeat | 128 | fixedrepeat | 9.301 | 10.520 | 13.10% |
