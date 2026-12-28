# D3.0 · CPU queue order improved the live GPU dispatcher

**Order8 used the same GPU assignments as Switch8 and finished faster in 162 of 192 main comparisons.** It averaged 8.94 ms per request, saving 3.45% against Switch8, 5.84% against Flex8 and 5.57% against Fixed256. All twelve main mixtures benefited on average when pooled across sessions.

**Neither candidate passed the full main test.** Order8 missed the 10% limit three times in the first session and passed all 96 pairs in the second. Switch8 missed 15 times on the main sweep. It did pass the separate transfer test in both sessions, with 128/128 inside the limit. Order8 had one transfer miss.

[Interactive results](results.html) · [Protocol](protocol.md) · [Summary JSON](summary.json) · [First recording](first.json) · [Second recording](second.json) · [Measurement code](../../code/scripts/d30/) · [Tests](../../code/tests/test_d30.py)

Download the HTML and open it locally. Try S895 and S896 with the same model fit. Inspect how the assigned GPU share changes and compare the two CPU orders. At the bottom, switch between the original and repeated control calls to see all eight rounds behind a median.

## The registered test

The [D2.9 estimate](../d29/prediction.md) reused the timing of the selected control. In D3.0 each candidate makes its own decision and runs the entire request. One comparison fixes a session, shuffled batch and model fit. Each policy gets the median of eight calls. Pass criteria require a lower mean than **both** original controls in each session and at most 10% more time than the faster one in **every** comparison. Transfer is scored separately. The repeated controls do not affect these decisions.

| Group | Session | Rule | Rule ms | Flex8 | Fixed256 | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | Switch8 | 9.319 | 9.576 | 9.416 | 86/96 | 16.57% |
| Main | First | Order8 | 8.965 | 9.576 | 9.416 | 93/96 | 12.85% |
| Main | Second | Switch8 | 9.193 | 9.407 | 9.512 | 91/96 | 16.51% |
| Main | Second | Order8 | 8.909 | 9.407 | 9.512 | 96/96 | 9.43% |
| Transfer | First | Switch8 | 11.506 | 11.939 | 11.884 | 64/64 | 8.37% |
| Transfer | First | Order8 | 11.364 | 11.939 | 11.884 | 64/64 | 8.62% |
| Transfer | Second | Switch8 | 11.112 | 11.488 | 11.412 | 64/64 | 6.82% |
| Transfer | Second | Order8 | 11.045 | 11.488 | 11.412 | 63/64 | 10.70% |

The last column is the largest slowdown against the faster original control. We use integer doubled medians for strict wins and the thresholds before rounding. Every comparison has equal weight. Time saved is one minus the ratio of means. These are descriptive results on one Apple M4 Pro. The eight model fits share the layouts of a batch.

## What changed

Each request contains 2,048 shuffled 33×33 mazes plus 128 shuffled 65×65 mazes. Eight CPU workers start the large cases first. For every small grid, a native scan counts sampled rows and columns whose four sampled cells are all walls. Let Q be the number of small grids scoring at most five and L the number scoring at most 15. Family, label, path length and timing information are unavailable to the dispatcher.

- **Flex8** sends the qualifying count Q to Metal rounded down to a multiple of 64 and capped at 512. **Fixed256** always sends 256. Both take the lowest scores first, preserving input order for ties.
- **Switch8**, the primary candidate, uses Fixed256 when Q < 256 and L ≥ 1,024. It uses Flex8 otherwise. The CPU takes the remaining small mazes in input order.
- **Order8**, the prespecified secondary candidate, uses the identical ordered GPU selection. It groups the remaining small CPU cases by estimated work, with scores 6–15 first, then 0–5, then 16–50. The [protocol](protocol.md) gives the rationale from earlier measurements. It keeps input order within groups and restores the original output order.
- **FlexRepeat** and **FixedRepeat** are additional independent calls to the original implementations at other positions in each timing round. **CPU8** uses only the CPU with contiguous shards. **Metal** runs both sizes entirely on the GPU.

The caller clock includes selection, sorting, output allocation, transfers, solving, waiting and reassembly. The first recording spent 0.188 ms on average selecting for Switch8 and 0.222 ms for Order8 on the main sweep. In the second those figures were 0.184 and 0.224 ms. Selection overlaps large CPU tiles.

### Effect of ordering the CPU work

Order8 beat Switch8 on **83/96** main pairs in session one and **79/96** in session two. It saved 3.80% and 3.09% respectively. Its mean time also beat the per-pair faster original by 1.15% and 0.71%, and the faster repeated control by 0.61% and 1.18%. This is a small average advantage over choosing perfectly between the two existing controls. It does not ensure a win on each pair. Order8 beat the faster original outright in 118/192.

The effect was smaller on transfer. Order8 saved 0.92% against Switch8 and won 75/128. The lone transfer miss was Half forks, fit 110206, in the second session. Order8 and Fixed256 chose the same GPU cases and Order8 took 10.70% longer. We measured end-to-end times without per-worker traces, so we cannot attribute that miss to a specific queue delay.

## Locating the crossover

S counts slaloms in a main batch. All twelve batches hold 64 islands and 64 rooms constant and fill the remaining small slots with forks. Comparing the original controls on these measured points shows three regions.

- At S128 and S512, Fixed256 won **0/32** against Flex8.
- From S576 through S768, it won **39/64**. At S768 specifically it went from 8/8 in the first session to 1/8 in the second.
- At S832 and above, it won **93/96** and saved 6.99% on average. The live switch waited until S896. At S895, Q was 127 and L was 1,023, so the GPU received 64 cases. At S896, Q was 128 and L was 1,024 and the GPU received 256. These are independently generated layouts, so the comparison cannot isolate the cost of changing one maze.

In the following table, each row covers 16 pairs across two sessions. The four timing columns are mean milliseconds per request. Fixed wins counts victories over Flex8. Positive percentages indicate time saved by the first named policy. The last eight rows are the transfer test.

| Batch | Flex8 | Fixed256 | Switch8 | Order8 | Fixed wins | Fixed vs Flex | Order vs Switch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S128 | 5.510 | 9.044 | 5.523 | 5.373 | 0 | -64.15% | 2.72% |
| S512 | 8.124 | 9.038 | 8.184 | 7.735 | 0 | -11.26% | 5.48% |
| S576 | 8.133 | 7.968 | 8.143 | 7.676 | 11 | 2.02% | 5.74% |
| S640 | 8.703 | 8.830 | 8.749 | 8.210 | 8 | -1.46% | 6.16% |
| S704 | 8.820 | 8.698 | 8.916 | 8.574 | 11 | 1.39% | 3.83% |
| S768 | 9.330 | 9.277 | 9.484 | 9.026 | 9 | 0.57% | 4.82% |
| S832 | 9.597 | 8.871 | 9.590 | 9.479 | 16 | 7.56% | 1.16% |
| S895 | 10.616 | 9.861 | 10.528 | 9.871 | 14 | 7.10% | 6.24% |
| S896 | 9.996 | 9.240 | 9.199 | 8.970 | 16 | 7.57% | 2.49% |
| S897 | 10.189 | 9.510 | 9.300 | 9.201 | 15 | 6.67% | 1.06% |
| S960 | 10.279 | 9.464 | 9.564 | 9.247 | 16 | 7.93% | 3.32% |
| S1792 | 14.598 | 13.765 | 13.894 | 13.877 | 16 | 5.71% | 0.12% |
| Pure slalom | 15.803 | 14.449 | 14.558 | 14.507 | 16 | 8.57% | 0.35% |
| Half forks | 10.420 | 9.902 | 9.791 | 9.890 | 13 | 4.97% | -1.01% |
| Low 64 | 14.713 | 13.530 | 13.610 | 13.693 | 16 | 8.04% | -0.61% |
| Low 192 | 7.049 | 7.976 | 7.047 | 6.751 | 1 | -13.15% | 4.20% |
| Edge 255 | 13.721 | 13.465 | 13.345 | 13.421 | 11 | 1.86% | -0.56% |
| Edge 256 | 13.439 | 13.566 | 13.461 | 13.475 | 5 | -0.95% | -0.11% |
| Islands 448 | 9.235 | 10.031 | 9.298 | 9.005 | 0 | -8.62% | 3.15% |
| Balanced | 9.329 | 10.265 | 9.361 | 8.892 | 0 | -10.03% | 5.01% |

## Choice cost and live timing

For each pair, compare the faster original time to the original time for the branch Switch8 selected. This difference is the choice gap. Subtracting the selected original's time from the live Switch8 time gives the live gap. It includes the cost difference between implementations and timing variation. It can be negative. The two gaps add to the observed difference against the faster original.

| Group | Session | Correct | Proxy within | Winner flips | Faster ms | Chosen ms | Switch8 ms | Choice gap | Live gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 57 | 89 | 10 | 9.069 | 9.311 | 9.319 | 0.242 | 0.008 |
| Main | Second | 65 | 92 | 16 | 8.973 | 9.157 | 9.193 | 0.185 | 0.036 |
| Main | Combined | 122 | 181 | 26 | 9.021 | 9.234 | 9.256 | 0.213 | 0.022 |
| Transfer | First | 57 | 64 | 8 | 11.509 | 11.523 | 11.506 | 0.014 | -0.017 |
| Transfer | Second | 57 | 64 | 11 | 11.050 | 11.076 | 11.112 | 0.026 | 0.036 |
| Transfer | Combined | 114 | 128 | 19 | 11.280 | 11.300 | 11.309 | 0.020 | 0.009 |

Correct counts choices matching the faster original. Proxy within counts how often the selected original timing was inside the limit. Winner flips counts how often the two repeats reversed the originals' ranking. Times and gaps are milliseconds. Main sessions each contain 96 pairs and transfer sessions each contain 64.

On the main sweep, the average gap from choosing the slower branch (0.213 ms) was much larger than the observed gap between live and selected time (0.022 ms). On transfer these gaps were 0.020 and 0.009 ms. Switch8 selected the faster original in 114/128 transfer pairs and met the 10% limit in all 128.

## How repeatable were the controls?

Each repeat used the same assignment and implementation as its original. Mean change is the ratio of the two means minus one, positive when the repeat took longer. Median and maximum absolute changes use the original as denominator within each pair. Both threshold columns use strict inequalities.

| Group | Session | Control | Mean change | Median absolute | >10% slower | >10% faster | Max absolute |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | Flex8 | 0.58% | 1.52% | 0 | 0 | 9.83% |
| Main | First | Fixed256 | -0.17% | 2.23% | 2 | 1 | 11.23% |
| Main | Second | Flex8 | 0.07% | 1.68% | 0 | 0 | 8.99% |
| Main | Second | Fixed256 | 0.43% | 2.98% | 3 | 4 | 16.10% |
| Main | Combined | Flex8 | 0.33% | 1.65% | 0 | 0 | 9.83% |
| Main | Combined | Fixed256 | 0.13% | 2.53% | 5 | 5 | 16.10% |
| Transfer | First | Flex8 | 0.21% | 1.72% | 0 | 0 | 6.52% |
| Transfer | First | Fixed256 | -0.42% | 2.05% | 1 | 0 | 12.38% |
| Transfer | Second | Flex8 | 1.22% | 1.76% | 1 | 0 | 11.18% |
| Transfer | Second | Fixed256 | 0.26% | 2.03% | 1 | 1 | 11.09% |
| Transfer | Combined | Flex8 | 0.71% | 1.75% | 1 | 0 | 11.18% |
| Transfer | Combined | Fixed256 | -0.09% | 2.05% | 2 | 1 | 12.38% |

The faster control changed in 26/192 main pairs and 19/128 transfer pairs on repetition. Variation matters even on identical assignments. Flex8 had no main repeat over 10% in either direction, while Fixed256 had ten. We kept the original limits and observations.

### Every repeat difference larger than 10%

| Session | Batch | Fit | Control | Original ms | Repeat ms | Change |
| --- | --- | --- | --- | ---: | ---: | ---: |
| First | S640 | 110201 | Fixed256 | 7.601 | 8.397 | 10.48% |
| First | S512 | 110203 | Fixed256 | 8.166 | 9.084 | 11.23% |
| First | S512 | 110204 | Fixed256 | 9.923 | 8.866 | -10.66% |
| Second | S768 | 110208 | Fixed256 | 10.682 | 9.343 | -12.54% |
| Second | S576 | 110207 | Fixed256 | 8.141 | 6.830 | -16.10% |
| Second | S768 | 110206 | Fixed256 | 8.999 | 9.990 | 11.01% |
| Second | S768 | 110205 | Fixed256 | 11.356 | 10.179 | -10.36% |
| Second | S128 | 110204 | Fixed256 | 9.074 | 10.054 | 10.80% |
| Second | S768 | 110202 | Fixed256 | 9.956 | 8.949 | -10.11% |
| Second | S512 | 110201 | Fixed256 | 8.442 | 9.577 | 13.44% |
| First | Low 192 | 110206 | Fixed256 | 7.488 | 8.415 | 12.38% |
| Second | Islands 448 | 110205 | Flex8 | 9.601 | 10.675 | 11.18% |
| Second | Low 192 | 110208 | Fixed256 | 8.763 | 7.883 | -10.05% |
| Second | Low 192 | 110204 | Fixed256 | 7.754 | 8.614 | 11.09% |

## Earlier cutoff prediction

During the first session we [recorded a separate prediction](prediction.md) at [d49ffae](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/commit/d49ffae) before starting the second. Keep Q < 256 but lower the L threshold to 768. Use the **repeat** time for whichever control the threshold selects, and compare that with the **originals**. No live policy used the lower threshold. The estimates omit the new decision cost and do not apply Order8's CPU ordering.

| Group | Session | Cutoff | Correct | Estimate ms | vs Flex8 | vs Fixed256 | Within 10% | Worst | Improved / changed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 1024 | 57 | 9.303 | 2.85% | 1.20% | 85 | 15.22% | — |
| Main | First | 768 | 85 | 9.096 | 5.01% | 3.40% | 95 | 10.48% | 31/40 |
| Main | Second | 1024 | 65 | 9.145 | 2.78% | 3.85% | 93 | 12.87% | — |
| Main | Second | 768 | 73 | 9.133 | 2.91% | 3.98% | 91 | 18.89% | 23/40 |
| Transfer | First | 1024 | 57 | 11.508 | 3.61% | 3.16% | 64 | 8.66% | — |
| Transfer | First | 768 | 57 | 11.508 | 3.61% | 3.16% | 64 | 8.66% | — |
| Transfer | Second | 1024 | 57 | 11.177 | 2.71% | 2.06% | 63 | 11.18% | — |
| Transfer | Second | 768 | 57 | 11.177 | 2.71% | 2.06% | 63 | 11.18% | — |

Only the second session tests this prediction prospectively. Agreement improved from 65 to 73 of 96 main pairs, but the number inside the limit dropped from 93 to 91. The worst slowdown increased from 12.87% to 18.89%. The earlier rule changed 40 decisions and improved repeat time in 23. It made no changes on transfer. This evidence does not support adopting the 768 cutoff.

## Next test

For D3.1, apply the same CPU ordering to **both** Flex8 and Fixed256 before testing another switching rule. This would isolate whether choosing the GPU allocation adds value once CPU scheduling is shared. Retain Switch8 and Order8, repeat both ordered controls, and concentrate fresh mixtures around S768–S896. The observed 93/96 result above S832 is exploratory and needs independent validation.

## Full comparisons

Each main row covers 192 pairs and each transfer row covers 128. Faster original and faster repeat use the per-pair minimum of their two timings. Worst gives the largest relative increase, so a negative value means even the least favorable pair saved time. Wins and savings of at least 10% are separate from the 10% slowdown limit.

| Group | Rule | Control | Time saved | Wins | ≥10% saved | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | Switch8 | Faster original | -2.61% | 54 | 0 | 177 | 16.57% |
| Main | Switch8 | Flex8 | 2.48% | 122 | 11 | 191 | 14.55% |
| Main | Switch8 | Fixed256 | 2.19% | 83 | 33 | 177 | 16.57% |
| Main | Switch8 | Faster repeat | -2.65% | 60 | 0 | 179 | 21.68% |
| Main | Switch8 | CPU8 | 13.39% | 192 | 130 | 192 | -1.47% |
| Main | Switch8 | Metal | 77.21% | 192 | 192 | 192 | -63.22% |
| Main | Switch8 | Order8 | -3.57% | 30 | 0 | 184 | 19.20% |
| Main | Order8 | Faster original | 0.93% | 118 | 2 | 189 | 12.85% |
| Main | Order8 | Flex8 | 5.84% | 176 | 27 | 192 | 9.08% |
| Main | Order8 | Fixed256 | 5.57% | 125 | 41 | 189 | 12.85% |
| Main | Order8 | Faster repeat | 0.90% | 115 | 0 | 188 | 13.90% |
| Main | Order8 | CPU8 | 16.38% | 192 | 175 | 192 | -8.04% |
| Main | Order8 | Metal | 77.99% | 192 | 192 | 192 | -62.85% |
| Main | Order8 | Switch8 | 3.45% | 162 | 3 | 192 | 9.46% |
| Transfer | Switch8 | Faster original | -0.26% | 55 | 0 | 128 | 8.37% |
| Transfer | Switch8 | Flex8 | 3.45% | 86 | 5 | 128 | 5.61% |
| Transfer | Switch8 | Fixed256 | 2.91% | 90 | 17 | 128 | 8.37% |
| Transfer | Switch8 | Faster repeat | -0.07% | 62 | 0 | 128 | 7.70% |
| Transfer | Switch8 | CPU8 | 14.82% | 128 | 112 | 128 | -4.71% |
| Transfer | Switch8 | Metal | 72.84% | 128 | 128 | 128 | -59.78% |
| Transfer | Switch8 | Order8 | -0.93% | 53 | 1 | 128 | 9.74% |
| Transfer | Order8 | Faster original | 0.67% | 76 | 0 | 127 | 10.70% |
| Transfer | Order8 | Flex8 | 4.35% | 111 | 8 | 128 | 6.43% |
| Transfer | Order8 | Fixed256 | 3.81% | 85 | 40 | 127 | 10.70% |
| Transfer | Order8 | Faster repeat | 0.86% | 79 | 0 | 127 | 14.26% |
| Transfer | Order8 | CPU8 | 15.61% | 128 | 111 | 128 | -3.67% |
| Transfer | Order8 | Metal | 73.09% | 128 | 128 | 128 | -62.22% |
| Transfer | Order8 | Switch8 | 0.92% | 75 | 0 | 127 | 14.07% |

### Every candidate miss

GPU assignment compares the ordered GPU indices to the faster original. All 18 main misses used a different assignment. The transfer miss used the same one.

| Session | Batch | Fit | Rule | Faster control | Rule ms | Control ms | Slowdown | GPU assignment |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| First | S832 | 110201 | Switch8 | Fixed256 | 9.006 | 8.010 | 12.43% | Different |
| First | S832 | 110202 | Switch8 | Fixed256 | 10.318 | 9.365 | 10.17% | Different |
| First | S768 | 110203 | Switch8 | Fixed256 | 9.464 | 8.527 | 10.98% | Different |
| First | S895 | 110204 | Switch8 | Fixed256 | 11.161 | 10.134 | 10.14% | Different |
| First | S768 | 110204 | Switch8 | Fixed256 | 9.926 | 9.005 | 10.22% | Different |
| First | S768 | 110205 | Switch8 | Fixed256 | 10.166 | 9.082 | 11.94% | Different |
| First | S832 | 110206 | Switch8 | Fixed256 | 10.504 | 9.121 | 15.16% | Different |
| First | S768 | 110206 | Switch8 | Fixed256 | 9.512 | 8.322 | 14.30% | Different |
| First | S768 | 110208 | Switch8 | Fixed256 | 9.612 | 8.431 | 14.01% | Different |
| First | S640 | 110208 | Switch8 | Fixed256 | 10.167 | 8.722 | 16.57% | Different |
| First | S832 | 110202 | Order8 | Fixed256 | 10.542 | 9.365 | 12.56% | Different |
| First | S832 | 110205 | Order8 | Fixed256 | 10.400 | 9.224 | 12.74% | Different |
| First | S768 | 110206 | Order8 | Fixed256 | 9.391 | 8.322 | 12.85% | Different |
| Second | S832 | 110205 | Switch8 | Fixed256 | 10.283 | 9.246 | 11.21% | Different |
| Second | S895 | 110204 | Switch8 | Fixed256 | 11.799 | 10.127 | 16.51% | Different |
| Second | S576 | 110204 | Switch8 | Fixed256 | 8.866 | 8.026 | 10.46% | Different |
| Second | S895 | 110203 | Switch8 | Fixed256 | 10.553 | 9.384 | 12.45% | Different |
| Second | S895 | 110202 | Switch8 | Fixed256 | 10.153 | 8.938 | 13.60% | Different |
| Second | Half forks | 110206 | Order8 | Fixed256 | 10.004 | 9.037 | 10.70% | Same |

### Batch records

Q counts scores ≤5 and L counts scores ≤15. GPU is the number of small mazes sent to Metal by both live candidates. Times are milliseconds, mean ± sample SD across the eight fit medians.

| Session | Batch | Q | L | Branch | GPU | Flex8 | Fixed256 | Switch8 | Order8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 256 | Flex8 | 128 | 5.40 ± 0.35 | 8.30 ± 0.23 | 5.45 ± 0.55 | 5.33 ± 0.57 |
| First | S512 | 127 | 640 | Flex8 | 64 | 8.08 ± 0.38 | 9.10 ± 0.61 | 8.21 ± 0.45 | 7.72 ± 0.37 |
| First | S576 | 128 | 704 | Flex8 | 128 | 8.29 ± 0.37 | 8.08 ± 0.30 | 8.33 ± 0.39 | 7.81 ± 0.36 |
| First | S640 | 128 | 768 | Flex8 | 128 | 8.41 ± 0.47 | 8.27 ± 0.40 | 8.59 ± 0.72 | 7.94 ± 0.47 |
| First | S704 | 127 | 832 | Flex8 | 64 | 9.17 ± 0.36 | 9.06 ± 0.26 | 9.19 ± 0.38 | 8.80 ± 0.45 |
| First | S768 | 128 | 896 | Flex8 | 128 | 9.18 ± 0.42 | 8.51 ± 0.35 | 9.35 ± 0.58 | 8.94 ± 0.45 |
| First | S832 | 128 | 960 | Flex8 | 128 | 9.74 ± 0.64 | 8.99 ± 0.48 | 9.73 ± 0.65 | 9.57 ± 0.68 |
| First | S895 | 127 | 1023 | Flex8 | 64 | 10.76 ± 1.03 | 9.97 ± 0.55 | 10.52 ± 0.70 | 10.06 ± 0.66 |
| First | S896 | 128 | 1024 | Fixed256 | 256 | 10.26 ± 0.58 | 9.43 ± 0.53 | 9.38 ± 0.40 | 9.10 ± 0.45 |
| First | S897 | 128 | 1025 | Fixed256 | 256 | 10.43 ± 0.66 | 9.72 ± 0.76 | 9.44 ± 0.62 | 9.23 ± 0.52 |
| First | S960 | 128 | 1088 | Fixed256 | 256 | 10.27 ± 0.37 | 9.40 ± 0.39 | 9.46 ± 0.43 | 9.04 ± 0.49 |
| First | S1792 | 128 | 1920 | Fixed256 | 256 | 14.92 ± 0.68 | 14.16 ± 0.68 | 14.18 ± 0.70 | 14.03 ± 0.75 |
| First | Pure slalom | 0 | 2048 | Fixed256 | 256 | 16.03 ± 0.78 | 14.74 ± 0.81 | 14.79 ± 0.87 | 14.60 ± 0.88 |
| First | Half forks | 0 | 1024 | Fixed256 | 256 | 10.62 ± 0.81 | 10.11 ± 0.60 | 9.97 ± 0.54 | 10.12 ± 0.81 |
| First | Low 64 | 63 | 1792 | Fixed256 | 256 | 14.81 ± 0.84 | 13.57 ± 1.00 | 13.65 ± 0.89 | 13.65 ± 0.91 |
| First | Low 192 | 191 | 576 | Flex8 | 128 | 7.01 ± 0.43 | 7.88 ± 0.38 | 7.08 ± 0.31 | 6.80 ± 0.35 |
| First | Edge 255 | 255 | 1791 | Fixed256 | 256 | 14.10 ± 0.62 | 13.80 ± 0.68 | 13.63 ± 0.62 | 13.64 ± 0.61 |
| First | Edge 256 | 256 | 1792 | Flex8 | 256 | 14.04 ± 1.45 | 14.15 ± 1.51 | 14.02 ± 1.56 | 13.88 ± 1.25 |
| First | Islands 448 | 448 | 1248 | Flex8 | 448 | 9.35 ± 0.59 | 10.21 ± 0.72 | 9.36 ± 0.72 | 9.04 ± 0.74 |
| First | Balanced | 1023 | 1536 | Flex8 | 512 | 9.55 ± 0.57 | 10.61 ± 0.52 | 9.55 ± 0.53 | 9.18 ± 0.57 |
| Second | S128 | 125 | 256 | Flex8 | 64 | 5.62 ± 0.20 | 9.79 ± 0.59 | 5.59 ± 0.24 | 5.41 ± 0.31 |
| Second | S512 | 127 | 640 | Flex8 | 64 | 8.17 ± 0.45 | 8.98 ± 0.53 | 8.15 ± 0.55 | 7.75 ± 0.43 |
| Second | S576 | 128 | 704 | Flex8 | 128 | 7.97 ± 0.34 | 7.86 ± 0.28 | 7.96 ± 0.47 | 7.54 ± 0.44 |
| Second | S640 | 127 | 768 | Flex8 | 64 | 9.00 ± 0.67 | 9.39 ± 0.23 | 8.91 ± 0.71 | 8.48 ± 0.56 |
| Second | S704 | 128 | 832 | Flex8 | 128 | 8.47 ± 0.42 | 8.34 ± 0.59 | 8.64 ± 0.49 | 8.35 ± 0.36 |
| Second | S768 | 127 | 896 | Flex8 | 64 | 9.48 ± 0.41 | 10.04 ± 0.73 | 9.61 ± 0.43 | 9.11 ± 0.49 |
| Second | S832 | 128 | 960 | Flex8 | 128 | 9.45 ± 0.62 | 8.76 ± 0.44 | 9.45 ± 0.59 | 9.39 ± 0.54 |
| Second | S895 | 127 | 1023 | Flex8 | 64 | 10.47 ± 0.66 | 9.75 ± 0.44 | 10.53 ± 0.65 | 9.68 ± 0.66 |
| Second | S896 | 128 | 1024 | Fixed256 | 256 | 9.73 ± 0.39 | 9.05 ± 0.46 | 9.02 ± 0.39 | 8.84 ± 0.38 |
| Second | S897 | 128 | 1025 | Fixed256 | 256 | 9.95 ± 0.55 | 9.30 ± 0.61 | 9.16 ± 0.59 | 9.17 ± 0.41 |
| Second | S960 | 128 | 1088 | Fixed256 | 256 | 10.29 ± 0.69 | 9.53 ± 0.59 | 9.67 ± 0.54 | 9.46 ± 0.65 |
| Second | S1792 | 128 | 1920 | Fixed256 | 256 | 14.27 ± 0.77 | 13.37 ± 0.70 | 13.61 ± 0.64 | 13.72 ± 0.74 |
| Second | Pure slalom | 0 | 2048 | Fixed256 | 256 | 15.57 ± 0.84 | 14.16 ± 0.74 | 14.33 ± 0.69 | 14.41 ± 0.69 |
| Second | Half forks | 0 | 1024 | Fixed256 | 256 | 10.22 ± 0.77 | 9.69 ± 0.52 | 9.61 ± 0.30 | 9.66 ± 0.34 |
| Second | Low 64 | 64 | 1792 | Fixed256 | 256 | 14.61 ± 0.58 | 13.49 ± 0.56 | 13.57 ± 0.74 | 13.74 ± 0.83 |
| Second | Low 192 | 191 | 576 | Flex8 | 128 | 7.09 ± 0.44 | 8.07 ± 0.43 | 7.02 ± 0.39 | 6.70 ± 0.32 |
| Second | Edge 255 | 255 | 1791 | Fixed256 | 256 | 13.34 ± 0.70 | 13.13 ± 0.72 | 13.06 ± 0.65 | 13.20 ± 0.68 |
| Second | Edge 256 | 256 | 1792 | Flex8 | 256 | 12.84 ± 0.93 | 12.98 ± 1.00 | 12.91 ± 0.79 | 13.07 ± 0.71 |
| Second | Islands 448 | 448 | 1248 | Flex8 | 448 | 9.12 ± 0.63 | 9.86 ± 0.69 | 9.24 ± 0.60 | 8.97 ± 0.62 |
| Second | Balanced | 1020 | 1536 | Flex8 | 512 | 9.11 ± 0.42 | 9.92 ± 0.50 | 9.18 ± 0.42 | 8.61 ± 0.48 |

## Correctness and reproduction

- The two processes generated **82,176 fresh layouts** in 152 panels. The recordings excluded 204,416 prior layouts through D2.9, including the interrupted D2.8 set, up to rotations and reflections with endpoints ignored. Within each session, all batches used the same 128 large grids.
- All **44,564,480 predictions** across **20,480 timed calls** matched the canonical path at the earliest tick (2d + 1 at distance d). Counts include repeated solves. No timeouts, extra probe columns or performance retries occurred. The longest reference paths were 1,496 and 1,558 steps. The largest recorded drift was about 5.96 × 10⁻⁸.
- Both sessions used the same 12-core M4 Pro on macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. Median one-minute loads at block start were 6.90 and 7.73. We retained D2.2 fits 110201–110208, full squaring, the stay gate and temperature 0.24. There was no training or Jacobian probing. This experiment measures hardware scheduling.
- We committed the protocol at `30e313c` and the measurement implementation at `40bab79` before generating the new inputs. Session two started at `8cf0399` with the same measurement source hash. Both recordings used the checksum-verified D2.9 ZIP for prior exclusions. Default replay regenerates all earlier panels and both sessions from seeds.

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The offline audit checks the source hash, pinned models, input manifests, orders, score distributions, device assignments, work, reference digests and timing decisions without a GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d30.report --out "$out/report.html" > "$out/summary.json"
cmp experiments/d30/results.html "$out/report.html"
cmp experiments/d30/summary.json "$out/summary.json"
python3 -m pytest -q code/tests/test_d30.py
```

For new hardware timings, use separate processes and fresh destinations on a Mac with Metal, clang++ and the macOS SDK. Without the optional `--prior-archive` flag the processes regenerate exclusions. Each cache contains input panels and per-block checkpoints.

```sh
python3 -m scripts.d30.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d30.run second --out "$out/second.json" --cache "$out/second"
```
