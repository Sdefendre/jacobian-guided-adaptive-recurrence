# D2.9 · When does giving the GPU more mazes pay off?

**Both new rules reduced mean time in both main sessions. Neither passed the registered reliability test.** Slope8 averaged 11.33 ms per request and saved 2.93% against Flex8 and 1.87% against Fixed256. It exceeded the 10% slowdown limit in 7 of 128 main pairs. Boost8, the primary candidate, averaged 11.39 ms and exceeded the limit in 9 pairs.

The main finding is a shift in which control wins as the number of slalom mazes rises. The proposed cutoff reacts too late on several intermediate mixtures. These results concern scheduling on one M4 Pro. The model and fits stayed fixed throughout.

[Protocol](protocol.md) · [Interactive results](results.html) · [First session](first.json) · [Second session](second.json) · [Code](../../code/scripts/d29/) · [Tests](../../code/tests/test_d29.py)

Download the HTML and open it locally. Select the strategy, group, session and fitted model. Every batch has its own score distribution, CPU and GPU counts and eight individual caller times per rule and control. To inspect the largest main miss, choose Slope8, Main, Second, S512 and fit 110203.

## What changed as we added slaloms

Each request contains 2,048 small 33×33 mazes and 128 large 65×65 mazes. In the main sweep, S counts slaloms among the small mazes. Each batch has 64 islands and 64 rooms. The remaining small mazes are forks. The same eight fits run on a batch, so each row below covers two independent layout sets and 16 paired measurements.

Fixed256 sends exactly 256 small mazes to Metal. Flex8 sends up to 512 qualifying mazes in multiples of 64. The two original extremes in [D2.8](../d28/README.md#next-test) gave Fixed256 1/16 wins at S128 and 16/16 at S1792. The new sessions gave it **1/16 and 13/16**, respectively.

- Across S128 and S512, Fixed256 beat Flex8 in **6/32** pairs, three per session. It took 23.68% more time on average.
- Across S960 through S1792, Fixed256 won **90/96**, with 43/48 in the first session and 47/48 in the second. It saved 5.51% on average and stayed within the limit in all 96.
- At S960 alone Fixed256 won **16/16**. The 512th lowest score was eight in both sessions. The proposed threshold of seven therefore kept Boost8 at 64 and 128 cases, respectively. The rule waited until S1536 to raise the quota on the main sweep.

This split is descriptive. The sweep does not locate an exact crossover between 512 and 960. The four timing columns are milliseconds per request. Fixed wins counts victories over Flex8. Savings in the last three columns are relative to Flex8. The lower eight rows are the separate transfer mixtures.

| Batch | Flex8 | Fixed256 | Boost8 | Slope8 | Fixed wins | Fixed saving | Boost saving | Slope saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S128 | 5.897 | 8.761 | 5.766 | 5.792 | 1 | -48.57% | 2.22% | 1.78% |
| S512 | 8.230 | 8.712 | 8.245 | 8.244 | 5 | -5.85% | -0.18% | -0.17% |
| S960 | 10.499 | 9.706 | 10.539 | 10.197 | 16 | 7.55% | -0.38% | 2.87% |
| S1280 | 12.757 | 12.058 | 12.568 | 12.145 | 15 | 5.48% | 1.49% | 4.80% |
| S1440 | 13.008 | 12.349 | 13.059 | 12.700 | 15 | 5.06% | -0.39% | 2.37% |
| S1536 | 14.643 | 13.618 | 13.776 | 14.620 | 16 | 7.00% | 5.92% | 0.16% |
| S1664 | 14.043 | 13.372 | 13.305 | 13.174 | 15 | 4.78% | 5.26% | 6.19% |
| S1792 | 14.279 | 13.764 | 13.849 | 13.744 | 13 | 3.61% | 3.01% | 3.74% |
| Pure slalom | 16.811 | 15.323 | 15.431 | 15.654 | 15 | 8.85% | 8.21% | 6.88% |
| Half forks | 10.569 | 10.301 | 10.566 | 10.205 | 13 | 2.54% | 0.03% | 3.44% |
| Low 64 | 15.070 | 13.603 | 14.802 | 13.924 | 16 | 9.74% | 1.77% | 7.61% |
| Low 192 | 6.967 | 7.732 | 7.153 | 7.160 | 2 | -10.99% | -2.68% | -2.78% |
| Edge 255 | 14.696 | 14.170 | 14.338 | 14.487 | 10 | 3.58% | 2.43% | 1.42% |
| Edge 256 | 13.972 | 13.976 | 14.167 | 14.081 | 10 | -0.03% | -1.40% | -0.78% |
| Islands 448 | 10.180 | 11.058 | 10.158 | 10.220 | 0 | -8.62% | 0.21% | -0.40% |
| Balanced | 9.350 | 10.130 | 9.224 | 9.182 | 1 | -8.34% | 1.35% | 1.79% |

## Registered tests

The two controls were Flex8 and Fixed256. Passing requires a lower mean time than each control in each session and no more than 10% extra time relative to the faster control in **every** pair. Each pair fixes one session, batch and fit. Its timing is the median of eight synchronous calls per policy. Every pair receives equal weight. We use integer doubled medians for all decisions and round only for display. Savings are one minus the ratio of means.

| Group | Session | Rule | Rule ms | Flex8 | Fixed256 | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | Boost8 | 12.285 | 12.559 | 12.447 | 58/64 | 18.90% |
| Main | First | Slope8 | 12.153 | 12.559 | 12.447 | 62/64 | 18.63% |
| Main | Second | Boost8 | 10.492 | 10.781 | 10.638 | 61/64 | 19.33% |
| Main | Second | Slope8 | 10.502 | 10.781 | 10.638 | 59/64 | 19.41% |
| Transfer | First | Boost8 | 13.020 | 13.215 | 12.908 | 55/64 | 20.92% |
| Transfer | First | Slope8 | 12.937 | 13.215 | 12.908 | 58/64 | 18.08% |
| Transfer | Second | Boost8 | 10.940 | 11.188 | 11.165 | 59/64 | 14.85% |
| Transfer | Second | Slope8 | 10.792 | 11.188 | 11.165 | 64/64 | 9.51% |

Slope8 met both transfer criteria in the second session only. In the first, both candidates were slower on average than Fixed256 on transfer. Pooling those sessions would hide that failure.

## What the rules know

The D2.8 native scan counts sampled rows and columns whose four inspected cells are all walls. The score ranges from zero to 50. A small maze qualifies when its score is at most five. The policies send the lowest scores to Metal, with ties broken in input order. CPU workers handle all remaining cases, including the large grids. Only the all-Metal control sends large grids to the GPU.

- **Boost8** starts with Flex8. If fewer than 256 qualify and the 512th score is at most seven, it sends 256.
- **Slope8** starts with Flex8. It also counts scores at most 15, divides that count by eight and rounds to the nearest multiple of 64, with ties up. It uses the larger quota.
- **Fixed512** sends 512. **Queue8** runs the shared queue entirely on CPU. **CPU8** uses contiguous shards. **Metal** handles the entire request.

The dispatcher sees only input tokens. It has no access to mixture names, expected paths or timings. We time selection, sorting, output allocation, transfers, solving, waiting and reassembly together. The mean of the per-pair median selection times on the main sweep was 0.196 ms for Boost8, 0.199 ms for Slope8, 0.192 ms for Flex8 and 0.174 ms for Fixed256. Selection can overlap the large CPU jobs.

| Group | Rule | Route vs Flex8 | Pairs | Rule ms | Flex8 ms | Wins | Time saved |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | Boost8 | Changed | 48 | 13.643 | 14.322 | 42 | 4.74% |
| Main | Boost8 | Same | 80 | 10.035 | 10.078 | 48 | 0.42% |
| Main | Slope8 | Changed | 88 | 13.077 | 13.568 | 74 | 3.62% |
| Main | Slope8 | Same | 40 | 7.477 | 7.492 | 17 | 0.19% |
| Transfer | Boost8 | Changed | 32 | 14.885 | 15.753 | 27 | 5.51% |
| Transfer | Boost8 | Same | 96 | 11.012 | 11.018 | 49 | 0.06% |
| Transfer | Slope8 | Changed | 48 | 13.261 | 14.150 | 43 | 6.28% |
| Transfer | Slope8 | Same | 80 | 11.026 | 11.033 | 43 | 0.06% |

With the same assignment as Flex8, the mean differences were under 0.5%. When the assignment changed, Slope8 won 74 of 88 main pairs and 43 of 48 transfer pairs against Flex8. This comparison conditions on the realized routes.

## Follow-up prediction

We [recorded a separate prediction](prediction.md) in [commit be7e4e5](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/commit/be7e4e5) after the first session. The second process was rebuilding the exclusion set. The prediction was committed at 12:59:37 UTC, before the second session's metadata timestamp of 13:00:54 UTC and its first timing. The second process had already captured its starting revision. Both processes used the same measurement source hash.

Choose Fixed256 when fewer than 256 qualify and at least 1,024 grids score at most 15. Otherwise choose Flex8. For each pair, reuse the selected control's median. The first session informed this rule. Only the second session tests its prediction on new data.

| Session | Group | Proxy ms | vs Flex8 | vs Fixed256 | Faster choice | Within 10% | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Main | 12.039 | 4.14% | 3.28% | 56 | 64 | 9.78% |
| First | Transfer | 12.621 | 4.50% | 2.22% | 54 | 64 | 5.94% |
| Second | Main | 10.210 | 5.29% | 4.03% | 60 | 62 | 19.32% |
| Second | Transfer | 10.845 | 3.07% | 2.87% | 51 | 63 | 14.40% |

Each row contains 64 comparisons. The last three columns give agreement with the faster control, count within the limit and maximum overhead. Second-session misses were S512 with fits 110205 (+10.01%) and 110203 (+19.32%) and Half forks with fit 110208 (+14.40%).

**This is an estimate.** It excludes the cost of making the choice. When it picks the faster control it reuses the exact same timings, so overhead is zero by construction. The 5.29% estimated saving against Flex8 in the second main sweep requires a live test.

## Next test

For D3.0, time the follow-up rule as an actual dispatcher. Use fresh layouts, sample more densely between 512 and 960 slaloms, and keep Flex8 and Fixed256 in every comparison. Include a second timed copy of a control that makes identical assignments to measure run-to-run variation. Keep the 10% limit and report duplicate-control differences separately.

## All controls

Each row covers 128 pairs. Positive savings mean less time. The faster branch is the per-pair minimum of Flex8 and Fixed256. The D2.8 comparator uses Queue8 and Fixed512. Both hindsight comparisons give the comparator free selection. Worst is the largest slowdown. Wins, savings of 10% or more and slowdowns of at most 10% are separate counts.

| Group | Rule | Control | Time saved | Wins | ≥10% saved | Within 10% | Worst |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | Boost8 | Faster branch | -3.01% | 37 | 0 | 119 | 19.33% |
| Main | Boost8 | Flex8 | 2.41% | 90 | 5 | 126 | 13.25% |
| Main | Boost8 | Fixed256 | 1.34% | 50 | 21 | 119 | 19.33% |
| Main | Boost8 | Queue8 | 4.46% | 100 | 14 | 128 | 9.69% |
| Main | Boost8 | Fixed512 | 14.88% | 88 | 61 | 116 | 35.09% |
| Main | Boost8 | CPU8 | 13.48% | 125 | 80 | 128 | 4.03% |
| Main | Boost8 | Metal | 77.69% | 128 | 128 | 128 | -65.13% |
| Main | Boost8 | D2.8 comparator | -0.77% | 67 | 3 | 116 | 35.09% |
| Main | Slope8 | Faster branch | -2.45% | 38 | 1 | 121 | 19.41% |
| Main | Slope8 | Flex8 | 2.93% | 91 | 6 | 126 | 13.17% |
| Main | Slope8 | Fixed256 | 1.87% | 55 | 22 | 121 | 19.41% |
| Main | Slope8 | Queue8 | 4.98% | 103 | 17 | 125 | 14.30% |
| Main | Slope8 | Fixed512 | 15.34% | 88 | 64 | 117 | 22.37% |
| Main | Slope8 | CPU8 | 13.94% | 125 | 86 | 128 | 3.19% |
| Main | Slope8 | Metal | 77.81% | 128 | 128 | 128 | -62.68% |
| Main | Slope8 | D2.8 comparator | -0.22% | 70 | 8 | 116 | 22.37% |
| Transfer | Boost8 | Faster branch | -2.66% | 48 | 1 | 114 | 20.92% |
| Transfer | Boost8 | Flex8 | 1.82% | 76 | 10 | 126 | 13.79% |
| Transfer | Boost8 | Fixed256 | 0.47% | 73 | 23 | 116 | 20.92% |
| Transfer | Boost8 | Queue8 | 5.61% | 100 | 33 | 126 | 18.77% |
| Transfer | Boost8 | Fixed512 | 7.84% | 70 | 40 | 115 | 27.10% |
| Transfer | Boost8 | CPU8 | 15.28% | 127 | 92 | 128 | 0.23% |
| Transfer | Boost8 | Metal | 76.74% | 128 | 128 | 128 | -50.81% |
| Transfer | Boost8 | D2.8 comparator | -2.20% | 57 | 9 | 115 | 27.10% |
| Transfer | Slope8 | Faster branch | -1.66% | 53 | 2 | 122 | 18.08% |
| Transfer | Slope8 | Flex8 | 2.77% | 86 | 11 | 126 | 14.93% |
| Transfer | Slope8 | Fixed256 | 1.43% | 72 | 25 | 123 | 18.08% |
| Transfer | Slope8 | Queue8 | 6.53% | 114 | 33 | 128 | 9.02% |
| Transfer | Slope8 | Fixed512 | 8.73% | 79 | 43 | 110 | 24.98% |
| Transfer | Slope8 | CPU8 | 16.10% | 127 | 100 | 128 | 0.59% |
| Transfer | Slope8 | Metal | 76.97% | 128 | 128 | 128 | -58.49% |
| Transfer | Slope8 | D2.8 comparator | -1.21% | 72 | 9 | 110 | 24.98% |

## Every slowdown above the limit

Of the 36 candidate misses, 11 occurred with the same ordered GPU assignment as the faster control. In those cases the choice of mazes alone cannot explain the gap. The observations cannot distinguish selection overhead, scheduling variability and other sources of timing variation. All observations were retained.

| Session | Batch | Fit | Rule | Faster control | Rule ms | Control ms | Slowdown | GPU assignment |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| First | S960 | 110201 | Boost8 | Fixed256 | 10.849 | 9.531 | 13.83% | Different |
| First | S1280 | 110202 | Boost8 | Fixed256 | 13.515 | 12.170 | 11.05% | Different |
| First | S960 | 110205 | Boost8 | Fixed256 | 15.955 | 13.419 | 18.90% | Different |
| First | S1536 | 110206 | Boost8 | Fixed256 | 20.380 | 18.285 | 11.46% | Same |
| First | S960 | 110206 | Boost8 | Fixed256 | 10.418 | 9.096 | 14.54% | Different |
| First | S960 | 110208 | Boost8 | Fixed256 | 11.118 | 9.667 | 15.02% | Different |
| First | S1536 | 110204 | Slope8 | Fixed256 | 18.923 | 15.952 | 18.62% | Different |
| First | S1536 | 110206 | Slope8 | Fixed256 | 21.691 | 18.285 | 18.63% | Different |
| Second | S960 | 110207 | Boost8 | Fixed256 | 9.004 | 7.938 | 13.43% | Different |
| Second | S512 | 110205 | Boost8 | Fixed256 | 9.861 | 8.264 | 19.33% | Different |
| Second | S1440 | 110203 | Boost8 | Flex8 | 17.732 | 15.658 | 13.25% | Same |
| Second | S960 | 110207 | Slope8 | Fixed256 | 9.074 | 7.938 | 14.31% | Different |
| Second | S960 | 110206 | Slope8 | Fixed256 | 8.924 | 8.041 | 10.99% | Different |
| Second | S512 | 110205 | Slope8 | Fixed256 | 9.670 | 8.264 | 17.01% | Different |
| Second | S960 | 110203 | Slope8 | Fixed256 | 10.280 | 9.339 | 10.08% | Different |
| Second | S512 | 110203 | Slope8 | Fixed256 | 11.141 | 9.330 | 19.41% | Different |
| First | Low 64 | 110201 | Boost8 | Fixed256 | 14.107 | 12.813 | 10.10% | Different |
| First | Half forks | 110202 | Boost8 | Fixed256 | 11.234 | 9.638 | 16.56% | Different |
| First | Half forks | 110204 | Boost8 | Fixed256 | 12.181 | 10.889 | 11.87% | Different |
| First | Low 64 | 110204 | Boost8 | Fixed256 | 16.322 | 14.629 | 11.57% | Different |
| First | Low 64 | 110206 | Boost8 | Fixed256 | 19.916 | 17.801 | 11.88% | Different |
| First | Pure slalom | 110206 | Boost8 | Fixed256 | 21.056 | 18.416 | 14.34% | Same |
| First | Edge 255 | 110206 | Boost8 | Fixed256 | 24.387 | 20.168 | 20.92% | Same |
| First | Edge 256 | 110208 | Boost8 | Fixed256 | 16.778 | 15.200 | 10.38% | Same |
| First | Low 192 | 110208 | Boost8 | Flex8 | 7.645 | 6.940 | 10.16% | Same |
| First | Half forks | 110204 | Slope8 | Fixed256 | 12.441 | 10.889 | 14.26% | Different |
| First | Low 192 | 110204 | Slope8 | Fixed256 | 9.475 | 8.556 | 10.75% | Different |
| First | Low 64 | 110204 | Slope8 | Fixed256 | 16.300 | 14.629 | 11.42% | Same |
| First | Pure slalom | 110206 | Slope8 | Fixed256 | 21.504 | 18.416 | 16.77% | Same |
| First | Edge 256 | 110208 | Slope8 | Fixed256 | 17.948 | 15.200 | 18.08% | Same |
| First | Low 192 | 110208 | Slope8 | Flex8 | 7.877 | 6.940 | 13.49% | Same |
| Second | Low 64 | 110207 | Boost8 | Fixed256 | 12.780 | 11.135 | 14.77% | Different |
| Second | Islands 448 | 110207 | Boost8 | Flex8 | 10.584 | 9.301 | 13.79% | Same |
| Second | Low 64 | 110204 | Boost8 | Fixed256 | 16.341 | 14.470 | 12.93% | Different |
| Second | Half forks | 110204 | Boost8 | Fixed256 | 11.352 | 10.270 | 10.54% | Different |
| Second | Low 64 | 110203 | Boost8 | Fixed256 | 14.727 | 12.822 | 14.85% | Different |

## Batch records

Times are milliseconds, mean ± sample SD across eight fit medians. Qualify counts scores at most five. The next columns show the 512th lowest score, count at most 15 and small GPU counts in Flex8 / Boost8 / Slope8 order. The [protocol](protocol.md) gives every mixture and its seed.

| Session | Batch | Qualify | 512th | ≤15 | GPU counts | Flex8 | Fixed256 | Boost8 | Slope8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 128 | 30 | 256 | 128 / 128 / 128 | 6.12 ± 1.58 | 8.29 ± 1.52 | 5.88 ± 1.50 | 5.92 ± 1.28 |
| First | S512 | 125 | 9 | 640 | 64 / 64 / 64 | 8.58 ± 0.97 | 9.67 ± 0.40 | 8.53 ± 0.99 | 8.50 ± 0.88 |
| First | S960 | 127 | 8 | 1088 | 64 / 64 / 128 | 11.79 ± 2.13 | 10.85 ± 1.73 | 11.88 ± 2.03 | 11.08 ± 1.76 |
| First | S1280 | 128 | 8 | 1408 | 128 / 128 / 192 | 13.97 ± 2.03 | 13.22 ± 2.02 | 13.64 ± 2.01 | 13.13 ± 2.21 |
| First | S1440 | 128 | 8 | 1568 | 128 / 128 / 192 | 13.99 ± 1.82 | 13.11 ± 1.82 | 13.79 ± 1.94 | 13.45 ± 1.94 |
| First | S1536 | 128 | 7 | 1664 | 128 / 256 / 192 | 15.88 ± 1.70 | 14.99 ± 1.67 | 15.45 ± 2.30 | 16.36 ± 2.78 |
| First | S1664 | 128 | 7 | 1792 | 128 / 256 / 256 | 14.99 ± 1.74 | 14.56 ± 2.03 | 14.22 ± 1.63 | 14.10 ± 1.57 |
| First | S1792 | 128 | 7 | 1920 | 128 / 256 / 256 | 15.15 ± 1.37 | 14.88 ± 1.32 | 14.89 ± 1.35 | 14.68 ± 1.50 |
| First | Pure slalom | 0 | 7 | 2048 | 0 / 256 / 256 | 18.35 ± 1.38 | 16.84 ± 1.05 | 17.08 ± 1.97 | 17.42 ± 2.14 |
| First | Half forks | 0 | 8 | 1024 | 0 / 0 / 128 | 11.00 ± 1.61 | 10.53 ± 1.62 | 11.08 ± 1.99 | 10.71 ± 1.95 |
| First | Low 64 | 64 | 8 | 1792 | 64 / 64 / 256 | 16.76 ± 3.29 | 14.96 ± 1.92 | 16.16 ± 2.34 | 15.62 ± 2.36 |
| First | Low 192 | 192 | 9 | 576 | 192 / 192 / 192 | 7.38 ± 1.07 | 8.16 ± 0.58 | 7.68 ± 1.18 | 7.72 ± 1.10 |
| First | Edge 255 | 255 | 7 | 1791 | 192 / 256 / 192 | 16.07 ± 3.55 | 15.09 ± 2.18 | 15.79 ± 3.61 | 15.63 ± 2.15 |
| First | Edge 256 | 256 | 7 | 1792 | 256 / 256 / 256 | 15.05 ± 2.99 | 15.08 ± 3.13 | 15.55 ± 3.57 | 15.50 ± 3.59 |
| First | Islands 448 | 448 | 7 | 1248 | 448 / 448 / 448 | 10.89 ± 2.09 | 11.72 ± 2.38 | 10.65 ± 1.75 | 10.74 ± 1.54 |
| First | Balanced | 1020 | 1 | 1536 | 512 / 512 / 512 | 10.24 ± 0.94 | 10.88 ± 1.03 | 10.17 ± 0.95 | 10.16 ± 0.90 |
| Second | S128 | 127 | 30 | 256 | 64 / 64 / 64 | 5.67 ± 1.09 | 9.23 ± 0.37 | 5.65 ± 0.93 | 5.67 ± 1.10 |
| Second | S512 | 128 | 9 | 640 | 128 / 128 / 128 | 7.88 ± 1.59 | 7.75 ± 0.75 | 7.96 ± 1.41 | 7.99 ± 1.64 |
| Second | S960 | 128 | 8 | 1088 | 128 / 128 / 128 | 9.21 ± 0.88 | 8.56 ± 0.73 | 9.20 ± 0.80 | 9.31 ± 0.78 |
| Second | S1280 | 128 | 8 | 1408 | 128 / 128 / 192 | 11.54 ± 1.56 | 10.90 ± 1.55 | 11.49 ± 1.46 | 11.16 ± 1.41 |
| Second | S1440 | 128 | 8 | 1568 | 128 / 128 / 192 | 12.03 ± 1.78 | 11.59 ± 2.13 | 12.33 ± 2.46 | 11.95 ± 2.22 |
| Second | S1536 | 127 | 7 | 1664 | 64 / 256 / 192 | 13.41 ± 2.43 | 12.25 ± 1.85 | 12.11 ± 1.57 | 12.88 ± 1.97 |
| Second | S1664 | 128 | 7 | 1792 | 128 / 256 / 256 | 13.10 ± 1.37 | 12.18 ± 1.30 | 12.39 ± 1.61 | 12.24 ± 1.33 |
| Second | S1792 | 128 | 7 | 1920 | 128 / 256 / 256 | 13.40 ± 1.28 | 12.65 ± 1.03 | 12.81 ± 1.19 | 12.81 ± 1.21 |
| Second | Pure slalom | 0 | 7 | 2048 | 0 / 256 / 256 | 15.27 ± 2.50 | 13.80 ± 1.99 | 13.78 ± 1.97 | 13.89 ± 1.97 |
| Second | Half forks | 0 | 8 | 1024 | 0 / 0 / 128 | 10.14 ± 1.83 | 10.07 ± 1.27 | 10.05 ± 1.85 | 9.70 ± 1.87 |
| Second | Low 64 | 64 | 8 | 1792 | 64 / 64 / 256 | 13.38 ± 1.45 | 12.25 ± 1.13 | 13.44 ± 1.56 | 12.23 ± 1.18 |
| Second | Low 192 | 190 | 9 | 576 | 128 / 128 / 128 | 6.55 ± 0.34 | 7.31 ± 0.15 | 6.62 ± 0.31 | 6.60 ± 0.39 |
| Second | Edge 255 | 255 | 7 | 1791 | 192 / 256 / 192 | 13.33 ± 2.47 | 13.25 ± 2.59 | 12.89 ± 2.47 | 13.34 ± 2.52 |
| Second | Edge 256 | 256 | 7 | 1792 | 256 / 256 / 256 | 12.90 ± 2.12 | 12.87 ± 2.11 | 12.78 ± 1.98 | 12.66 ± 2.00 |
| Second | Islands 448 | 448 | 7 | 1248 | 448 / 448 / 448 | 9.47 ± 1.56 | 10.39 ± 1.66 | 9.67 ± 1.63 | 9.71 ± 1.95 |
| Second | Balanced | 1019 | 1 | 1536 | 512 / 512 / 512 | 8.46 ± 0.52 | 9.38 ± 0.41 | 8.28 ± 0.58 | 8.21 ± 0.57 |

## Correctness and scope

- Two separate processes generated **65,792 new layouts** across 120 panels. We excluded 138,624 earlier layouts, including the interrupted D2.8 set, under rotations and reflections with endpoints ignored. Within each session the 128 large mazes were shared across requests. The second session excluded all first-session layouts.
- All **35,651,584 predictions** in **16,384 timed calls** matched the canonical path at the earliest tick (2d + 1 for distance d). These totals include repetitions. There were zero timeouts, zero extra probe columns and no performance retries. Maximum drift was about 5.96 × 10⁻⁸. The longest reference paths were 1,500 and 1,574 steps.
- Both recordings used the same 12-core M4 Pro, macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. Median one-minute load at block start was 11.96 and 8.71. Session means moved substantially. The comparisons pair strategies within the same sessions. Shared layouts and fits limit independent replication.
- We kept D2.2 fits 110201–110208, full squaring, the stay gate, temperature 0.24 and zero Jacobian probes. This study cannot establish a Jacobian advantage or performance on other devices.

## Reproduction

The protocol was committed at `f0e9ac4` and the measurement code at `6bb8ea2`. The second recording started at `40bc6c9`. Install the [dependencies](../../code/requirements.txt) and run from the repository root. The offline audit regenerates the inputs and validates the fit pins, order, score histograms, assignments, per-grid work, canonical reference digests and timing comparisons. It does not rerun the hardware timings.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d29.report --out "$out/report.html"
cmp experiments/d29/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d29.py
```

To record new timings, use a Mac with Metal, clang++ and the macOS SDK. Start each process with fresh destinations. The second session checks the first input manifest against the published record. Each cache retains raw panels and per-block checkpoints.

```sh
python3 -m scripts.d29.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d29.run second --out "$out/second.json" --cache "$out/second"
```
