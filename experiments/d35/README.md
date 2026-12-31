# D3.5 · Should the GPU switch at 640?

[Plan](plan.md) · [Protocol](protocol.md) · [Interactive timings](results.html) · [Every batch and miss](details.md) · [Summary JSON](summary.json) · [Source](../../code/scripts/d35/)

**Keep Direct256 as the baseline.** Switch640 met the latency limit on **169/192** natural pairs versus **176/192** for Direct256. The requirement was 192/192 with a lower mean than both controls in each session. Switch640 also failed the separate test at exactly 640. On the first, uninterrupted session alone, four natural misses and a split result on the repeated boundary batches already ruled out both claims.

**The crossover test passed numerically, but the result changed direction during an interrupted run.** In the reversed session, Switch640 took 6.64% more time on the affected crossover batches over the first four fits and 18.93% less over the other four. The Mac slept repeatedly starting during the fifth fit. The full result counts every observation. We do not interpret it as a reliable gain under stable conditions.

## Why the two clocks matter

One request solves 2,048 small mazes (33×33) and 128 large mazes (65×65). The CPU starts on the large mazes with eight workers. Q counts small mazes scoring at most five on a sampled wall count. L counts those scoring at most 15. [Direct256](../d34/README.md) and Switch640 differ only when 0 < Q < 256 and 640 ≤ L < 768. Switch640 sends 256 small mazes to Metal while Direct256 keeps Q rounded down to a multiple of 64. Both preserve the same tie order and CPU queue rules.

On the first natural S512 batch with fit 110201, Q was 128 and L was 640. The CPU finished sooner with Switch640, but the synchronous Metal call returned last in every round. Median caller time rose to **7.371 ms** from **6.467 ms** for Direct256. Flex8, the faster control, finished in 6.453 ms. The repeated switch took 7.413 ms.

| Policy | Small GPU cases | Last CPU tile | Metal returned | Caller time | CPU last |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct256 | 128 | 6.046 | 3.046 | 6.467 | 10/10 |
| Switch640 | 256 | 5.272 | 6.922 | 7.371 | 0/10 |
| SwitchRepeat | 256 | 5.242 | 6.978 | 7.413 | 0/10 |

Times are milliseconds from the start of each call. The worker timestamp includes Python scheduling after native code returns. Metal host time includes preparing the selected inputs, execution and synchronization. Device time measures a different interval. The two devices overlap. Independent medians need not add up.

## Full results

For each session, small batch and fitted model, take the median of ten full requests per policy. A pair is inside when Switch640 or Direct256 takes at most 1.10 times the faster of the original Flex8 and FixedAxes controls on that pair. Flex8 rounds Q down to a multiple of 64, capped at 512. FixedAxes always sends 256. Neither repeat replaces an original. S counts slaloms. Different slots with the same S contain fresh layouts.

Times below are equal-weight means of those medians in ms. “Beat means” checks Switch640 against both control means. The worst column reports the largest Switch640 excess over the faster control. Each sweep stands alone. No rule passed the full test in both sessions on any sweep.

| Sweep | Session | Switch | Direct | Flex8 | FixedAxes | Switch inside | Direct inside | Worst switch | Beat means |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 9.694 | 9.720 | 10.334 | 9.885 | 92/96 | 94/96 | +14.22% | Yes |
| Main | Second | 23.330 | 21.832 | 24.334 | 21.683 | 77/96 | 82/96 | +53.92% | No |
| Extra | First | 7.984 | 8.035 | 8.184 | 8.598 | 124/128 | 122/128 | +25.94% | Yes |
| Extra | Second | 18.303 | 19.492 | 20.298 | 19.359 | 99/128 | 91/128 | +74.00% | Yes |
| Transfer | First | 12.082 | 12.086 | 12.566 | 12.279 | 61/64 | 63/64 | +13.34% | Yes |
| Transfer | Second | 23.013 | 22.814 | 22.903 | 22.713 | 51/64 | 51/64 | +32.36% | No |
| Boundary | First | 8.189 | 8.356 | 8.350 | 8.210 | 59/64 | 58/64 | +14.95% | Yes |
| Boundary | Second | 15.380 | 16.131 | 16.322 | 15.054 | 33/64 | 38/64 | +26.93% | No |

The [D3.4 estimates](../d34/next.md) were 184/192 natural and 244/256 crossover. The measured counts were 169/192 and 223/256. Switch640 reached 112/128 on transfer and 92/128 on the controlled sweep. The worst natural excess was 53.92% on S896 at fit 110202 in the reversed session, when the block-start load was 227.3.

## Registered narrower tests

A gain requires a lower mean and wins on a strict majority of independent small-batch averages. The original comparison uses Switch640 against Direct256. The repeated comparison uses SwitchRepeat against DirectRepeat. Both must pass in both sessions. Wins count fit pairs. Inside lists switch then direct against the original controls. Positive percentages mean less caller time for the switch.

| Subset | Session | Pairs | Saved | Batches | Wins | Inside | Repeat saved | Batches | Wins | Inside | Passed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Crossover | First | 24 | +1.57% | 2/3 | 14/24 | 24 vs 21 | +0.06% | 2/3 | 11/24 | 23 vs 23 | Yes |
| Crossover | Second | 24 | +14.42% | 3/3 | 12/24 | 20 vs 14 | +15.81% | 3/3 | 11/24 | 17 vs 14 | Yes |
| Q127 at 640 | First | 16 | +2.18% | 2/2 | 10/16 | 16 vs 16 | +0.02% | 1/2 | 11/16 | 15 vs 15 | No |
| Q128 at 640 | First | 16 | +4.02% | 2/2 | 11/16 | 15 vs 13 | +2.20% | 1/2 | 9/16 | 12 vs 14 | No |
| Q127 at 640 | Second | 16 | +6.26% | 2/2 | 7/16 | 9 vs 10 | +6.61% | 2/2 | 7/16 | 8 vs 10 | Yes |
| Q128 at 640 | Second | 16 | +8.98% | 2/2 | 8/16 | 8 vs 11 | +6.97% | 1/2 | 8/16 | 8 vs 11 | No |

- **Crossover passed on the full records.** Only S512, S576 and S639 in the extra sweep changed quota. In session one the repeat saved just 0.06%. The large session-two mean gains coexist with only 12/24 and 11/24 individual wins.
- **Controlled boundary failed.** At L = 640 both repeated comparisons in session one won just one of two batches. The reversed Q = 128 repeat also split. S511 and S513 test nearby points and cannot substitute for the four batches at the threshold.
- **Unchanged calls.** On 104 unchanged crossover pairs per process, the original and repeat saved 0.40% and 0.58% in the first session. In the reversed session the original saved 4.17% while the repeat took 2.71% longer. Transfer never changed allocation. The [summary](summary.json) records each unchanged subset under `same`.

### Sleep and system load

The first session ran uninterrupted. The second used reversed fit order, 110208 down to 110201. The first long gap occurred at block 185, during fit 110204. System power logs confirmed sleep and wake events. The [checkpoint intervals](checkpoint-gaps.csv) show 48 gaps above one minute in session two and zero in session one. They measure elapsed wall time between adjacent local file writes, including suspension. They are independent of the monotonic request clock. The second session's first and last checkpoint writes were about 12 hours apart, while its recording timer counted 1,300.7 seconds.

The following **exploratory** split uses complete groups of fits, with the same IDs shown for both sessions. The 110201–04 group in the reversed session includes the start of fit 110204 before the first long gap. Fit, system conditions and timing order vary together. These comparisons cannot isolate a causal effect of sleep or load. The 32 threshold was for starting a session only.

| Session | Fits | Median load | Blocks above 32 | Changed extra saved | Repeat saved | At 640 saved | Repeat saved | At 640 inside, switch vs direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 110205–08 | 10.01 | 0/176 | +2.15% | −0.64% | +3.33% | +0.71% | 16 vs 14 |
| First | 110201–04 | 11.09 | 0/176 | +0.92% | +0.83% | +2.90% | +1.58% | 15 vs 15 |
| Reversed | 110205–08 | 7.31 | 0/176 | −6.64% | −6.72% | −13.83% | −13.33% | 2 vs 16 |
| Reversed | 110201–04 | 226.62 | 165/176 | +18.93% | +20.15% | +15.24% | +14.19% | 15 vs 5 |

At the controlled threshold before the first interruption in session two, Switch640 averaged 7.368 ms versus 6.472 ms for Direct256. Metal returned last on 159/160 Switch640 rounds while the CPU finished last on 160/160 Direct256 rounds. On the other four fits the CPU finished last on 136/160 Switch640 rounds. A single pooled percentage hides the reversal.

### Predictions made before session two

The [supplemental predictions](second-prediction.md) were recorded after seeing session one. The following scores use **all** of session two.

1. **Later crossover passed numerically.** At L = 704 and 767 both Switch640 comparisons won both batch means. Before the first long gap, the originals had instead cost 4.40% and 0.51% more.
2. **Ordinary S512 failed.** The prediction was a loss on both fresh S512 batches. Their eight-fit means favored the switch by 5.92% and 5.73%, and their repeats by 5.06% and 2.86%. Across the four earlier complete fits, the originals cost 14.50% and 16.20% more.
3. **Completion order failed.** On the two later batches the CPU finished last in all 160 rounds for each direct measurement. Switch640 and SwitchRepeat both split 80/80 between CPU and Metal. The prediction required a strict majority with Metal last.

<details>
<summary>Every affected ordinary batch and controlled neighbor</summary>

GPU columns give small-grid counts. Each inside count is out of eight. The rows labeled Q are controlled. S512 is natural and S512-9 is crossover.

| Session | Batch | Q | L | Direct GPU | Switch GPU | Direct ms | Switch ms | Saved | Repeat saved | Direct inside | Switch inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S512 | 128 | 640 | 128 | 256 | 8.184 | 8.363 | -2.19% | -0.83% | 8 | 6 |
| First | S512-9 | 128 | 640 | 128 | 256 | 7.956 | 8.249 | -3.68% | -4.64% | 7 | 8 |
| First | S576-10 | 128 | 704 | 128 | 256 | 8.774 | 8.606 | +1.92% | +1.48% | 7 | 8 |
| First | S639-11 | 128 | 767 | 128 | 256 | 8.963 | 8.434 | +5.89% | +2.83% | 7 | 8 |
| First | Q127-511 | 127 | 639 | 64 | 64 | 8.904 | 9.011 | -1.20% | +1.74% | 8 | 6 |
| First | Q127-512a | 127 | 640 | 64 | 256 | 7.903 | 7.876 | +0.34% | -2.29% | 8 | 8 |
| First | Q127-512b | 127 | 640 | 64 | 256 | 8.149 | 7.826 | +3.96% | +2.28% | 8 | 8 |
| First | Q127-513 | 127 | 641 | 64 | 256 | 9.206 | 8.600 | +6.59% | +5.40% | 6 | 8 |
| First | Q128-511 | 128 | 639 | 128 | 128 | 7.928 | 8.040 | -1.41% | +1.38% | 7 | 7 |
| First | Q128-512a | 128 | 640 | 128 | 256 | 8.625 | 8.141 | +5.62% | +4.68% | 6 | 7 |
| First | Q128-512b | 128 | 640 | 128 | 256 | 8.383 | 8.184 | +2.37% | -0.37% | 7 | 8 |
| First | Q128-513 | 128 | 641 | 128 | 256 | 7.747 | 7.833 | -1.10% | -3.78% | 8 | 7 |
| Second | S512 | 128 | 640 | 128 | 256 | 13.171 | 12.391 | +5.92% | +5.06% | 4 | 3 |
| Second | S512-9 | 128 | 640 | 128 | 256 | 12.799 | 12.066 | +5.73% | +2.86% | 5 | 4 |
| Second | S576-10 | 128 | 704 | 128 | 256 | 27.417 | 20.335 | +25.83% | +3.80% | 4 | 8 |
| Second | S639-11 | 125 | 767 | 64 | 256 | 18.467 | 17.819 | +3.51% | +34.25% | 5 | 8 |
| Second | Q127-511 | 127 | 639 | 64 | 64 | 17.208 | 16.925 | +1.65% | -3.58% | 4 | 4 |
| Second | Q127-512a | 127 | 640 | 64 | 256 | 11.995 | 11.393 | +5.02% | +7.04% | 5 | 4 |
| Second | Q127-512b | 127 | 640 | 64 | 256 | 14.217 | 13.178 | +7.31% | +6.26% | 5 | 5 |
| Second | Q127-513 | 127 | 641 | 64 | 256 | 25.447 | 25.067 | +1.49% | +12.93% | 4 | 4 |
| Second | Q128-511 | 128 | 639 | 128 | 128 | 14.818 | 14.928 | -0.75% | +7.50% | 4 | 4 |
| Second | Q128-512a | 128 | 640 | 128 | 256 | 13.705 | 11.725 | +14.44% | +11.81% | 5 | 3 |
| Second | Q128-512b | 128 | 640 | 128 | 256 | 8.810 | 8.767 | +0.48% | -0.24% | 6 | 5 |
| Second | Q128-513 | 128 | 641 | 128 | 256 | 22.847 | 21.056 | +7.84% | +0.38% | 5 | 4 |

</details>

<details>
<summary>Completion timing by comparison and session</summary>

CPU and Metal finish are mean offsets from caller start in ms. Post measures the interval from the later finish to return. GPU duration is device time only. CPU last counts individual rounds. Each crossover subset includes the three changed batches.

| Subset | Session | Rule | Caller | CPU finish | Metal finish | Post | GPU duration | CPU last |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crossover | First | Switch640 | 8.430 | 7.101 | 7.586 | 0.515 | 5.899 | 82/240 |
| Crossover | First | Direct256 | 8.564 | 8.044 | 3.053 | 0.503 | 1.460 | 240/240 |
| Q127 at 640 | First | Switch640 | 7.851 | 6.428 | 7.282 | 0.483 | 5.713 | 24/160 |
| Q127 at 640 | First | Direct256 | 8.026 | 7.520 | 2.943 | 0.492 | 1.472 | 160/160 |
| Q128 at 640 | First | Switch640 | 8.162 | 6.994 | 7.410 | 0.513 | 5.813 | 46/160 |
| Q128 at 640 | First | Direct256 | 8.504 | 7.978 | 3.156 | 0.502 | 1.464 | 160/160 |
| Crossover | Second | Switch640 | 16.740 | 14.941 | 11.869 | 0.876 | 6.694 | 121/240 |
| Crossover | Second | Direct256 | 19.561 | 18.701 | 7.403 | 0.865 | 1.823 | 240/240 |
| Q127 at 640 | Second | Switch640 | 12.285 | 10.550 | 9.991 | 0.700 | 5.817 | 66/160 |
| Q127 at 640 | Second | Direct256 | 13.106 | 12.380 | 6.311 | 0.725 | 1.478 | 160/160 |
| Q128 at 640 | Second | Switch640 | 10.246 | 8.465 | 8.502 | 0.569 | 5.450 | 71/160 |
| Q128 at 640 | Second | Direct256 | 11.258 | 10.654 | 3.890 | 0.592 | 1.386 | 160/160 |

</details>

<details>
<summary>Repeated measurements and ordered assignments</summary>

The four policy columns count absolute deviations above 10% from the corresponding original. Repeat inside counts SwitchRepeat against original controls. The last three columns count original Switch640 misses with identical ordered CPU and GPU assignments to the faster control, misses that recurred with SwitchRepeat against original controls, and misses with both switch measurements against both sets of controls.

| Sweep | Session | Pairs | Flex8 | FixedAxes | Direct | Switch | Repeat inside | Misses | Identical | Recurred | All four |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 96 | 1 | 1 | 2 | 2 | 94 | 4 | 3 | 1 | 1 |
| Main | Second | 96 | 13 | 11 | 14 | 7 | 82 | 19 | 10 | 14 | 12 |
| Extra | First | 128 | 6 | 4 | 4 | 3 | 122 | 4 | 1 | 3 | 3 |
| Extra | Second | 128 | 19 | 18 | 17 | 15 | 96 | 29 | 5 | 27 | 21 |
| Transfer | First | 64 | 1 | 4 | 1 | 0 | 62 | 3 | 2 | 2 | 1 |
| Transfer | Second | 64 | 7 | 10 | 9 | 8 | 53 | 13 | 7 | 9 | 6 |
| Boundary | First | 64 | 1 | 5 | 1 | 2 | 56 | 5 | 0 | 3 | 2 |
| Boundary | Second | 64 | 3 | 2 | 5 | 3 | 31 | 31 | 2 | 28 | 26 |

</details>

## Correctness and scope

The [first](first.json) and [second](second.json) processes used revisions `7a5e989` and `48d7189` with identical measured source. They added 180,480 unique layouts after excluding previous layouts up to rotation and reflection, ignoring endpoints. The longest paths had 1,506 and 1,510 steps. All 704 block checkpoints and 344 new panels matched the records.

All **70,400 timed requests** passed correctness and work checks, representing 153,190,400 repeated maze solves. Path masks matched at tick 2d + 1 for distance d, with maximum reported drift 5.96 × 10⁻⁸. No timeouts or retries occurred. This is a scheduling experiment on eight frozen D2.2 fits with zero Jacobian probes. It does not establish a learning or accuracy improvement. The eight fits share a batch and all batches in a process share its large grids.

Environment was an Apple M4 Pro with 12 CPU cores, macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. All hybrid arms paid the same completion instrumentation costs. Compare timings within this study.

## Next test

Keep Direct256 as the reference. Before moving the threshold again, test whether the relative CPU and Metal finish times on an independent calibration batch predict which allocation wins on fresh batches. Predeclare a fixed mapping, include the calibration cost and compare with both 128 and 256 on identical inputs. Use fresh uninterrupted sessions with a predefined rule for reporting sleep or major load changes. The present run cannot validate a timing-based policy.

## Reproduce

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The CPU replay rebuilds all 992,896 layouts from seeds, verifies the recorded inputs and work, and regenerates the three published reports. The checkpoint interval file preserves the original filesystem observation and is not regenerated. Open the downloaded [HTML](results.html) locally for the explorer.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d35.report --out "$out/replay"
cmp experiments/d35/results.html "$out/replay/results.html"
cmp experiments/d35/summary.json "$out/replay/summary.json"
cmp experiments/d35/details.md "$out/replay/details.md"
python3 -m pytest -q code/tests/test_d35.py
```

For new recordings use macOS, Metal and clang++ with the SDK. Both commands require fresh destinations. The reversed process verifies the first input manifest before generating its batches. The original sessions used the optional `--prior-archive` flag with the D3.4 ZIP pinned in the [protocol](protocol.md). Replay needs no archive.

```sh
python3 -m scripts.d35.run first --cache "$out/first" --out "$out/first.json"
python3 -m scripts.d35.run second --cache "$out/second" --out "$out/second.json"
```

For later work call `scripts.d35.data.exclusions()`, then `generate(session, seen)` for first and second in order, verifying each manifest. Preserve those exclusions when drawing new layouts.
