# D3.4 · Should the GPU jump straight to 256?

[Plan](plan.md) · [Protocol](protocol.md) · [Offline explorer](results.html) · [All batches and misses](details.md) · [Summary data](summary.json) · [Source](../../code/scripts/d34/)

**Yes on the batches that previously sent 192 for positive Q. The full latency test still failed.** The direct jump cut mean request time by **3.89%** on the 12 affected natural batches and won 11 of their 12 averages. A separate repeat saved 3.56% and won all 12. The gain also held on additional mixtures near the switch.

Across the full natural sweep, Direct256 met the latency limit on **184/192** pairs, exactly the [D3.3 estimate](../d33/next.md). The requirement was **192/192**. On the same fresh data EarlyAxes reached 183/192 and LowJump reached 179/192. Direct256 averaged **10.932 ms**, saving 7.30% against Flex8, 1.89% against FixedAxes and 2.16% against EarlyAxes. The worst pair took 17.58% longer than the faster control.

## What was timed

One request solves 2,048 small mazes (33×33) and 128 large mazes (65×65). Eight CPU workers start on the large mazes while the dispatcher counts wall patterns in the small mazes. Q counts small mazes scoring at most five, L counts those scoring at most 15. S in a batch name counts slaloms. The [protocol](protocol.md) specifies membership, tie order and every boundary.

- **Direct256** changes one part of [EarlyAxes](../d33/README.md). Where 0 < Q < 256 and 768 ≤ L < 1,024, it sends 256 small mazes to Metal instead of 192. DirectRepeat measures the same code again in a different position.
- **LowJump** switches earlier at L ≥ 512 for 0 < Q < 256. All three rules keep the same zero-Q behavior.
- **Flex8** rounds Q down to a multiple of 64, capped at 512. **FixedAxes** always sends 256. Each gets a separate repeat. CPU8 and Metal provide single-device comparisons.

Each pair fixes a process, a batch and one of eight frozen D2.2 model fits. Caller time includes routing, allocation, transfers, both solves, synchronization and output restoration. Each time is the median of ten calls. Means weight each pair equally. Savings are one minus the ratio of means. A batch win compares the averages of its eight fit medians. The fits share layouts, and all batches in a session share the large mazes. Repeats add timing information without adding independent inputs.

## Full latency test

Each session must beat both control means and stay within 10% of the faster original control on every pair. Separate decisions apply to the natural (main), crossover (extra) and transfer sweeps. All times are milliseconds. The worst column gives the largest excess over the faster control. The decisions use unrounded integer comparisons.

| Group | Session | Rule | Rule ms | Flex8 | FixedAxes | Within | Worst | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | Direct256 | 11.995 | 13.012 | 12.238 | 89/96 | +16.70% | Fail |
| Main | First | EarlyAxes | 12.300 | 13.012 | 12.238 | 88/96 | +26.09% | Fail |
| Main | First | LowJump | 12.098 | 13.012 | 12.238 | 86/96 | +51.67% | Fail |
| Main | Second | Direct256 | 9.870 | 10.576 | 10.048 | 95/96 | +17.58% | Fail |
| Main | Second | EarlyAxes | 10.048 | 10.576 | 10.048 | 95/96 | +10.85% | Fail |
| Main | Second | LowJump | 9.904 | 10.576 | 10.048 | 93/96 | +17.25% | Fail |
| Extra | First | Direct256 | 9.643 | 10.006 | 9.993 | 110/128 | +24.82% | Fail |
| Extra | First | EarlyAxes | 9.725 | 10.006 | 9.993 | 106/128 | +43.25% | Fail |
| Extra | First | LowJump | 9.728 | 10.006 | 9.993 | 107/128 | +29.27% | Fail |
| Extra | Second | Direct256 | 8.139 | 8.384 | 8.590 | 121/128 | +16.03% | Fail |
| Extra | Second | EarlyAxes | 8.217 | 8.384 | 8.590 | 121/128 | +14.86% | Fail |
| Extra | Second | LowJump | 8.153 | 8.384 | 8.590 | 117/128 | +23.01% | Fail |
| Transfer | First | Direct256 | 15.620 | 16.235 | 15.893 | 57/64 | +22.31% | Fail |
| Transfer | First | EarlyAxes | 15.520 | 16.235 | 15.893 | 59/64 | +18.68% | Fail |
| Transfer | First | LowJump | 15.569 | 16.235 | 15.893 | 58/64 | +22.74% | Fail |
| Transfer | Second | Direct256 | 12.726 | 13.159 | 12.944 | 62/64 | +13.43% | Fail |
| Transfer | Second | EarlyAxes | 12.697 | 13.159 | 12.944 | 62/64 | +11.17% | Fail |
| Transfer | Second | LowJump | 12.601 | 13.159 | 12.944 | 60/64 | +15.41% | Fail |

Direct256 beat both means in **every** row where it was tested, with 231/256 inside the limit on the extra sweep and 119/128 on transfer. Its natural savings against FixedAxes were 1.99% and 1.76%. EarlyAxes and FixedAxes round to the same time in the second natural session. FixedAxes was ahead by about 43 nanoseconds on average.

## Does skipping 192 help?

**Both registered comparisons passed.** On changed batches, both Direct256 and DirectRepeat needed a lower mean and a strict majority of batch wins against EarlyAxes in each session. The two sweeps were judged separately. Pooled rows describe the magnitude only. Here “within” uses EarlyAxes as the reference.

| Group | Session | Rule | Ref ms | Rule ms | Saved | Wins | Batches won | Within |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | Direct256 | 11.971 | 11.519 | +3.77% | 38/48 | 5/6 | 46/48 |
| Main | First | DirectRepeat | 11.971 | 11.563 | +3.41% | 32/48 | 6/6 | 48/48 |
| Main | Second | Direct256 | 10.008 | 9.604 | +4.04% | 43/48 | 6/6 | 48/48 |
| Main | Second | DirectRepeat | 10.008 | 9.633 | +3.74% | 42/48 | 6/6 | 48/48 |
| Main | Pooled | Direct256 | 10.990 | 10.562 | +3.89% | 81/96 | 11/12 | 94/96 |
| Main | Pooled | DirectRepeat | 10.990 | 10.598 | +3.56% | 74/96 | 12/12 | 96/96 |
| Extra | First | Direct256 | 11.035 | 10.856 | +1.62% | 25/40 | 4/5 | 38/40 |
| Extra | First | DirectRepeat | 11.035 | 10.756 | +2.52% | 27/40 | 3/5 | 38/40 |
| Extra | Second | Direct256 | 9.327 | 9.138 | +2.03% | 29/40 | 5/5 | 40/40 |
| Extra | Second | DirectRepeat | 9.327 | 9.103 | +2.39% | 31/40 | 5/5 | 40/40 |
| Extra | Pooled | Direct256 | 10.181 | 9.997 | +1.81% | 54/80 | 9/10 | 78/80 |
| Extra | Pooled | DirectRepeat | 10.181 | 9.930 | +2.46% | 58/80 | 8/10 | 78/80 |

The natural batches were S704, S768, S831, S832, S864 and S895 in each session. The two original comparisons more than 10% above EarlyAxes were first-session S831 with fit 110201 and S704 with fit 110202. The repeat had no such misses on the natural subset.

The GPU did more work. Its mean duration on the changed natural pairs rose from 6.155 to 6.497 ms while total request time fell from 10.990 to 10.562 ms. CPU and GPU work overlap. GPU duration alone would have pointed us in the wrong direction.

On the 96 unchanged natural pairs Direct256 saved 0.49% with 47 wins, while its repeat cost 0.05% more with 46 wins. On 176 unchanged extra pairs the corresponding figures were 0.39% saved with 85 wins and 0.55% more with 89 wins. No transfer batch changed allocation between EarlyAxes and Direct256.

## Should the switch happen even earlier?

**LowJump at 512 failed.** Only six extra batches per session changed. In both sessions it won exactly three of those six batch means against each direct measurement. It needed a strict majority and a lower mean against both. The rule in the table is LowJump. “Within” now uses the listed direct measurement as reference.

| Group | Session | Reference | Ref ms | Rule ms | Saved | Wins | Batches won | Within |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | Direct256 | 10.303 | 9.800 | +4.88% | 6/8 | 1/1 | 8/8 |
| Main | First | DirectRepeat | 10.453 | 9.800 | +6.25% | 7/8 | 1/1 | 8/8 |
| Main | Second | Direct256 | 7.903 | 8.085 | -2.31% | 2/8 | 0/1 | 8/8 |
| Main | Second | DirectRepeat | 8.009 | 8.085 | -0.96% | 2/8 | 0/1 | 8/8 |
| Main | Pooled | Direct256 | 9.103 | 8.942 | +1.76% | 8/16 | 1/2 | 16/16 |
| Main | Pooled | DirectRepeat | 9.231 | 8.942 | +3.13% | 9/16 | 1/2 | 16/16 |
| Extra | First | Direct256 | 10.047 | 10.095 | -0.48% | 25/48 | 3/6 | 36/48 |
| Extra | First | DirectRepeat | 10.300 | 10.095 | +1.99% | 25/48 | 3/6 | 37/48 |
| Extra | Second | Direct256 | 8.322 | 8.402 | -0.96% | 23/48 | 3/6 | 39/48 |
| Extra | Second | DirectRepeat | 8.332 | 8.402 | -0.84% | 24/48 | 3/6 | 40/48 |
| Extra | Pooled | Direct256 | 9.185 | 9.249 | -0.70% | 48/96 | 6/12 | 75/96 |
| Extra | Pooled | DirectRepeat | 9.316 | 9.249 | +0.72% | 49/96 | 6/12 | 77/96 |

The natural comparison above is S512 alone. Both rules kept the same allocation on S128, where Direct256 averaged 6.742 ms against 6.614 ms for Flex8 and 8.812 ms for FixedAxes. It was inside the limit on 15/16 S128 pairs.

### The prediction at 640

We recorded a [separate prediction](second-prediction.md) after seeing the first session and before timing the second. In the reversed extra sweep, LowJump lost all three batch means at L = 512, 544 and 576 and won all three at L = 640, 704 and 767 against **both** direct measurements. Relative to Direct256 it cost 5.70% more in the lower band and saved 3.24% in the upper band. Coverage in that upper band improved from 20/24 to 24/24. In the lower band it fell from 23/24 to 15/24.

**The separate natural S512 prediction failed.** LowJump saved 4.88% against Direct256 on the first batch and lost 2.31% on the second. Q shifted from 127 to 128, so Direct256 sent 64 and then 128. The other fresh S512 batch in session two also had Q = 128 and L = 640, yet LowJump saved 1.20% there. The same wall counts can give different outcomes. See [both references by band](details.md#supplemental-prediction).

<details>
<summary>All crossover mixtures, pooled over both sessions</summary>

GPU columns count small cases sent to Metal. Commas indicate both observed counts. The last column lists counts within the limit out of 16 in EarlyAxes, Direct256, LowJump order. Each S value here uses different mazes from its natural counterpart.

| Batch | Early GPU | Direct GPU | Low GPU | Early ms | Direct ms | Low ms | FixedAxes | Direct vs Early | Low vs Direct | Inside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S160 | 128 | 128 | 128 | 6.747 | 6.717 | 6.657 | 8.745 | +0.45% | +0.88% | 14/15/15 |
| S192 | 64, 128 | 64, 128 | 64, 128 | 6.671 | 6.854 | 6.928 | 8.345 | -2.74% | -1.07% | 16/15/15 |
| S256 | 64, 128 | 64, 128 | 64, 128 | 7.559 | 7.484 | 7.567 | 9.325 | +0.99% | -1.11% | 16/16/16 |
| S320 | 128 | 128 | 128 | 8.198 | 8.064 | 8.234 | 9.348 | +1.64% | -2.11% | 15/16/16 |
| S383 | 128 | 128 | 128 | 8.162 | 8.047 | 8.039 | 8.662 | +1.41% | +0.09% | 14/16/15 |
| S384 | 128 | 128 | 256 | 8.306 | 8.366 | 9.272 | 8.952 | -0.72% | -10.82% | 16/16/6 |
| S416 | 128 | 128 | 256 | 8.958 | 9.008 | 9.310 | 9.260 | -0.56% | -3.36% | 15/14/13 |
| S448 | 64, 128 | 64, 128 | 256 | 8.243 | 8.217 | 8.893 | 8.833 | +0.32% | -8.22% | 15/16/10 |
| S512 | 64, 128 | 64, 128 | 256 | 9.538 | 9.457 | 9.108 | 9.137 | +0.86% | +3.68% | 13/14/16 |
| S576 | 128 | 128 | 256 | 9.842 | 9.904 | 9.213 | 9.355 | -0.63% | +6.97% | 12/10/16 |
| S639 | 64, 128 | 64, 128 | 256 | 10.412 | 10.156 | 9.695 | 9.502 | +2.46% | +4.54% | 10/9/14 |
| S640 | 192 | 256 | 256 | 9.860 | 10.049 | 9.825 | 9.676 | -1.92% | +2.23% | 14/13/13 |
| S672 | 192 | 256 | 256 | 10.046 | 9.688 | 9.896 | 9.555 | +3.56% | -2.15% | 14/16/15 |
| S704 | 192 | 256 | 256 | 10.091 | 9.788 | 9.734 | 9.394 | +3.00% | +0.55% | 13/13/13 |
| S736 | 192 | 256 | 256 | 10.000 | 9.685 | 9.835 | 9.859 | +3.15% | -1.56% | 15/16/15 |
| S767 | 192 | 256 | 256 | 10.907 | 10.775 | 10.842 | 10.715 | +1.21% | -0.62% | 15/16/16 |

</details>

## How stable were the misses?

**Five of eight** natural Direct256 misses used the same CPU and GPU assignments in the same order as FixedAxes, the faster control in all eight. The other three were on S128 once and S512 twice. Overall, Direct256 matched the faster control's assignments on 173/192 pairs. Equal assignments can still differ in selection overhead and execution time.

The three rule columns below count absolute deviations over 10% between each original median and its own repeat. “Repeat inside” counts DirectRepeat against the original controls. The last two fractions start with Direct256 misses. They show how many still missed against the faster repeated control and how many were also missed by DirectRepeat against the original controls.

| Group | Session | Pairs | Flex8 | FixedAxes | Direct256 | Repeat inside | Also vs repeats | Both direct calls missed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 96 | 6 | 10 | 7 | 87 | 4/7 | 3/7 |
| Main | Second | 96 | 2 | 6 | 1 | 95 | 0/1 | 0/1 |
| Extra | First | 128 | 9 | 23 | 9 | 106 | 13/18 | 14/18 |
| Extra | Second | 128 | 5 | 7 | 2 | 124 | 2/7 | 3/7 |
| Transfer | First | 64 | 6 | 8 | 8 | 59 | 6/7 | 1/7 |
| Transfer | Second | 64 | 1 | 3 | 0 | 64 | 1/2 | 0/2 |

Only three of eight natural misses recurred on DirectRepeat against the original controls. In two cases both direct measurements missed against both sets of controls. All eight original misses count. The [exploratory analysis](next.md) includes code to check assignment matches.

## Correctness and scope

The [first](first.json) and [reversed](second.json) sessions ran at revisions `2ff22a4` and `bb95101` with identical timed code. They added **147,712 fresh layouts** after excluding prior layouts up to rotation and reflection, ignoring endpoints. Longest reference paths were 1,520 and 1,556 steps. All 576 checkpoints and 280 new input panels matched their records.

All **57,600 timed calls** passed, representing **125,337,600 repeated maze solves**. Every path mask matched at the earliest tick 2d + 1 for distance d. Maximum recorded drift was 5.96 × 10⁻⁸. There were no additional probes, timeouts or timing retries. This tests dispatch for frozen models. It does not establish a gain in learning, maze accuracy or Jacobian guidance.

The test used one 12-core Apple M4 Pro on macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. Median block-start load was 14.16 (range 7.91–27.22) and 8.60 (6.57–10.45). The two timing windows lasted 526.6 and 437.4 seconds. Order, layouts and system load all differed, so a cross-session change in absolute time cannot be attributed to one factor.

## Next test

Try a live switch at L ≥ 640 for positive Q below 256. Include multiple independent batches at L = 640 and vary Q across 127 and 128. Keep repeated calls with identical assignments. The [estimate from existing calls](next.md) improves the crossover count but leaves eight natural misses. Record CPU completion and GPU wait times separately to see where those losses arise.

## Reproduce the results

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The CPU replay regenerates inputs from seeds, checks the source, model pins, assignments and work, and scores the recorded timings. Download [results.html](results.html) and open it locally for the interactive view.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d34.report --out "$out/replay"
cmp experiments/d34/results.html "$out/replay/results.html"
cmp experiments/d34/summary.json "$out/replay/summary.json"
cmp experiments/d34/details.md "$out/replay/details.md"
python3 -m pytest -q code/tests/test_d34.py
```

For new measurements use macOS, Metal and clang++ with the SDK. Each command needs a fresh destination. Session two regenerates and checks the published first input manifest before building its batches. Both accept `--prior-archive` with the D3.3 study ZIP pinned in the protocol. The recorded sessions used this shortcut. Offline replay needs no archive.

```sh
python3 -m scripts.d34.run first --cache "$out/first" --out "$out/first.json"
python3 -m scripts.d34.run second --cache "$out/second" --out "$out/second.json"
```

For a later experiment start with `_, seen = scripts.d34.data.exclusions()`. Call `generate(session, seen)` from the same module for first and second, in sequence, verifying each input manifest. That leaves **812,416 distinct layouts** to exclude.
