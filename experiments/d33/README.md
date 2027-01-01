# D3.3 · When should the GPU take more mazes?

[Plan](plan.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Every batch and miss](details.md) · [Unrounded results](summary.json) · [Code](../../code/scripts/d33/)

**Two narrower gains replicated. The full adaptive rule fell short.** On the 24 natural batches EarlyAxes averaged **10.091 ms** against 10.143 for StepAxes, 10.592 for Flex8 and 10.097 for FixedAxes. It stayed within 10% of the faster control on **179/192** pairs, up from 169/192 for StepAxes. The target was 192/192 and a lower mean than both controls in each session. EarlyAxes also trailed FixedAxes in session one.

- **Allocating 192 cases earlier** saved 4.45% against StepAxes on the 16 additional batches affected. Coverage rose from 81/128 to 118/128.
- **Ordering the same 256 GPU cases** saved 19.18% in GPU time and 3.32% in end-to-end time on the seven natural batches where the order changed. The repeats saved 19.86% and 3.33% respectively. Across the full natural sweep, the original caller saving was 0.75%.
- **Sending 256 instead of 192** looks more promising still. We recorded this [additional prediction](second-prediction.md) after session one. In session two both 256-case measurements beat 192 on all eight affected batch means. The original saved 3.07% and the repeat saved 2.97%.

The results concern scheduling on one Apple M4 Pro with eight frozen model fits. They establish no change in model accuracy, training or Jacobian methods.

## What changed

[D3.2](../d32/README.md) combined an earlier GPU step and a CPU fallback in Guard8. Here EarlyAxes keeps the earlier step alone. Every call solves 2,048 small 33×33 mazes plus 128 large 65×65 mazes. Eight CPU workers start the large grids while the caller scores sampled rows and columns of the small grids. Q counts grids scoring at most five. L counts grids scoring at most 15.

| Rule | Small cases on Metal |
| --- | --- |
| Flex8 | Q rounded down to a multiple of 64, capped at 512 |
| Fixed256 | 256, with stable ordering by score |
| FixedAxes | 256, with Axes tie ordering |
| StepAxes | Flex8, except at Q < 256. There it sends 192 for L = 896–1,023 and 256 for L ≥ 1,024. |
| EarlyAxes | StepAxes with one change. Send 192 when 0 < Q < 256 and L = 768–895. |

Lowest scores go first. After selecting members, Axes moves selected score-six cases with evidence of walls in both orientations ahead of one-orientation cases with the same score. Other ties keep input order. CPU queues follow the same score bands throughout. The dispatchers use input grids only.

CPU8 and Metal supply single-device references. FlexRepeat, FixedRepeat and StableRepeat repeat Flex8, FixedAxes and Fixed256 at separate points in the balanced schedule. All ten strategies run ten times per pair. The clock includes selection, gathering, transfers, solving, synchronization and restoration. Setup, warmup and validation are outside it.

## Full-sweep decision

A pair is one batch, session and fit. We use the median of ten timed calls and weight pairs equally. A positive saving is one minus the ratio of mean times, expressed as a percentage. “Within” counts pairs at most 10% slower than the faster of Flex8 and FixedAxes. Worst is the largest overhead relative to that control. Times are milliseconds per full request.

The main sweep uses 64 islands, 64 rooms, S slaloms and 1,920 − S forks. The extra batches target neighboring S values. Transfer changes the family composition. All are freshly shuffled and unfiltered. We score each group separately. Each group of eight fits within one batch shares the same layouts.

| Group | Session | Rule | Rule ms | Flex8 | FixedAxes | Within | Worst | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | EarlyAxes | 11.092 | 11.585 | 11.052 | 85/96 | +22.33% | Fail |
| Main | First | StepAxes | 11.178 | 11.585 | 11.052 | 82/96 | +22.16% | Fail |
| Main | Second | EarlyAxes | 9.091 | 9.600 | 9.142 | 94/96 | +21.15% | Fail |
| Main | Second | StepAxes | 9.108 | 9.600 | 9.142 | 87/96 | +15.76% | Fail |
| Extra | First | EarlyAxes | 10.580 | 10.960 | 10.065 | 80/96 | +41.55% | Fail |
| Extra | First | StepAxes | 10.890 | 10.960 | 10.065 | 63/96 | +26.03% | Fail |
| Extra | Second | EarlyAxes | 8.518 | 8.789 | 8.315 | 89/96 | +14.07% | Fail |
| Extra | Second | StepAxes | 8.800 | 8.789 | 8.315 | 69/96 | +23.78% | Fail |
| Transfer | First | EarlyAxes | 13.740 | 14.306 | 14.078 | 60/64 | +15.11% | Fail |
| Transfer | First | StepAxes | 13.829 | 14.306 | 14.078 | 59/64 | +16.27% | Fail |
| Transfer | Second | EarlyAxes | 11.501 | 11.792 | 11.615 | 63/64 | +12.58% | Fail |
| Transfer | Second | StepAxes | 11.559 | 11.792 | 11.615 | 63/64 | +18.58% | Fail |

EarlyAxes saved 4.73% against Flex8 and 0.51% against StepAxes overall on the main sweep. Its pooled advantage over FixedAxes was just 0.055%. In an exploratory check, EarlyAxes saved 27.05% on S128 against FixedAxes but took 1.92% more time over the other eleven mixtures. The full decision includes all twelve.

## Did the earlier step help?

**Yes in both sessions.** The [predeclared comparison](protocol.md#two-narrower-questions) requires a lower mean and no loss of coverage against StepAxes on the extra batches where the quota changes. Eight of twelve extra batches per session qualified. The earlier step won 107/128 pairs and 15/16 batch means. On unchanged extra batches the saving was 0.06% with 32/64 wins.

“Changed” and “Same” refer to the additional batches. S704 main and Half forks are separate checks in the natural and transfer groups respectively. Inside counts use the original faster control.

| Session | Group | StepAxes | EarlyAxes | Saved | Pairs won | Batches won | Step inside | Early inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | Changed | 11.037 | 10.583 | +4.12% | 50/64 | 7/8 | 41 | 56 |
| First | Same | 10.596 | 10.574 | +0.21% | 15/32 | 3/4 | 22 | 24 |
| First | S704 main | 10.993 | 10.091 | +8.20% | 8/8 | 1/1 | 5 | 7 |
| First | Half forks | 12.118 | 12.182 | -0.53% | 4/8 | 0/1 | 8 | 8 |
| Second | Changed | 8.828 | 8.400 | +4.86% | 57/64 | 8/8 | 40 | 62 |
| Second | Same | 8.744 | 8.754 | -0.12% | 17/32 | 2/4 | 29 | 27 |
| Second | S704 main | 9.032 | 8.430 | +6.66% | 8/8 | 1/1 | 4 | 8 |
| Second | Half forks | 10.392 | 10.319 | +0.70% | 5/8 | 1/1 | 8 | 8 |
| Pooled | Changed | 9.933 | 9.491 | +4.45% | 107/128 | 15/16 | 81 | 118 |
| Pooled | Same | 9.670 | 9.664 | +0.06% | 32/64 | 5/8 | 51 | 51 |
| Pooled | S704 main | 10.013 | 9.261 | +7.51% | 16/16 | 2/2 | 9 | 15 |
| Pooled | Half forks | 11.255 | 11.251 | +0.04% | 9/16 | 1/2 | 16 | 16 |

### Supplemental mixtures

The following rows pool both sessions descriptively. The two unchanged neighbors are S639 and S768. Every tested S in between had lower mean caller time with the earlier allocation.

| S | Batches | Step GPU | Early GPU | StepAxes | EarlyAxes | Saved | Wins | Step inside | Early inside |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 639 | 4 | 64, 128 | 64, 128 | 9.518 | 9.435 | +0.88% | 17/32 | 21 | 22 |
| 640 | 4 | 64, 128 | 192 | 9.488 | 9.186 | +3.18% | 26/32 | 21 | 30 |
| 672 | 2 | 64, 128 | 192 | 9.962 | 9.262 | +7.02% | 16/16 | 6 | 14 |
| 704 | 4 | 128 | 192 | 9.856 | 9.353 | +5.10% | 27/32 | 23 | 31 |
| 736 | 2 | 64, 128 | 192 | 10.353 | 9.716 | +6.15% | 15/16 | 11 | 16 |
| 767 | 4 | 128 | 192 | 10.231 | 9.937 | +2.87% | 23/32 | 20 | 27 |
| 768 | 4 | 192 | 192 | 9.821 | 9.893 | -0.73% | 15/32 | 30 | 29 |

In the main sweep S704 was the only mixture that changed quota. EarlyAxes saved 7.51% and won all 16 fit comparisons on its two batches. Half forks kept the 256-case quota and both rules stayed inside on 16/16. Across all transfer mixtures EarlyAxes covered 123/128. EarlyAxes and StepAxes assigned identical work on transfer. Differences there reflect timing variation or selection overhead.

## Does ordering at 256 replicate?

**Yes on the natural batches where the order changed.** The requirement was at least a 10% reduction in mean GPU time and a lower caller mean, for each measurement in each session. The ordering changed in three batches in the first session and four in the second. Original GPU time fell from 7.367 to 5.955 ms with 55/56 wins. Caller time fell from 10.732 to 10.376 ms. CPU work overlaps GPU execution, so caller savings can be much smaller.

The original comparison is FixedAxes against Fixed256. The repeat compares FixedRepeat against StableRepeat. Pair and batch wins use caller time. The repeated comparisons share the layouts. They do not double the sample size.

| Group | Session | Order | Batches | Caller | GPU | Pairs | Batches won | Repeat caller | Repeat GPU | Repeat pairs | Repeat batches won |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | changed | 3 | +2.27% | +20.42% | 19/24 | 3/3 | +4.42% | +23.43% | 17/24 | 3/3 |
| Main | Second | changed | 4 | +4.11% | +18.20% | 26/32 | 4/4 | +2.49% | +16.99% | 22/32 | 2/4 |
| Main | Pooled | changed | 7 | +3.32% | +19.18% | 45/56 | 7/7 | +3.33% | +19.86% | 39/56 | 5/7 |
| Main | Pooled | same | 17 | -0.39% | -0.47% | 59/136 | 10/17 | -0.14% | +0.32% | 60/136 | 8/17 |
| Main | Pooled | all | 24 | +0.75% | +6.27% | 104/192 | 17/24 | +0.93% | +7.07% | 99/192 | 13/24 |
| Extra | Pooled | changed | 5 | +10.62% | +23.30% | 37/40 | 5/5 | +8.80% | +23.49% | 35/40 | 5/5 |
| Extra | Pooled | same | 19 | -1.01% | -0.49% | 63/152 | 7/19 | -0.65% | +0.26% | 60/152 | 6/19 |
| Extra | Pooled | all | 24 | +1.53% | +5.42% | 100/192 | 12/24 | +1.38% | +5.99% | 95/192 | 11/24 |
| Transfer | Pooled | changed | 2 | +0.01% | +3.32% | 8/16 | 1/2 | -0.05% | +2.49% | 10/16 | 1/2 |
| Transfer | Pooled | same | 14 | +0.15% | -0.25% | 58/112 | 8/14 | +0.05% | -0.48% | 54/112 | 7/14 |
| Transfer | Pooled | all | 16 | +0.13% | +0.29% | 66/128 | 9/16 | +0.04% | -0.02% | 64/128 | 8/16 |

The order stayed the same on 17/24 natural batches. Checking ties still costs time. On transfer, even the two changed batches showed little caller benefit. The timing results alone do not identify a hardware mechanism.

## Why test 256 sooner?

The 192-case step improved on StepAxes. Yet in session one FixedAxes beat 192 on every affected extra batch mean. Before the second session started timing, we recorded a [prediction](second-prediction.md) in `5829236`. For session two each 256-case measurement had to beat EarlyAxes in mean caller time and win a strict majority of affected batch means. **Both won 8/8.** The extra check of 64/64 inside for FixedAxes also repeated.

The following table uses **EarlyAxes at 192 as the reference**, unlike the full-sweep decision. “Inside” means at most 10% slower than EarlyAxes. The two calls at 256 use Axes and the same larger membership. The suffix is the slot within the extra sweep.

| Session | Batch | 192 ms | 256 ms | Saved | Wins | Inside | Repeat ms | Saved | Wins | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | All | 10.583 | 10.171 | +3.89% | 50/64 | 64/64 | 10.250 | +3.15% | 48/64 | 62/64 |
| First | S640-2 | 10.725 | 10.456 | +2.51% | 6/8 | 8/8 | 10.021 | +6.57% | 7/8 | 8/8 |
| First | S672-3 | 10.343 | 10.101 | +2.33% | 6/8 | 8/8 | 10.328 | +0.14% | 5/8 | 8/8 |
| First | S704-4 | 10.432 | 10.095 | +3.23% | 7/8 | 8/8 | 9.984 | +4.29% | 6/8 | 8/8 |
| First | S736-5 | 10.543 | 10.370 | +1.65% | 7/8 | 8/8 | 10.409 | +1.27% | 7/8 | 7/8 |
| First | S767-6 | 11.027 | 10.305 | +6.55% | 8/8 | 8/8 | 10.762 | +2.40% | 6/8 | 7/8 |
| First | S640-9 | 10.255 | 9.901 | +3.45% | 5/8 | 8/8 | 10.413 | -1.54% | 4/8 | 8/8 |
| First | S704-10 | 10.119 | 9.798 | +3.17% | 5/8 | 8/8 | 10.045 | +0.73% | 6/8 | 8/8 |
| First | S767-11 | 11.220 | 10.341 | +7.84% | 6/8 | 8/8 | 10.036 | +10.55% | 7/8 | 8/8 |
| Second | All | 8.400 | 8.142 | +3.07% | 56/64 | 64/64 | 8.150 | +2.97% | 53/64 | 64/64 |
| Second | S640-2 | 7.866 | 7.662 | +2.59% | 7/8 | 8/8 | 7.788 | +1.00% | 6/8 | 8/8 |
| Second | S672-3 | 8.182 | 7.721 | +5.63% | 8/8 | 8/8 | 7.843 | +4.15% | 8/8 | 8/8 |
| Second | S704-4 | 8.404 | 8.228 | +2.10% | 6/8 | 8/8 | 8.311 | +1.11% | 5/8 | 8/8 |
| Second | S736-5 | 8.890 | 8.487 | +4.53% | 8/8 | 8/8 | 8.306 | +6.57% | 8/8 | 8/8 |
| Second | S767-6 | 8.594 | 8.248 | +4.02% | 8/8 | 8/8 | 8.289 | +3.55% | 8/8 | 8/8 |
| Second | S640-9 | 7.896 | 7.730 | +2.10% | 6/8 | 8/8 | 7.631 | +3.36% | 6/8 | 8/8 |
| Second | S704-10 | 8.459 | 8.249 | +2.48% | 6/8 | 8/8 | 8.293 | +1.96% | 6/8 | 8/8 |
| Second | S767-11 | 8.906 | 8.809 | +1.09% | 7/8 | 8/8 | 8.739 | +1.88% | 6/8 | 8/8 |

Across both sessions the original 256-case arm saved 3.53%, won 106/128 fits and improved all 16 batch means. It was within 10% of EarlyAxes on all 128 comparisons. The repeat was inside on 126/128. Against the faster original control, FixedAxes itself was inside on 126/128. This test changes the number of GPU cases as well as membership.

## Timing variation and correctness

Both processes passed the starting load check (5.04 and 8.27). Median block-start loads were 8.00 and 8.51, with observed ranges 5.04–22.20 and 5.55–10.09. Other work, including a test suite and browser GPU activity, overlapped part of the benchmark. Use the paired comparisons within sessions. The difference between sessions cannot be assigned to load alone.

Control columns count absolute differences over 10% between repeat and original. The final columns count original misses that also exceeded the faster repeat by more than 10%, divided by the original misses. Ten of 13 natural EarlyAxes misses persisted. On transfer none of its five misses persisted. Every original miss still counts.

| Group | Session | Pairs | Flex8 | FixedAxes | Fixed256 | Early also over | Step also over |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 96 | 9 | 4 | 11 | 9/11 | 7/14 |
| Main | Second | 96 | 2 | 1 | 0 | 1/2 | 5/9 |
| Extra | First | 96 | 7 | 9 | 9 | 10/16 | 21/33 |
| Extra | Second | 96 | 1 | 1 | 3 | 3/7 | 16/27 |
| Transfer | First | 64 | 3 | 5 | 5 | 0/4 | 3/5 |
| Transfer | Second | 64 | 0 | 2 | 1 | 0/1 | 0/1 |

- The [first](first.json) and [second](second.json) processes used revisions `101f81e` and `3fa970e` with identical timed code. The two sessions added **131,328 fresh layouts**. Their longest reference paths were 1,504 and 1,512 steps.
- **51,200 calls** produced **111,411,200 repeated maze solves**. Every mask matched the reference at the earliest tick 2d + 1 for distance d. Maximum recorded drift was 5.96 × 10⁻⁸. There were no timeouts, extra probes or performance retries. All 512 block checkpoints matched the recordings.
- The environment was an Apple M4 Pro with 12 CPU cores, macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0.

## Next test

Test a direct jump to 256 at L ≥ 768 for 0 < Q < 256 on fresh data. Keep the lower allocation for sparse batches. Include more mixtures between S128 and S640 to locate the switch. Keep the repeated controls and the same main and transfer criteria. An [exploratory estimate](next.md) suggests the direct jump could improve the mean but still miss the ceiling. A live run must charge the new rule for its own selection and execution.

## Reproduce the results

From the repository root install the [dependencies](../../code/requirements.txt). A CPU-only replay rebuilds the panels in order from seeds, checks model pins and source, recomputes memberships and work, and scores the recorded calls. The [browser report](results.html) is self-contained. Download it and open it locally.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d33.report --out "$out/replay"
cmp experiments/d33/results.html "$out/replay/results.html"
cmp experiments/d33/summary.json "$out/replay/summary.json"
cmp experiments/d33/details.md "$out/replay/details.md"
python3 -m pytest -q code/tests/test_d33.py
```

The live benchmark requires macOS, Metal and clang++ with the SDK. Use fresh destinations. The second command verifies the regenerated first-session input manifest against the published recording. These runs recreate the same seeded workloads. Timing varies with the machine and its load.

```sh
python3 -m scripts.d33.run first --cache "$out/first" --out "$out/first.json"
python3 -m scripts.d33.run second --cache "$out/second" --out "$out/second.json"
```

For faster live setup, both commands accept `--prior-archive` with the D3.2 study ZIP pinned in the [protocol](protocol.md). The reported timings used this shortcut. The offline replay does not require any archive.

For later studies call `scripts.d33.data.exclusions()` and then `generate(session, seen)` for first and second in that order, verifying each input manifest. The resulting set contains **664,704 distinct layouts**, ignoring endpoints, rotations and reflections.
