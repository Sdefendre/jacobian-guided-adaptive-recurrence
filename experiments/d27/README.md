# D2.7 · Which mazes benefit from GPU assignment?

**The density rule missed the primary target.** Across two sessions, Dense8 saved at least 10% over the faster of a random and a fixed quarter in **33 of 80** mixed comparisons. It won 55 outright and reduced mean time by 7.31%. At zero rooms, counting open cells made the mean request **19.38% slower** than the faster simple split.

**Span8 was the more reliable way to share work.** It samples four cells along each interior line to flag potential walls. Against the faster of two eight-worker CPU implementations it won **91/96** comparisons over all room shares and saved **10.45%** on average. It cleared the 10% margin in **61/96**, short of the registered 96. This was a secondary test.

[Offline comparison](results.html) · [Protocol](protocol.md) · [Code](../../code/scripts/d27/) · [Tests](../../code/tests/test_d27.py) · [First session](first.json) · [Second session](second.json) · [Follow-up](islands.json)

Download the HTML and open it locally. Choose a comparator, session and fitted model. Select a room share to see the paired times, GPU composition and ranking. Choose **Island check** for the separate follow-up.

## What changed from D2.6

In [D2.6](../d26/README.md), the densest quarter contained all the small room mazes. Here we randomized input order, varied room prevalence and used fresh layouts in both sessions. Each request returned paths and stopping ticks for 2,048 small (33×33) and 128 large (65×65) mazes. Each hybrid sent exactly 512 small mazes to Metal. Eight CPU workers took the rest using the same queue, large grids first. The dispatcher only sees tokens, a frozen model and a random seed.

- **Tail8** takes the last quarter of the shuffled input. **Random8** uses a seeded draw without replacement. **Sort8** uses exactly that draw and orders it by density.
- **Dense8** counts nonzero cells and sends the 512 densest grids. **Span8** samples rows and columns 4 through 28 at offsets 4, 12, 20 and 28. It sends the 512 grids with the fewest lines whose four samples are all walls.
- The **simple split** comparator picks the faster of Tail8 and Random8 separately for each pair. The **CPU** comparator does the same with CPU8 (contiguous shards) and Queue8 (shared queue). Metal alone is the eighth strategy. These faster-of-two comparisons are retrospective baselines.

Each pair fixes the session, mixture and fit. Eight balanced calls per strategy produce a median. All times include selection, transfers, waiting and reassembly. Percentages are one minus the ratio of means. Parentheses show the number of paired medians that cleared 10%, using integer times. Negative savings mean slower requests. The same eight fits share each batch, so the counts describe paired observations.

## Results by room share

Times are mean ± sample SD in milliseconds across eight fits. The two 100% rows are negative controls excluded from the primary test.

| Session | Rooms | Dense8 | Simple split | Dense8 saving | Span8 | Span8 saving |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 0% | 13.28 ± 1.88 | 11.90 ± 1.13 | −11.59% (0/8) | 10.22 ± 0.55 | 14.17% (6/8) |
| 1 | 12.5% | 12.81 ± 0.67 | 14.94 ± 2.25 | 14.24% (4/8) | 11.11 ± 2.17 | 25.64% (7/8) |
| 1 | 25% | 10.54 ± 0.92 | 14.06 ± 2.35 | 25.04% (6/8) | 10.93 ± 1.42 | 22.28% (5/8) |
| 1 | 50% | 11.03 ± 1.85 | 12.89 ± 1.63 | 14.46% (4/8) | 10.22 ± 0.67 | 20.73% (6/8) |
| 1 | 75% | 10.25 ± 1.62 | 11.40 ± 1.70 | 10.12% (3/8) | 10.51 ± 1.82 | 7.82% (3/8) |
| 1 | 100% | 9.76 ± 1.07 | 9.68 ± 0.87 | −0.82% (0/8) | 9.89 ± 1.23 | −2.19% (0/8) |
| 2 | 0% | 17.35 ± 1.19 | 13.75 ± 2.78 | −26.12% (0/8) | 11.38 ± 3.06 | 17.27% (6/8) |
| 2 | 12.5% | 12.34 ± 1.78 | 13.86 ± 2.70 | 11.01% (5/8) | 11.18 ± 2.52 | 19.34% (5/8) |
| 2 | 25% | 11.74 ± 2.98 | 13.52 ± 2.00 | 13.15% (4/8) | 12.05 ± 3.27 | 10.86% (3/8) |
| 2 | 50% | 11.55 ± 3.38 | 13.51 ± 2.17 | 14.45% (4/8) | 11.77 ± 3.32 | 12.86% (4/8) |
| 2 | 75% | 12.09 ± 3.12 | 12.83 ± 2.22 | 5.77% (3/8) | 12.22 ± 3.46 | 4.80% (3/8) |
| 2 | 100% | 10.55 ± 3.22 | 10.08 ± 2.78 | −4.73% (0/8) | 10.53 ± 2.84 | −4.50% (0/8) |

Session one passed 17/40 mixed comparisons and session two passed 16/40 for Dense8. When every small maze was a room, Dense8 and Tail8 sent the same cases in the same order. Dense8 averaged 10.16 ms versus 9.88 ms for Tail8. It won 6/16 with zero passes. Its assignment took about 0.48 ms versus 0.001 ms for slicing. Some assignment work overlaps CPU execution.

### What helped?

| Mixed batches only | Mean saving | Wins | ≥10% |
|---|---:|---:|---:|
| Dense8 vs simple split | 7.31% | 55/80 | 33/80 |
| Dense8 vs Random8 | 18.22% | 68/80 | 56/80 |
| Dense8 vs Tail8 | 10.20% | 57/80 | 38/80 |
| Sort8 vs Random8 | 12.34% | 67/80 | 46/80 |
| Span8 vs simple split | 15.90% | 67/80 | 48/80 |
| Span8 vs Dense8 | 9.27% | 44/80 | 29/80 |

Sorting a random selection improved mean caller time even when membership stayed fixed. Changing the selection produced the biggest difference on the two no-room batches. Dense8 sent an average of 283 slalom and 229 island mazes. Span8 sent 512 islands each time. Mean GPU command duration fell from 12.03 to 5.63 ms, and caller time from 15.31 to 10.80 ms. Span8 beat Dense8 by at least 10% in **16/16** pairs here. It was fastest overall in 15/16.

At 25% rooms, Dense8 picked only rooms and was fastest in 10/16 pairs. This contrast motivated the separate follow-up below.

### Sharing work against the faster CPU implementation

All six room shares count toward this test. The CPU comparator averaged 12.28 ± 2.42 ms. The final column gives the worst paired saving.

| Hybrid | Time (ms) | Saving | Wins | ≥10% | Worst |
|---|---:|---:|---:|---:|---:|
| Span8 | 11.00 ± 2.38 | 10.45% | 91/96 | 61/96 | −14.48% |
| Dense8 | 11.94 ± 2.82 | 2.79% | 67/96 | 46/96 | −70.09% |
| Sort8 | 12.76 ± 2.41 | −3.91% | 45/96 | 21/96 | −50.35% |
| Tail8 | 13.06 ± 2.89 | −6.31% | 44/96 | 27/96 | −96.45% |
| Random8 | 14.25 ± 2.92 | −16.03% | 29/96 | 14/96 | −77.46% |

Span8 beat the CPU comparator in 43/48 pairs in session one and 48/48 in session two, saving 8.86% and 11.85% respectively. Across the 96 pairs the fastest strategy was Span8 40 times, Dense8 35, Tail8 11, Sort8 six, Random8 two and Queue8 two. Neither CPU8 nor Metal alone won a pair.

## Follow-up on new no-room batches

We [registered a separate check](island-protocol.md) after inspecting the two main sessions. The new session varied how many of the 2,048 small mazes were islands. Each of the six mixes used a fresh small batch. The other small mazes were slalom and forks. Span8 never sent a fork to Metal in this session. The following times are in milliseconds. Each savings column compares Span8 against the indicated baseline.

| Islands available | GPU islands / slalom | Span8 | Dense8 | vs Dense8 | vs CPU | vs simple split |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 / 512 | 12.93 ± 2.18 | 12.13 ± 2.43 | −6.60% (2/8) | −38.81% (0/8) | −20.59% (0/8) |
| 256 | 256 / 256 | 11.71 ± 0.88 | 12.90 ± 2.85 | 9.19% (3/8) | −21.15% (0/8) | 7.44% (4/8) |
| 512 | 512 / 0 | 8.04 ± 0.51 | 12.39 ± 2.29 | 35.08% (8/8) | 16.71% (8/8) | 29.34% (8/8) |
| 683 | 512 / 0 | 8.03 ± 0.30 | 13.58 ± 3.40 | 40.90% (8/8) | 15.00% (6/8) | 26.61% (7/8) |
| 1024 | 512 / 0 | 8.26 ± 0.30 | 13.51 ± 2.36 | 38.85% (8/8) | 13.88% (8/8) | 33.34% (8/8) |
| 1536 | 512 / 0 | 8.02 ± 0.31 | 12.10 ± 2.33 | 33.75% (7/8) | 13.03% (7/8) | 19.55% (6/8) |

- **Replication passed.** With 683 islands, matching the previous no-room proportion, Span8 saved 40.90% over Dense8. All eight pairs cleared 10%. The smallest saving was 18.67%.
- **Transfer narrowly missed.** With 512, 1,024 or 1,536 islands, Span8 saved 36.00% over Dense8 and 14.57% over the faster CPU on average. It won all 24 pairs against each, with 23/24 passes against each. Against Dense8, fit 110202 with 1,536 islands took 7.953271 vs 8.833250 ms. Its **9.962%** saving falls below 10%.
- **Stress exposed a limit.** At zero or 256 islands Span8 beat the CPU comparator only once in 16 pairs. It took 29.82% more time on average. With zero islands, all 512 GPU cases were slalom mazes.

Across the four follow-up mixes with at least 512 islands, Span8 ranked first among all eight strategies in **32/32** comparisons. It took 8.09 ms on average versus 12.89 ms for Dense8 and 9.48 ms for the faster CPU, savings of **37.29%** and **14.68%**. Pooling all six follow-up mixes, Span8 took 0.17% more time than the faster CPU. The composition and the difficulty of the batches changed together. The apparent boundary at 512 reflects the fixed GPU quota on this generator. It needs testing on other workloads.

### Next test

The dispatcher can observe blocked-line counts without using family labels. After timing, we examined the largest such count among the 512 selected mazes. It was 1 for each of the 12 main batches. In ascending order of island availability it was **8, 8, 5, 1, 0, 0** in the follow-up. A future experiment could route the whole request to Queue8 when that count exceeds 5, charging for the inspection. This threshold was suggested by the results. We have no live timing for that combined rule.

## Integrity and scope

- The two main sessions used 24,832 new layouts and the follow-up used 12,416 more. We excluded the 27,264 prior D2.2–D2.6 layouts and checked every new one for rotation or reflection overlap, ignoring endpoints. The longest reference paths were 1,510, 1,564 and 1,554 steps.
- All **13,369,344** main predictions (6,144 calls) and **6,684,672** follow-up predictions (3,072 calls) matched the canonical paths at the earliest tick of 2d + 1 for distance d. These counts include repetitions. There were zero timeouts and zero extra probe columns. The largest recorded drift was about 5.96 × 10⁻⁸.
- Median one-minute load at block start was 16.46, 16.74 and 6.21 in recording order. All met the target of at most 32. Load and device conditions vary on a shared Mac. Compare strategies within blocks. Absolute times across sessions do not isolate the impact of changing layouts.
- This is a scheduling result on one 12-core Apple M4 Pro with macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. We used the same eight D2.2 model fits, full squaring, temperature 0.24 and stay gate throughout. We did not test Jacobian probes or new training.

## Reproduction

The main protocol was committed at `e158103`, the frozen scorer at `3df5ee1`, and the second recording used the same code at `0781de5`. The follow-up used `3aa6a5e` after its protocol at `92cb380`. All three recordings share the same measurement source hash. The offline audit rebuilds all layouts and checks the schedules, assignment order, reference masks and ticks, per-maze work digests, paired medians and decisions. It does not remeasure device speed.

The original recordings store one aggregate Metal duration per request. The two individual command times for each of the 1,152 Metal-only calls cannot be recovered. Replay accepts this older format only for the [pinned files and compatible reader](../../code/scripts/recordings.py). Both old and new records must fit selection and GPU time within the caller's elapsed time.

Install [dependencies](../../code/requirements.txt) and run from the repository root. Offline replay needs no GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d27.report --out "$out/report.html"
cmp experiments/d27/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d27.py
```

New timings require Apple Metal, clang++ and the macOS SDK. Use fresh destinations and separate processes. Later sessions regenerate earlier exclusions and check them against the committed manifests. Caches contain the NPZ panels and per-block checkpoints.

```sh
python3 -m scripts.d27.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d27.run second --out "$out/second.json" --cache "$out/second"
python3 -m scripts.d27.islands --records "$out" --out "$out/islands.json" --cache "$out/islands"
python3 -m scripts.d27.report --records "$out" --out "$out/new-report.html"
```

The island runner uses `--records` to check the two main sessions' layout manifests. Omit it to regenerate the exclusions against the published sessions. The report requires all three sessions to use the same scorer. New recordings use format version 2 and include the follow-up generator in the source hash. Each `command_ns` pair stores the separately rounded Metal durations for the 33×33 and 65×65 batches, with zero for a CPU-only side. Their sum is `device_ns`. Each maze must have a positive integral column count before the work digest is computed.

To reproduce the post-study diagnostic with the generated caches, use each session's small NPZ panels in seed order. Concatenate one slot at a time, call `scripts.d27.dispatch.blocked(x)` on its token arrays, and take the 512th smallest score. This statistic is independent of input order.
