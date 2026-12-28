# D2.8 · When should the GPU sit out?

**A smaller GPU batch worked better than an all-or-nothing switch.** Flex8, the prespecified secondary candidate, beat both fixed branches on average in both sessions and met the 10% overhead limit in **128/128** main comparisons. It averaged **8.32 ms** per request, saving **7.96%** against Fixed256, the fastest single fixed policy across the main workload.

Gate8, the primary candidate, beat both fixed means but missed the limit three times. Both candidates missed once on the separate transfer test. This supports variable GPU batch sizes on the tested M4 Pro. It does not establish a guarantee across workloads or a Jacobian advantage.

[Interactive report](results.html) · [Protocol](protocol.md) · [Interrupted attempt](interruption.md) · [First complete session](first.json) · [Second session](second.json) · [Code](../../code/scripts/d28/) · [Tests](../../code/tests/test_d28.py)

Download the HTML and open it locally. Choose a policy, mixture group and session. Select a batch and fitted model to see the route, GPU membership and paired times. For the shared failure, choose Transfer, Second, Slalom-heavy and fit 110202.

## Registered decisions

The pass criterion required a lower mean than each fixed branch separately in both sessions and no more than 10% extra time versus the faster branch in every pair. Times are milliseconds per request. The final column gives the largest slowdown.

| Group | Session | Candidate | Mean | Queue8 | Fixed512 | Within 10% | Worst |
|---|---|---|---:|---:|---:|---:|---:|
| Main | First | Gate8 | 8.540 | 9.243 | 10.111 | 61/64 | +14.39% |
| Main | First | Flex8 | 8.297 | 9.243 | 10.111 | 64/64 | +9.69% |
| Main | Second | Gate8 | 8.699 | 9.196 | 10.165 | 64/64 | +6.38% |
| Main | Second | Flex8 | 8.337 | 9.196 | 10.165 | 64/64 | +6.68% |
| Transfer | First | Gate8 | 9.361 | 9.761 | 11.263 | 32/32 | +9.27% |
| Transfer | First | Flex8 | 9.024 | 9.761 | 11.263 | 32/32 | +8.07% |
| Transfer | Second | Gate8 | 9.781 | 10.208 | 11.439 | 31/32 | +23.42% |
| Transfer | Second | Flex8 | 9.411 | 10.208 | 11.439 | 31/32 | +22.52% |

**Within 10% does not mean faster.** Flex8 won 96 of 128 main pairs against the faster branch, saved 3.17% on average against that comparator and was fastest among all eight strategies in 70 pairs. Its worst slowdown was 9.69%. Gate8 selected the branch that proved faster in 118/128 pairs, yet its measured mean was 0.35% slower than the per-pair hindsight comparator.

## What the dispatcher sees

A request contains 2,048 shuffled 33×33 mazes and 128 shuffled 65×65 mazes. Eight CPU workers start the large grids first. While those jobs run, the caller counts apparently blocked lines in each small maze. For each row and column from 4 through 28, it checks offsets 4, 12, 20 and 28. A line scores one if all four cells are walls. Each maze gets a score from zero to 50. A score of five or less qualifies. No family, path length, label or device timing enters the decision.

| Policy | Small mazes sent to Metal |
|---|---|
| Gate8 | Lowest 512 scores if at least 512 qualify, otherwise zero |
| Flex8 | Up to 512 qualifying cases with the lowest scores, in multiples of 64 |
| Queue8 | None, with the same shared CPU queue as both candidates |
| Fixed512 | Always the lowest 512 using the same native scan |
| Fixed256 | Always the lowest 256 using the same native scan |
| Span8 | Same selection as Fixed512 using D2.7's NumPy scan |
| CPU8 | None, with contiguous CPU shards |
| Metal | Every maze, including the large ones |

Ties preserve input order. The 10% limit is relative to whichever of Queue8 and Fixed512 was faster in each pair, a comparison available only after measuring both. For example, if the faster control takes 10 ms, a candidate at 11 ms still meets this limit. The separate 10% **saving** test requires 9 ms or less. Raw integer timings determine both decisions before rounding.

A pair fixes one session, mixture and fitted model. Its time is the median of eight complete calls, including inspection, sorting, transfers, synchronization and assembly. Saved time is one minus the ratio of mean times. Positive savings favor the candidate. Pairs share layouts and fitted models, so they are descriptive comparisons. The main and transfer tests are scored separately.

## Where the gain came from

Gate8 fell back to CPU on 72 main pairs. On those pairs Flex8 saved 5.78% on average and won 65 times. Looking more closely at the assignments gives a useful diagnostic.

- In **56 main pairs** the rules actually differed. Flex8 sent 256 or 448 cases and Gate8 sent none. Flex8 won **56/56** against Gate8, averaging 8.42 vs 9.09 ms, a 7.37% saving. It also beat Queue8 in all 56.
- In the other **72 main pairs** they made the same assignment. Mean times differed by just 0.20% and Flex8 won 38/72.
- On the **48 transfer pairs** where they differed, Flex8 beat Gate8 in 37/48 and saved 5.41% on average. The advantage was less consistent on those mixtures.

This breakdown by realized assignments is descriptive. A revealing case was I512. In session one, all 512 island mazes qualified. In session two only 511 did. Fixed512 included one slalom maze, Gate8 switched to CPU and Flex8 sent 448 island mazes. They averaged 9.38, 8.96 and 8.33 ms respectively in the second session. These batches have different layouts, so this cannot isolate the cost of a single maze.

A faster scan accounted for part of the gain over [D2.7](../d27/README.md). Fixed512 and Span8 made identical assignments. Their mean selection times were 0.153 and 0.617 ms on the main workload. Total times were 10.14 and 10.41 ms. Gate8 and Flex8 included mean selection costs of 0.143 and 0.158 ms respectively. Selection can overlap CPU work.

## Every limit breach

| Session | Batch | Fit | Candidate | Faster branch | Candidate ms | Branch ms | Overhead |
|---|---|---:|---|---|---:|---:|---:|
| First | Rooms | 110204 | Gate8 | Fixed512 | 9.256 | 8.092 | 14.39% |
| First | I0 | 110208 | Gate8 | Queue8 | 10.376 | 9.309 | 11.47% |
| First | I511 | 110208 | Gate8 | Fixed512 | 10.798 | 9.687 | 11.47% |
| Second | Slalom-heavy | 110202 | Gate8 | Fixed512 | 14.998 | 12.152 | 23.42% |
| Second | Slalom-heavy | 110202 | Flex8 | Fixed512 | 14.888 | 12.152 | 22.52% |

The first two misses occurred despite matching the faster branch's assignment. For the transfer miss, 127 small mazes qualified. Gate8 assigned none to Metal and Flex8 assigned 64. Fixed512 finished in 12.15 ms, versus 14.69 ms for Queue8. Queue8 was faster than Fixed512 on six of the eight fits of that same batch. The records show a change in the faster branch without a change in layout. They do not identify the cause. No extra runs replaced these measurements.

## Comparisons with each control

The faster CPU is the per-pair minimum of CPU8 and Queue8. The faster branch is the per-pair minimum of Queue8 and Fixed512. Fixed256 was fastest by mean among the six fixed strategies in the main set (9.04 ms). Queue8 was fastest by mean on transfer (9.98 ms). The last column gives the largest slowdown against the named comparator.

| Group | Candidate | Comparator | Saving | Wins | ≥10% saved | Within 10% | Worst |
|---|---|---|---:|---:|---:|---:|---:|
| Main | Gate8 | Queue8 | 6.51% | 92/128 | 52/128 | 127/128 | +11.47% |
| Main | Gate8 | Fixed512 | 14.98% | 95/128 | 44/128 | 126/128 | +14.39% |
| Main | Gate8 | Fixed256 | 4.62% | 71/128 | 47/128 | 127/128 | +10.71% |
| Main | Gate8 | Span8 | 17.17% | 109/128 | 58/128 | 127/128 | +13.25% |
| Main | Gate8 | Faster CPU | 6.27% | 89/128 | 52/128 | 127/128 | +11.47% |
| Main | Gate8 | Faster branch | −0.35% | 62/128 | 0/128 | 125/128 | +14.39% |
| Main | Flex8 | Queue8 | 9.79% | 117/128 | 63/128 | 128/128 | +8.14% |
| Main | Flex8 | Fixed512 | 17.96% | 107/128 | 62/128 | 128/128 | +9.69% |
| Main | Flex8 | Fixed256 | 7.96% | 117/128 | 51/128 | 128/128 | +5.02% |
| Main | Flex8 | Span8 | 20.07% | 116/128 | 69/128 | 128/128 | +6.34% |
| Main | Flex8 | Faster CPU | 9.56% | 115/128 | 62/128 | 128/128 | +8.14% |
| Main | Flex8 | Faster branch | 3.17% | 96/128 | 6/128 | 128/128 | +9.69% |
| Main | Flex8 | Gate8 | 3.51% | 94/128 | 7/128 | 128/128 | +5.63% |
| Transfer | Gate8 | Queue8 | 4.14% | 46/64 | 15/64 | 64/64 | +7.34% |
| Transfer | Gate8 | Fixed512 | 15.68% | 45/64 | 31/64 | 63/64 | +23.42% |
| Transfer | Gate8 | Fixed256 | 7.96% | 33/64 | 27/64 | 55/64 | +22.43% |
| Transfer | Gate8 | Span8 | 18.32% | 50/64 | 34/64 | 63/64 | +12.25% |
| Transfer | Gate8 | Faster CPU | 3.61% | 41/64 | 15/64 | 64/64 | +8.47% |
| Transfer | Gate8 | Faster branch | −1.07% | 34/64 | 1/64 | 63/64 | +23.42% |
| Transfer | Flex8 | Queue8 | 7.68% | 48/64 | 32/64 | 64/64 | +8.07% |
| Transfer | Flex8 | Fixed512 | 18.79% | 55/64 | 42/64 | 63/64 | +22.52% |
| Transfer | Flex8 | Fixed256 | 11.36% | 47/64 | 27/64 | 62/64 | +11.96% |
| Transfer | Flex8 | Span8 | 21.34% | 55/64 | 44/64 | 64/64 | +5.96% |
| Transfer | Flex8 | Faster CPU | 7.17% | 45/64 | 31/64 | 64/64 | +8.07% |
| Transfer | Flex8 | Faster branch | 2.66% | 40/64 | 14/64 | 63/64 | +22.52% |
| Transfer | Flex8 | Gate8 | 3.69% | 43/64 | 15/64 | 64/64 | +9.13% |

## Batch records

Times are mean ± sample SD in milliseconds across eight fits. The score is the 512th lowest line count. GPU counts give Gate8 / Flex8 in that order. Labels starting with I indicate the number of islands in a no-room mix. The final four batches per session are the transfer test.

| Session | Batch | Qualifying | Score | GPU cases | Queue8 | Fixed512 | Gate8 | Flex8 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | I0 | 0 | 8 | 0 / 0 | 9.30 ± 0.61 | 17.25 ± 2.34 | 9.39 ± 0.63 | 9.38 ± 0.67 |
| 1 | I256 | 256 | 8 | 0 / 256 | 9.13 ± 0.96 | 12.64 ± 0.37 | 9.08 ± 0.93 | 8.66 ± 0.59 |
| 1 | I448 | 448 | 7 | 0 / 448 | 9.12 ± 0.80 | 10.04 ± 0.23 | 9.04 ± 0.71 | 8.25 ± 0.41 |
| 1 | I511 | 511 | 6 | 0 / 448 | 9.17 ± 0.82 | 9.43 ± 0.19 | 9.09 ± 0.77 | 8.49 ± 0.46 |
| 1 | I512 | 512 | 5 | 512 / 512 | 9.46 ± 0.58 | 7.91 ± 0.49 | 7.94 ± 0.51 | 7.98 ± 0.60 |
| 1 | I683 | 683 | 1 | 512 / 512 | 8.90 ± 0.72 | 7.57 ± 0.53 | 7.58 ± 0.52 | 7.61 ± 0.45 |
| 1 | Balanced | 1021 | 1 | 512 / 512 | 9.22 ± 0.83 | 8.04 ± 0.67 | 8.01 ± 0.60 | 7.97 ± 0.59 |
| 1 | Rooms | 1704 | 1 | 512 / 512 | 9.64 ± 0.41 | 8.00 ± 0.42 | 8.19 ± 0.56 | 8.05 ± 0.45 |
| 1 | Fork-heavy | 127 | 30 | 0 / 64 | 4.96 ± 0.32 | 9.92 ± 0.34 | 4.98 ± 0.39 | 5.13 ± 0.27 |
| 1 | Slalom-heavy | 128 | 7 | 0 / 128 | 12.70 ± 1.10 | 15.16 ± 0.42 | 12.61 ± 1.18 | 12.52 ± 1.06 |
| 1 | Room edge | 508 | 6 | 0 / 448 | 9.61 ± 0.54 | 9.66 ± 0.26 | 9.80 ± 0.61 | 8.40 ± 0.40 |
| 1 | Room surplus | 758 | 2 | 512 / 512 | 11.78 ± 1.31 | 10.31 ± 1.26 | 10.05 ± 1.11 | 10.05 ± 1.21 |
| 2 | I0 | 0 | 8 | 0 / 0 | 9.05 ± 0.83 | 16.00 ± 2.46 | 9.18 ± 0.81 | 9.13 ± 0.82 |
| 2 | I256 | 256 | 8 | 0 / 256 | 9.09 ± 0.85 | 12.49 ± 0.35 | 9.14 ± 0.83 | 8.64 ± 0.63 |
| 2 | I448 | 448 | 7 | 0 / 448 | 9.17 ± 0.70 | 9.91 ± 0.26 | 9.20 ± 0.67 | 8.25 ± 0.46 |
| 2 | I511 | 511 | 6 | 0 / 448 | 9.12 ± 0.53 | 9.40 ± 0.22 | 9.12 ± 0.46 | 8.32 ± 0.37 |
| 2 | I512 | 511 | 6 | 0 / 448 | 9.18 ± 0.63 | 9.38 ± 0.26 | 8.96 ± 0.62 | 8.33 ± 0.51 |
| 2 | I683 | 683 | 1 | 512 / 512 | 9.29 ± 0.73 | 8.09 ± 0.61 | 8.12 ± 0.62 | 7.98 ± 0.58 |
| 2 | Balanced | 1021 | 1 | 512 / 512 | 9.44 ± 0.66 | 8.20 ± 0.62 | 8.07 ± 0.60 | 8.15 ± 0.56 |
| 2 | Rooms | 1700 | 1 | 512 / 512 | 9.23 ± 0.49 | 7.86 ± 0.33 | 7.80 ± 0.35 | 7.89 ± 0.43 |
| 2 | Fork-heavy | 128 | 30 | 0 / 128 | 5.61 ± 1.29 | 9.36 ± 0.36 | 5.64 ± 1.45 | 5.31 ± 1.24 |
| 2 | Slalom-heavy | 127 | 7 | 0 / 64 | 13.26 ± 1.48 | 16.04 ± 1.99 | 13.41 ± 1.46 | 13.33 ± 1.16 |
| 2 | Room edge | 506 | 6 | 0 / 448 | 9.50 ± 0.90 | 9.81 ± 0.26 | 9.49 ± 0.78 | 8.23 ± 0.58 |
| 2 | Room surplus | 765 | 3 | 512 / 512 | 12.47 ± 1.35 | 10.55 ± 1.06 | 10.58 ± 1.05 | 10.77 ± 1.18 |

## Correctness and scope

- Across the two complete sessions all **26,738,688 predictions** from **12,288 timed calls** matched the canonical paths at the earliest tick (2d + 1 for distance d). These counts include repetitions. There were zero timeouts and zero extra probe columns. The largest recorded drift was about 5.96 × 10⁻⁸.
- Mean ticks per maze were 364.25 and 363.93. The longest reference paths were 1,502 and 1,504 steps. Median one-minute loads at block start were 7.93 and 6.80, both under 32. The CPU and GPU shared a 12-core Apple M4 Pro running macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0.
- We kept D2.2 fits 110201–110208, full squaring, temperature 0.24 and the stay gate fixed. No training or Jacobian probes ran. This is a device scheduling test. The two complete recordings and the incomplete progress summaries should be considered together when judging repeatability.

## Next test

An exploratory comparison after the recordings suggests a test for D2.9. The two slalom-heavy batches and two fork-heavy batches had almost identical numbers of qualifying mazes. The better GPU quota differed sharply.

| Batch | Session | Qualifying | 512th score | Fixed256 ms | Flex8 ms | Fixed256 wins |
|---|---|---:|---:|---:|---:|---:|
| Slalom-heavy | First | 128 | 7 | 12.196 | 12.520 | 8/8 |
| Slalom-heavy | Second | 127 | 7 | 12.514 | 13.334 | 8/8 |
| Fork-heavy | First | 127 | 30 | 9.392 | 5.125 | 0/8 |
| Fork-heavy | Second | 128 | 30 | 7.697 | 5.310 | 1/8 |

Fixed256 beat Flex8 in 16/16 slalom-heavy comparisons and only 1/16 fork-heavy comparisons. Each row contains eight fits on a single layout set. The 512th score is available from the same input scan. For D2.9, test whether raising the GPU allocation to 256 when fewer than 256 qualify and the 512th score is at most seven helps on fresh mixtures. Include intermediate proportions of forks and slaloms and retain Flex8 and Fixed256 as controls. The proposed rule was motivated by these data and needs independent testing.

## Recording history and reproduction

We committed the [protocol](protocol.md) at `ace905b` and the initial scorer at `2952388`. The original workspace disappeared during the last fit of the first recording. The process failed to save a checkpoint. We retained all surviving progress summaries in the [interruption record](interruption.md), including the observed misses. The missing raw timing files prevent a full replay of that attempt. None of its timings enter these tables.

We [registered the replacement](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/commit/9579fc4) before generating new inputs. At `fa373ca` we changed the first seed base and extended the exclusions without modifying routing, timing, models, or decision rules. The replacement uses 132000 and the second recording keeps 131000. Both share the same measurement source hash. The 64,512 earlier layouts and 24,704 from the interrupted run are excluded up to rotations and reflections, ignoring endpoints. The completed sessions add 49,408 new layouts.

Install the [Python dependencies](../../code/requirements.txt) and run from the repository root. Offline replay requires no GPU. It regenerates inputs, checks the schedules, score histograms, assignments, reference digests and work against both single-device controls, and recalculates decisions. It does not remeasure execution speed.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d28.report --out "$out/report.html"
cmp experiments/d28/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d28.py
```

Live timing requires a Mac with Metal, clang++ and the macOS SDK. Use separate processes and new destinations. A later session checks earlier input manifests against the committed files. Each cache contains the raw panels and per-block checkpoints.

```sh
python3 -m scripts.d28.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d28.run second --out "$out/second.json" --cache "$out/second"
```
