# D2.5 · The one-worker split replicated

**With one CPU solver worker, sending 2,048 small mazes to Metal while the CPU solved 128 large ones saved 48.0% in session D and 33.3% in session E.** This strategy, called Forward, beat the fastest of the four original controls by at least 10% in **16/16** fit and session pairs. The smallest saving was 16.34%. Both sessions met the predeclared lower-load target.

**The gain depends on the CPU budget.** Giving all the work to eight CPU workers beat Forward in 13/16 pairs at this size. A new split that uses eight workers and the GPU, Share8, cleared its own 10% margin in only 3/16. The evidence supports a scheduling choice for a single-worker application on this Mac. The solver and stopping gate stayed fixed.

[Interactive results](results.html) · [Frozen protocol](protocol.md) · [D2.4 observation](../d24/README.md) · [Code](../../code/scripts/d25/) · [Tests](../../code/tests/test_d25.py) · Raw timings for [D](D.json) and [E](E.json)

Download the HTML and open it locally. Select the comparison, session and fit, then choose a batch size to see all ten strategies ranked by wall time. The primary result and the two-session pass counts stay visible as context.

## What changed from D2.4

We selected the original 2,048 + 128 comparison before generating fresh data. Two processes ran on the same M4 Pro with separate engine contexts, different layouts and opposite fit orders. There was no calibration, tuning or added contention. We also measured the same assignment **sequentially** to isolate the benefit of overlapping work, and added a separate eight-worker test.

One pair compares medians of ten complete calls for one fitted model on one set at one size. The primary comparator picks the fastest of CPU, Metal, Reverse and Half separately for each pair. Reverse sends the large batch to Metal. Half sends the second half of the large batch to Metal. The CPU solves any remainder. The stricter comparison adds Sequential, which finishes the small grids on Metal before starting the large ones on CPU.

Values in timing tables are **milliseconds per request, mean ± sample SD across eight fits**. Savings compare means. Pass counts compare unrounded paired medians at a 10% margin. A single miss fails an all-pairs test.

## Primary test · 2,048 small and 128 large

| Session | Forward | Fastest original control | Saving | Smallest paired saving | Passed |
|---|---:|---:|---:|---:|---:|
| D | 20.18 ± 1.59 | 38.79 ± 2.43 | 47.99% | 40.39% | 8/8 |
| E | 29.54 ± 8.30 | 44.28 ± 7.07 | 33.29% | 16.34% | 8/8 |

Metal won the control comparison in 15 pairs and Reverse won once. With Sequential also eligible, the comparator improved to 33.04 ± 3.39 ms in D and 39.22 ± 8.76 ms in E. Forward still saved **38.94% and 24.68%** and passed all 16 pairs.

### How much did overlap save?

Sequential used the same device assignments as Forward. At the largest size it took 33.04 ± 3.39 ms in D and 41.62 ± 12.97 ms in E. Executing the batches concurrently saved **38.94% and 29.02%** respectively. In every one of the **80** fit, session and size comparisons, overlapping saved at least 10% against Sequential. Its smallest paired saving was 18.39% at 1,024 in E. This comparison isolates the value of concurrency for the same split. Other strategies can still be faster.

## Where the result holds

Every request includes 128 side-65 grids. The first column counts side-33 grids. The final column compares Forward with the fastest original control. Adding Sequential leaves all the pass counts unchanged.

| Small grids | D Forward | D control | E Forward | E control | D + E passes |
|---:|---:|---:|---:|---:|---:|
| 128 | 11.63 ± 1.77 | 12.81 ± 0.81 | 11.03 ± 0.38 | 11.82 ± 0.47 | 5 + 1 = 6/16 |
| 256 | 12.32 ± 3.71 | 13.81 ± 2.09 | 11.06 ± 0.40 | 13.00 ± 0.53 | 7 + 8 = 15/16 |
| 512 | 12.75 ± 3.48 | 18.68 ± 3.43 | 11.96 ± 1.63 | 18.11 ± 1.56 | 8 + 8 = 16/16 |
| 1,024 | 13.14 ± 2.17 | 29.76 ± 2.50 | 18.53 ± 6.74 | 27.99 ± 1.25 | 8 + 6 = 14/16 |
| 2,048 | 20.18 ± 1.59 | 38.79 ± 2.43 | 29.54 ± 8.30 | 44.28 ± 7.07 | 8 + 8 = 16/16 |

**512 passed, then 1,024 missed.** At 1,024 in E, Reverse beat Forward for seeds 110204 (29.59 vs 29.98 ms) and 110203 (27.29 vs 27.97 ms). Forward's median GPU command durations alone were 29.49 and 27.32 ms. Both sessions used exactly the same assignment rule. The recordings leave the reason for slower GPU commands open.

By the registered requirement of success at every larger tested size, only the endpoint **2,048** qualifies. There is no reliable continuous crossover estimate here. We measured no sizes above 2,048.

## Eight-worker controls

Share8 sends the latter half of the small batch to the GPU. Eight CPU workers process all the large mazes and the first half of the small ones. This is a fixed split without input-dependent tuning. Compare it with the fastest of CPU8, Forward8, Half8 and Metal separately for each fit.

| At 2,048 + 128 | D | E |
|---|---:|---:|
| CPU | 73.72 ± 12.36 | 67.16 ± 2.86 |
| Metal | 38.79 ± 2.43 | 47.02 ± 14.30 |
| Forward | 20.18 ± 1.59 | 29.54 ± 8.30 |
| Reverse | 63.00 ± 10.10 | 56.50 ± 2.53 |
| Half | 70.24 ± 15.73 | 61.93 ± 2.50 |
| Sequential | 33.04 ± 3.39 | 41.62 ± 12.97 |
| CPU8 | 18.57 ± 7.16 | 12.43 ± 1.58 |
| Forward8 | 19.05 ± 1.33 | 29.58 ± 12.31 |
| Half8 | 18.05 ± 5.80 | 12.83 ± 0.83 |
| Share8 | 14.16 ± 2.64 | 17.86 ± 5.33 |
| Fastest Share8 control per fit | 15.85 ± 3.42 | 12.19 ± 1.26 |

Share8 was fastest in seven D fits and no E fits. It saved 10.63% on average in D and took 46.60% longer in E. Forward's GPU command time at this size also changed from 18.80 ± 1.26 ms to 27.87 ± 8.06 ms while the CPU load statistic fell. The lower CPU load alone does not predict which split will win.

| Small grids | Forward ≥10% vs Sequential | Forward ≥10% vs CPU8 | Share8 ≥10% vs parallel controls |
|---:|---:|---:|---:|
| 128 | 16/16 | 0/16 | 0/16 |
| 256 | 16/16 | 0/16 | 0/16 |
| 512 | 16/16 | 0/16 | 0/16 |
| 1,024 | 16/16 | 0/16 | 1/16 |
| 2,048 | 16/16 | 2/16 | 3/16 |

A useful next experiment would repeat the **same layouts in both sessions** alongside fresh layouts, reversing order and crossing CPU budgets. That would help separate layout effects from changes in device timing. Here the inputs and the session changed together.

## Integrity and limits

- The study used 4,352 new layouts, with four equally represented maze families. Generation checked exclusion against all 14,208 earlier D2.2–D2.4 layouts under rotation and reflection, ignoring endpoints. Longest shortest paths were 1,446 and 1,456 steps. Within each session the five sizes reuse nested prefixes. The same eight fits ran in both sessions on one machine. These are paired timings, with no claim of 80 independent samples.
- All **7,372,800** maze predictions in 8,000 timed requests matched the canonical masks and earliest ticks (2d + 1 for distance d). Counts include repetitions. Mean recurrent ticks per maze were 342.65 in D and 341.77 in E. The run had zero timeouts, zero additional probe columns and maximum recorded drift of 5.96 × 10⁻⁸.
- We kept D2.2's full-squaring stay gate, temperature 0.24 and fits 110201–110208. No Jacobian probes ran. The [earlier ablations](../d22/README.md) address the Jacobian question. This experiment tests execution only.
- The one-minute system load at block start ranged from 22.74 to 32.51 in D and 15.88 to 21.84 in E. The respective medians, **26.87 and 16.96**, met the predeclared ceiling of 32. The Mac was shared. All slow observations were retained.
- We timed from dispatch through transfers, CPU/GPU completion, joins and return of ordered outputs. Grading, compilation, persistent pool and buffer creation, warmup and input generation were outside the timer. The ten-round schedule balanced position and adjacent strategy order. Each raw block includes caller time and total GPU time per request, reference and output digests, stop counts, device work, load and paired decisions.
- The published D and E files retain only the sum of the two command durations for the 800 Metal-only requests. The individual durations cannot be recovered. The audit accepts this older format only for the two original files, verified by SHA-256. It checks total GPU time against caller time and validates work counts against device assignments and full-batch controls in both formats.

## Reproduction

The [protocol](protocol.md) was committed at `a803e6b` and both processes recorded the same [frozen scorer](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/tree/ac556e3a2f29aa6341c374fac5805d3775a3d640/code/scripts/d25). The machine was a 12-core Apple M4 Pro with macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0.

Install the [dependencies](../../code/requirements.txt). From the repository root, regenerate the reference panels, check the frozen model and scorer hashes, recompute decisions and reproduce the HTML. This verification needs no GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d25.report --out "$out/report.html"
cmp experiments/d25/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d25.py
```

For new timings, use Apple Metal with clang++ and the macOS SDK. Run in separate processes, in order, with fresh destinations. These commands leave the published records unchanged.

```sh
python3 -m scripts.d25.run D --out "$out/D.json" --cache "$out/data-D"
python3 -m scripts.d25.run E --out "$out/E.json" --cache "$out/data-E"
python3 -m scripts.d25.report --records "$out" --out "$out/new-report.html"
```

New recordings use format version 2. Each `command_ns` pair gives the side-33 and side-65 Metal durations in that order, with zero for a CPU-only side. Each duration is rounded separately to integer nanoseconds. Their sum must equal `device_ns` and cannot exceed `wall_ns`. Both sessions must use the same scorer.

The cache contains newly generated NPZ panels and individual block records. Without `--cache` the scorer still saves the block records beside the output in a directory ending in `.blocks`. A rejected timed call preserves the partial block and its failure stage before raising. On failure, Share8 cancels its queued CPU shards and waits for its running shards before returning the original error.
