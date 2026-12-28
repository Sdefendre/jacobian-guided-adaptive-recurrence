# D2.2 · Maze transfer on the Apple M4 Pro GPU

**Full sharpening with a learned stay gate returned the canonical path at the earliest valid tick on 1,920 distinct mazes in all eight fits.** The [original comparison](protocol.md) failed both primary speed tests. The directional Jacobian product still had no distinct advantage over a cheaper gate. A later implementation beat the CPU consistently on the 512-maze batches at side 33. The CPU won on the 128-maze batches at side 65.

[Offline maze explorer](results.html) · [Study plan](plan.md) · [Source](../../code/scripts/d22/) · [Tests](../../code/tests/test_d22.py) · [D2.1](../d21/README.md)

Download the HTML and open it locally. Choose a measurement, batch and fitted model to compare caller time, device time, charged probes and timely answers. Inspect the longest verified path in each of the 24 panels.

## Original test on 640 fresh layouts

Freeze the eight route and gate pairs for seeds 110201–110208. Every fit sees the same 640 cases. Each of the four families contributes 128 grids at side 33 and 32 at side 65. All eight methods returned exact masks on every case. For all **40,960** paired predictions, float32 Metal and float64 CPU agreed on the mask and stopping tick. Repeated timing passes are excluded from this count.

| Decision | Passing fits | Interpretation |
|---|---:|---|
| Exact primary mask at tick 2d + 1 for every path of distance d | 8/8 | Transfer passed |
| ≥10% less GPU caller time than the original 0.08 linear stay gate | 1/8 | Failed |
| ≥10% less GPU caller time than linear stay at the same 0.24 temperature | 8/8 | Secondary control passed |
| ≥10% less GPU caller time than full sharpening on CPU | 0/8 | Failed |
| Distinct benefit from the mixed directional Jacobian product | 0/8 | Failed |

[Original measurements](transfer.json) give three passes per size, method and fit. In each timing table, values are milliseconds per batch as **mean ± sample SD over eight fits**. For both sizes combined, sum the two per-size medians within each fit first. On-time counts below are identical across fits. The GPU caller clock includes staging, preparation of the transition table, submission, waiting and readback of full marks and stop ticks. Device time covers the GPU commands only.

| Method | On time / 640 | CPU | GPU caller | GPU device |
|---|---:|---:|---:|---:|
| Full + stay | 640 | 23.85 ± 0.98 | 66.43 ± 2.80 | 64.96 ± 2.94 |
| Linear 0.08 + stay | 640 | 83.63 ± 15.82 | 63.89 ± 17.00 | 62.76 ± 16.73 |
| Linear 0.24 + stay | 640 | 232.33 ± 37.01 | 177.49 ± 62.93 | 176.09 ± 62.90 |
| Mixed + directional JVP | 640 | 362.75 ± 47.35 | 205.65 ± 33.86 | 204.62 ± 33.80 |
| Mixed + stay | 640 | 197.94 ± 23.55 | 126.19 ± 21.43 | 124.63 ± 21.52 |
| Mixed + lookahead | 640 | 348.56 ± 40.59 | 201.28 ± 37.61 | 199.94 ± 37.71 |
| Mixed + residual only | 0 | 185.84 ± 21.36 | 116.04 ± 21.50 | 114.61 ± 21.36 |
| Mixed + matched Gaussian | 0 | 190.67 ± 23.62 | 115.37 ± 21.72 | 114.17 ± 21.64 |

The two last controls were exactly one tick late on **every maze**. A directional Jacobian–vector product (JVP) saved that tick, as did lookahead and learned stay. Stay beat JVP on GPU time in every fit. JVP and lookahead each incurred 242,484 additional products or forward calls per fit. All timely methods took 243,124 ticks (379.88 per case) versus 243,764 (380.88 per case) for the late controls. SD across fits was zero for these counts.

| Sparse columns per fit, thousands | CPU forward | GPU forward | CPU probe | GPU probe |
|---|---:|---:|---:|---:|
| Full + stay | 1,809 ± 64 | 582 ± 30 | 0 | 0 |
| Linear 0.08 + stay | 10,719 ± 2,711 | 733 ± 153 | 0 | 0 |
| Linear 0.24 + stay | 29,557 ± 4,676 | 3,012 ± 852 | 0 | 0 |
| Mixed + JVP | 24,495 ± 3,471 | 1,728 ± 323 | 24,947 ± 3,472 | 1,933 ± 328 |
| Mixed + stay | 24,495 ± 3,471 | 1,728 ± 323 | 0 | 0 |
| Mixed + lookahead | 24,495 ± 3,471 | 1,728 ± 323 | 24,769 ± 3,517 | 1,736 ± 325 |
| Mixed + residual or noise, each | 24,769 ± 3,517 | 1,736 ± 325 | 0 | 0 |

Sparse loops skip exact zeros. Precision changes which small terms survive. The two processors do different amounts of sparse work. These timings compare complete implementations on this machine. Column counts alone cannot predict time.

## Exploratory follow-ups

The original decisions stay fixed. All comparisons below used the same frozen stay gates and agreed on every path and tick. The primary method remained on time on 640/640 cases per fit in every row.

| Set and implementation | Full CPU | Full GPU caller | Cool linear GPU caller | Full beats cool by ≥10% | Full beats CPU by ≥10% |
|---|---:|---:|---:|---:|---:|
| 1 · Local memory | 24.12 ± 0.99 | 27.87 ± 3.25 | 30.85 ± 5.03 | 3/8 | 0/8 |
| 2 · Single owner | 24.15 ± 0.67 | 32.46 ± 3.57 | 32.81 ± 5.91 | 2/8 | 0/8 |
| 2 · Packed | 24.19 ± 1.09 | 25.33 ± 0.90 | 27.28 ± 5.81 | 4/8 | 0/8 |
| 3 · Packed | 25.09 ± 0.96 | 24.80 ± 1.32 | 26.19 ± 5.56 | 4/8 | 0/8 |
| 3 · Byte fields | 25.34 ± 1.15 | 27.78 ± 3.25 | 29.07 ± 6.16 | 4/8 | 0/8 |

1. [Local memory](local-protocol.md) put the wave, mass and field into per-threadgroup scratch space. While the start is blank the unit mass cannot move. The kernel advances the wave and checks the intercept without repeating that arithmetic. [Remeasuring the same cases](local.json) reduced full GPU caller time by 58% relative to the original implementation.
2. [Packing](packed-protocol.md) lets four independent 33-side mazes or two 65-side mazes share a threadgroup. The [first attempt](overflow.json) failed on fit 110204 when the incoming list exceeded 256 cells. We preserved the three completed fits as invalid. Under the [recovery rule](recovery.md), the entire rejected batch reran on the single-owner GPU kernel. [All eight remeasured fits](packed.json) include both launches in latency. Nine timed batches needed recovery, all linear 0.24, for fits 110204 and 110208. Column counts cover the accepted computation. Full and cool never overflowed. This recovery reused observed cases.
3. [Byte fields](small-protocol.md) pack twelve or five mazes per group with a 63-cell incoming list. [Set 3](small.json) was fresh and compared full and cool only. Neither kernel required recovery. Against the faster cool GPU measurement per fit, byte-field full cleared the 10% threshold only **2/8** times. The simpler packed version averaged less time.

The set 3 runner now saves the faster cool kernel, its time and the byte-field decision under `best_cool` for every fit. These fields were derived from the original timings after review. Fits 110203 and 110208 beat their own cool implementation by 10% but missed the paired threshold. The [report generator](../../code/scripts/d22/report.py) verifies both comparisons.

### A lead for a follow-up experiment

Splitting the recorded results by size reveals an effect the aggregate hides. These are paired **full + stay** measurements for the same packed implementation.

| Set | Side | Cases | CPU | GPU caller | Fits saving ≥10% on GPU |
|---|---:|---:|---:|---:|---:|
| 2 | 33 | 512 | 13.68 ± 0.83 | 9.00 ± 0.42 | 8/8 |
| 2 | 65 | 128 | 10.51 ± 0.34 | 16.33 ± 0.59 | 0/8 |
| 3 | 33 | 512 | 13.75 ± 0.41 | 8.73 ± 0.49 | 8/8 |
| 3 | 65 | 128 | 11.34 ± 0.89 | 16.07 ± 1.33 | 0/8 |

Adding each fit’s GPU median at 33 to its CPU median at 65 gives **19.51 ± 0.56 ms** on set 2 and **20.07 ± 0.91 ms** on set 3. Those sums are 19.3% and 20.0% below the respective CPU means. This is a **post hoc estimate** from separate measurements. No combined dispatcher was timed. Grid size, batch count and path-length distribution all change together. A useful next experiment would freeze a split policy, vary batch size independently of grid size and time the entire call on fresh cases against both single-device alternatives.

## Inputs and numerical checks

The [four generators](../../code/scripts/d22/data.py) use islands of walls, rooms with random doors, alternating slalom gaps and chains of equal-length forks. Seeds 122201–122208, 122301–122308 and 122401–122408 produce sets 1–3. We reject repeated layouts across sets under rotation and reflection. The maximum distances were 1,516, 1,508 and 1,516. On set 1, full sharpening solved 160/160 per family on time. There were 41,130 individual steps with multiple shortest choices. Reference paths use north, south, west, east priority and are checked by descending goal distances. The solver receives only tokens and frozen parameters.

The [D2.1 update](../d21/README.md) uses temperature 0.24 and mixing weight 1 for full, 0.85 for mixed and 0 for linear. Cool reuses the [D2.0](../d20/README.md) 0.08 linear rule. All learned gates have five weights and two-tick history. Mark a cell above half mass and stop on a strictly positive logit, with timeout at twice the grid area plus one. The CPU uses float64. Metal uses float32 and a host-built double transition table cast to float32. Noise uses independent deterministic streams with the same fitted mean and scale. The original run’s largest observed absolute mass drift was 5.96 × 10⁻⁸ for full and below 1.7 × 10⁻⁵ overall.

[Development traces](development.json) on 128 short examples (seed 122001) across six configurations and eight fits had maximum active feature error below 3.56 × 10⁻⁷, with zero mask or stop mismatches. Continuing past the learned stop exposed differences as large as 0.05961 near the probe denominator floor. The [D2.1 argument](../d21/bounds.md) assumes exact arithmetic. GPU agreement is empirical and limited to the tested cases.

## Reproduce

Apple M4 Pro, 16 GPU cores, 24 GB, macOS 27.4, Apple Clang 21 with C++17 and `-O3`, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. No new training. The timing loop warms each method per size, rotates order across three passes and alternates execution order. CPU and GPU run sequentially. Compilation, persistent buffer allocation, generation and grading are outside the latency measurement. Other system load can change timing.

The baseline was D2.1 `b3c913d`. Protocol `cd277f3` preceded scorer `84b731c`. Local, packed, recovery and byte-field implementations were frozen at `bbe78db`, `e0ea0a0`, `b33f039` and `3d9f794`, respectively. The [model loader](../../code/scripts/d22/models.py) checks the fitted weights and seed pairings.

From the repository root with [dependencies](../../code/requirements.txt) installed, use new paths. The report audits the published records, regenerates all reference panels and checks mask and tick digests without a GPU. Live timings require Apple Metal, a compatible macOS SDK and clang++. The last four measurement commands each create their own panel cache.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m scripts.d22.report --out "$out/results.html"
python -m pytest code/tests/test_d22.py -q
python -m scripts.d22.development --out "$out/development.json"
python -m scripts.d22.evaluate --cache "$out/first" --out "$out/transfer.json"
python -m scripts.d22.evaluate --local --cache "$out/local" --out "$out/local.json"
python -m scripts.d22.packed --cache "$out/second" --out "$out/packed.json"
python -m scripts.d22.packed --small --cache "$out/third" --out "$out/small.json"
```

To reproduce the capacity failure separately, use `python -m scripts.d22.packed --strict --cache "$out/strict" --out "$out/strict.json"`. On the study device this stops with a capacity error after writing the three completed per-fit records to the cache.
