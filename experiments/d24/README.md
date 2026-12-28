# D2.4 · Does routing pay for itself?

**The calibrated dispatcher missed the target.** On the M4 Pro, it saved 10.7–17.4% of mean execution time across the four comparisons. Allocating its 7.99 seconds of setup across the actual requests left only 4 of 32 paired cycles with a saving of at least 10%. The [protocol](protocol.md) required every fit to pass in both sets under both conditions.

**Protocol deviation in the archived run.** For each A/B request shape and worker budget, all 32 blocks began with the same policy. Rotating the cells canceled the intended change in the first row of the Latin square. The six rounds still balanced positions and within-round predecessors. A systematic effect at the start of a block could influence these timings. Set C rotated its starts correctly. The tables and explorer preserve the measured results. New A/B runs rotate the first row independently of cell order.

**One fixed split stood out.** With a single CPU solver worker, processing 2,048 small mazes on Metal while the CPU handled 128 large mazes beat every other fixed schedule by at least 10% in all 40 comparisons, including eight on fresh set C. This is an exploratory finding about one workload. The recurrence and the learned stopping rule were frozen throughout.

[Offline timing explorer](results.html) · [Study question](plan.md) · [Source](../../code/scripts/d24/) · [Tests](../../code/tests/test_d24.py) · [D2.3](../d23/README.md)

Download the HTML and open it locally. Change the number of requests to see how setup affects the main comparison. Choose “Exploratory · ordinary” to inspect set C. The explorer needs no network connection.

## What we measured

A request returns full path masks and stopping ticks for two batches of mazes. **Forward** runs side 33 on the GPU and side 65 on the CPU concurrently. **Reverse** swaps the devices. **Half** sends the second half of the large grids to the GPU and the remainder of the work to the CPU. The other controls use only CPU or only Metal. All use the [same native engines](../../code/scripts/d24/router.py).

One cycle covers all three batch sizes with one and eight CPU solver workers each. The application assigns this limit. The calibrated dispatcher sees the batch counts and worker limit, without any signal about background jobs, paths or maze families. We froze its choices from [separate calibration data](calibration.json) before generating A and B.

| Side 33 / side 65 | 1 worker | Fastest in A/B | 8 workers | Fastest in A/B |
|---|---|---:|---|---:|
| 512 / 128 | Forward | 27/32 | CPU | 11/32 |
| 128 / 512 | Reverse | 24/32 | Half | 14/32 |
| 2,048 / 128 | Forward | 32/32 | Reverse | 4/32 |

“Fastest” counts how often the selected strategy had the lowest fixed-control median in that cell. The table picked the winner **83/96** times with one worker and **29/96** with eight. On eight-worker bursts, picking Reverse cost 13.15 ms on average relative to choosing the best fixed control in each case. The separate live dispatcher timing includes lookup and can differ from the timing of the chosen control.

## Archived comparison on sets A and B

All tables use milliseconds, with **mean ± sample SD over eight frozen fits** (110201–110208). Within each fit, each policy runs six times per request type in balanced order. Each cycle sums its six request medians. The comparator is the fastest single fixed strategy for that fit's entire cycle. Percentages compare means. The decision uses each unrounded pair.

| Condition | Best fixed | Adaptive execution | Adaptive with setup | Saving with setup | ≥10% before → after setup |
|---|---:|---:|---:|---:|---:|
| Ordinary A | 232.86 ± 73.71 | 197.51 ± 55.55 | 239.10 ± 55.55 | −2.68% | 6/8 → 0/8 |
| Ordinary B | 216.35 ± 71.50 | 193.24 ± 79.60 | 234.83 ± 79.60 | −8.54% | 4/8 → 1/8 |
| Four jobs A | 273.89 ± 84.83 | 226.19 ± 74.89 | 267.78 ± 74.89 | +2.23% | 6/8 → 1/8 |
| Four jobs B | 261.28 ± 82.59 | 220.07 ± 95.13 | 261.67 ± 95.13 | −0.15% | 6/8 → 2/8 |

Calibration took 7,986.22 ms including warmup, timing, checking and selection. Dividing by 1,152 adaptive requests adds **6.93 ms per request** or **41.59 ms per cycle**. The first cycle alone would cost 8.18–8.21 seconds with calibration. Generating its separate input set took another 4.71 seconds, reported separately from setup. Common compilation, buffer allocation and pool creation are outside these figures.

Holding the observed mean execution times constant, a one-time calibration would break even against the best single fixed policy after **1,356**, **2,076**, **1,008** and **1,164** requests respectively, rounded up to whole cycles. Those volumes project parity. Even with free calibration, ten paired cycles missed the 10% target.

### Stronger controls

For each fit, choose one fixed policy per worker budget in hindsight, then sum both subtotals. A more optimistic reference chooses a winner for each of the six requests. The last three columns isolate the eight-worker subtotal.

| Condition | Best per budget | Best per request | CPU ×8 | Adaptive ×8 with setup | ≥10% vs CPU ×8 |
|---|---:|---:|---:|---:|---:|
| Ordinary A | 202.37 ± 65.98 | 167.57 ± 51.75 | 78.13 ± 47.93 | 108.98 ± 34.11 | 0/8 |
| Ordinary B | 189.62 ± 60.93 | 152.39 ± 52.18 | 93.79 ± 62.98 | 116.93 ± 50.74 | 0/8 |
| Four jobs A | 235.11 ± 54.57 | 196.96 ± 56.14 | 112.91 ± 50.42 | 125.67 ± 38.41 | 1/8 |
| Four jobs B | 232.76 ± 76.47 | 185.73 ± 60.09 | 128.87 ± 88.40 | 127.27 ± 55.42 | 2/8 |

The charged dispatcher cleared the margin against the best per-budget policy in **0/32** comparisons and against eight-worker CPU in **3/32**. Much of the opportunity comes from how many CPU workers the application makes available.

### D2.3 request size · 512 small and 128 large

“Best” takes the minimum fixed time separately for each fit. Adaptive includes the 6.93 ms charge.

| Condition | Workers | CPU | Forward | Adaptive | Best |
|---|---:|---:|---:|---:|---:|
| Ordinary A | 1 | 62.35 ± 40.67 | 25.13 ± 10.79 | 34.14 ± 13.70 | 25.13 ± 10.79 |
| Ordinary B | 1 | 56.42 ± 29.98 | 26.64 ± 14.72 | 34.00 ± 16.18 | 25.80 ± 13.15 |
| Four jobs A | 1 | 73.70 ± 31.60 | 37.06 ± 17.06 | 45.94 ± 20.27 | 34.00 ± 14.01 |
| Four jobs B | 1 | 63.27 ± 29.70 | 30.73 ± 14.57 | 35.39 ± 12.33 | 29.29 ± 11.96 |
| Ordinary A | 8 | 14.14 ± 9.62 | 16.45 ± 6.83 | 21.97 ± 10.67 | 12.50 ± 8.38 |
| Ordinary B | 8 | 23.85 ± 19.19 | 13.34 ± 3.89 | 26.56 ± 12.04 | 12.09 ± 4.86 |
| Four jobs A | 8 | 28.61 ± 15.66 | 20.74 ± 9.37 | 35.27 ± 21.26 | 19.94 ± 10.17 |
| Four jobs B | 8 | 31.77 ± 25.98 | 17.94 ± 6.30 | 34.37 ± 19.58 | 16.87 ± 7.20 |

## Exploratory check on set C

After seeing the first three paired fits we wrote a [separate protocol](direct-protocol.md) and froze the [direct rule](../../code/scripts/d24/direct.py) before generating C. Use Forward if the small grids are at least as numerous as the large ones. Otherwise choose Reverse with one worker and Half with eight. The rule needs no calibration at deployment. Development used early results from A and B.

Under ordinary use, the rule averaged **140.29 ± 29.20 ms** versus **145.54 ± 13.05 ms** for Forward, the best single fixed policy in every fit. That is a 3.60% mean saving, with **2/8** clearing 10%. It passed **1/8** against the per-budget choice (125.81 ± 9.18 ms). At eight workers the rule chose the fastest strategy on **0/24** requests across fits and took 65.11 ± 14.32 ms versus 34.21 ± 4.89 ms for CPU, passing **0/8**. The session and machine load changed, so compare against the controls timed within C.

### A promising case for a fixed policy

This comparison emerged during analysis. It uses the fixed Forward measurement, independent of any setup charge. For one CPU worker and 2,048 small plus 128 large mazes, take the fastest of CPU, Metal, Reverse and Half separately per fit. Metal was that runner-up 37 times and Reverse three times.

| Condition | Forward | Next fastest | Mean saving | Smallest paired saving |
|---|---:|---:|---:|---:|
| Ordinary A | 41.34 ± 12.65 | 64.67 ± 15.08 | 36.08% | 25.70% |
| Ordinary B | 35.43 ± 12.15 | 58.62 ± 16.85 | 39.57% | 31.69% |
| Four jobs A | 42.00 ± 14.13 | 60.63 ± 11.72 | 30.73% | 16.36% |
| Four jobs B | 40.48 ± 17.04 | 68.07 ± 27.40 | 40.53% | 25.32% |
| Ordinary C | 27.11 ± 7.26 | 46.18 ± 8.28 | 41.29% | 28.89% |

These 40 comparisons reuse the eight fits and three sets on a single machine. They do not establish 40 independent replications. At eight workers on C, fixed Forward took 31.87 ms on average for the same burst, versus 16.60 ms for CPU. A useful D2.5 test would freeze the one-worker comparison, vary the batch ratio on fresh layouts and repeat in quieter sessions, retaining parallel CPU controls.

## Correctness, cost and limits

- All 5,120 A/B and 2,560 C layouts were new, with 2,560 additional calibration layouts. The generator excludes all 3,968 earlier D2.2 and D2.3 layouts up to square symmetries, ignoring endpoints. Requests reuse balanced prefixes within each set. Maximum shortest-path distances were 1,558, 1,616 and 1,556 on A, B and C.
- The [main run](results.json) recorded 6,912 timed requests and 7,962,624 maze predictions. The [direct rule](direct.json) added 1,728 requests and 1,990,656 predictions. Every prediction matched the canonical mask and earliest tick (2d + 1 for distance d). Calibration contributed 150 timed requests and 172,800 more correct predictions. All runs had zero timeouts, zero additional probe columns and maximum recorded drift at most 5.97 × 10⁻⁸.
- We used the frozen full-squaring stay gate at temperature 0.24 with no Jacobian probes. These results concern scheduling. The [D2.2 Jacobian controls](../d22/README.md) still govern claims about the benefit of the Jacobian itself.
- Hardware was a 12-core Apple M4 Pro running macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. Ordinary means no extra benchmark jobs. The Mac was busy with unrelated work. One-minute load averages sampled at block start ranged from 58.7 to 217.6 in ordinary A/B, 61.5 to 216.4 with competition and 32.6 to 48.4 on C. The four temporary CPU jobs completed 26,250 calls on calibration inputs. The overlapping load ranges and large variation limit claims about the causal effect of contention.
- Caller time covers policy selection, submission, transfers, processing, synchronization and ordered output assembly. Grading happens outside that timer. The archive retains caller times, total GPU time per request, device counts, mask and tick digests and per-fit decisions. For 1,470 Metal requests across calibration and sets A–C, only the sum of two sequential commands survives. Their individual durations cannot be recovered.
- The audit regenerates reference targets and checks the records. It recognizes the three original files by SHA-256 and verifies their actual schedules. New records use format version 2. Each trial includes a `command_ns` pair for sides 33 and 65, with zero for a side that used no Metal command. The sum must equal `device_ns` and fit within the caller time. Each device must account for at least one column per assigned maze.

## Reproduce

From the repository root, with the [Python dependencies](../../code/requirements.txt) installed, audit the committed records and rebuild the offline explorer without a GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d24.report --out "$out/report.html"
cmp experiments/d24/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d24.py
```

Live timings require Apple Metal, a compatible macOS SDK and clang++. These commands remeasure the same layouts with the corrected schedule and a fresh calibration. The `--records` directory supplies the inputs for each subsequent step. Omitting it reads the committed files. Keep remeasurements separate from the archive.

```sh
run="$(mktemp -d)"
python3 -m scripts.d24.calibrate --out "$run/calibration.json" --cache "$run/cal"
python3 -m scripts.d24.evaluate --records "$run" --out "$run/results.json" --cache "$run/ab"
python3 -m scripts.d24.direct --records "$run" --out "$run/direct.json" --cache "$run/c"
python3 -m scripts.d24.report --records "$run" --out "$run/report.html"
```

With `--cache`, each scorer saves the newly generated NPZ inputs and block records in that directory. Without it, the scorer still checkpoints timed blocks beside the output in a directory ending in `.blocks`. A failed measurement saves the partial block with diagnostics before the error propagates. The original calibration and A/B sessions used explicit caches and completed without errors. The failure logging change landed while A/B was in flight.
