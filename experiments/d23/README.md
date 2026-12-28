# D2.3 · When does hybrid maze execution help?

**One CPU worker and the GPU together cut caller time by 54–56% versus serial CPU on the original workload.** The hybrid cleared the 10% threshold against serial CPU, Metal alone and sequential dispatch in every fit on both fresh sets and in a later retest. The larger hardware claim failed. The eight-worker hybrid had the lowest mean in the first session, then **eight CPU workers won all 16 primary comparisons** in the retest.

[Offline timing explorer](results.html) · [Plan](plan.md) · [Frozen protocol](protocol.md) · [Original records](results.json) · [Retest design](retest.md) · [Retest records](repeat.json) · [Implementation](../../code/scripts/d23/) · [Tests](../../code/tests/test_d23.py)

Open the HTML locally. Select a batch, set and fit, then select a strategy for individual calls. The first two workload options compare the same 640 inputs in different sessions.

## What the GPU contributed

[D2.2](../d22/README.md) suggested a 19–20% reduction by adding the GPU time for 512 small mazes to the CPU time for 128 large ones. D2.3 times the entire request, including completion and ordered output. **Split** executes those two calls sequentially. **Overlap** starts the 65 × 65 CPU job and runs 33 × 33 on Metal while it is in flight. **Overlap ×8** divides the 65 × 65 job across eight CPU workers.

The two fresh sets each contain 1,024 distinct grids. The primary request uses 512 at side 33 and 128 at side 65. The larger workloads include the remaining cases. All eight policies and all eight model fits returned the exact canonical path at tick 2d + 1 for every tested maze of distance d. There were no timeouts or capacity failures. The longest paths took 1,574 moves on A and 1,570 on B.

| Caller time in ms per 640 mazes | First A | First B | Retest A | Retest B |
|---|---:|---:|---:|---:|
| Serial CPU | 39.58 ± 7.50 | 44.31 ± 12.01 | 25.48 ± 0.91 | 25.61 ± 1.20 |
| Metal | 28.99 ± 2.21 | 30.56 ± 3.86 | 28.12 ± 3.05 | 28.76 ± 2.44 |
| Split | 27.98 ± 6.01 | 30.42 ± 5.92 | 21.84 ± 2.81 | 21.83 ± 2.65 |
| Overlap | 17.83 ± 3.71 | 19.35 ± 5.66 | 11.47 ± 0.48 | 11.76 ± 0.58 |
| CPU pair | 24.50 ± 5.64 | 26.53 ± 7.79 | 14.58 ± 0.55 | 14.67 ± 0.69 |
| CPU ×2 | 22.87 ± 5.98 | 25.47 ± 8.32 | 13.38 ± 0.42 | 13.37 ± 0.58 |
| CPU ×8 | 11.94 ± 5.00 | 13.73 ± 5.86 | **5.46 ± 0.47** | **5.87 ± 0.52** |
| Overlap ×8 | **10.46 ± 1.43** | **10.64 ± 1.61** | 10.06 ± 1.82 | 10.55 ± 1.51 |

These are means ± sample SD of eight fit medians. Each primary median covers eight timed calls. Percent savings compare unrounded means. Each decision below instead compares paired medians, with **at least 10% lower caller time in all eight fits in each set** required to pass. The original decisions remain fixed. The retest reversed the order of the 16 fit/set blocks, using new pools and the same cases.

| Fits clearing every listed comparison | First A | First B | Retest A | Retest B |
|---|---:|---:|---:|---:|
| Split vs serial CPU and Metal | 3/8 | 1/8 | 6/8 | 5/8 |
| Overlap vs serial CPU, Metal and Split | **8/8** | **8/8** | **8/8** | **8/8** |
| Overlap vs CPU pair and CPU ×2 | **8/8** | **8/8** | 7/8 | 6/8 |
| Overlap ×8 vs fastest CPU-only policy and Metal | 3/8 | 6/8 | 0/8 | 0/8 |
| CPU ×8 vs serial CPU, Metal, Split and Overlap | 7/8 | 8/8 | **8/8** | **8/8** |

- **Sequential dispatch** saved 29.3% and 31.4% over serial CPU in the first run, then 14.3% and 14.8% in the retest. The D2.2 estimate falls between these sessions. The evidence does not support a stable 20% saving.
- **Overlapping the two jobs** saved another 36.3% and 36.4% over Split in the original study, then 47.5% and 46.1% in the retest. CPU pair runs one CPU call per size simultaneously. CPU ×2 gives each size two equal chunks. Overlap beat CPU ×2 by 22.0% and 24.0% initially, then 14.2% and 12.1% on average. Three retest fits missed the paired threshold.
- **Eight workers change the conclusion.** CPU ×8 splits each size eight ways. Its retest means were 78.6% and 77.1% below serial CPU. It beat Overlap ×8 on all 16 retest pairs. For example, on set A the GPU command alone in Overlap ×8 took 9.37 ± 1.85 ms on retest, longer than the 5.46 ± 0.47 ms complete CPU ×8 request. This limits the upside of sending the entire small batch to the GPU.

### Sensitivity to order, load and workload

The Mac was busy. The one-minute system load average at the start of individual blocks ranged from 173 to 261 in the original run and 95 to 118 on retest. A separate D2.1 evaluation ran during the first study. We did not pause other work, remove slow calls or change machine settings. Lower recorded load and the reversal in ranking coincided. Both execution order and time changed, so this comparison cannot isolate the cause. These measurements do not represent an idle machine.

Grouping the primary cases by family as in D2.2 gave Overlap **15.82 ± 2.36** and **17.60 ± 4.72 ms**. It passed both original Overlap decisions in 8/8 fits on each set. The same maze identities, masks and stop ticks were preserved through the permutation. This control uses the same cases and contributes no new layouts.

| Secondary counts at 33 / 65 | Set | Overlap (ms) | CPU ×8 (ms) | Overlap ×8 (ms) | Overlap vs serial CPU, Metal and Split | Overlap ×8 vs CPUs and Metal |
|---|---|---:|---:|---:|---:|---:|
| 128 / 128 | A | 17.64 ± 3.52 | 6.83 ± 1.92 | 6.38 ± 1.26 | 5/8 | 4/8 |
| 128 / 128 | B | 20.13 ± 7.61 | 7.96 ± 4.21 | 7.10 ± 3.30 | 6/8 | 2/8 |
| 128 / 512 | A | 71.72 ± 9.25 | 21.81 ± 4.79 | 20.74 ± 3.15 | 0/8 | 3/8 |
| 128 / 512 | B | 71.32 ± 20.06 | 23.10 ± 15.77 | 22.08 ± 11.93 | 0/8 | 0/8 |
| 512 / 512 | A | 79.50 ± 22.85 | 28.38 ± 11.50 | 23.48 ± 7.69 | 0/8 | 4/8 |
| 512 / 512 | B | 73.66 ± 21.13 | 24.92 ± 9.53 | 20.77 ± 7.09 | 0/8 | 6/8 |

The secondary medians use four timed calls. With 512 large grids, a single CPU worker on the large side takes too long for the other work to hide. No preregistered speed decision passed across all counts. For the next test, compare a fixed CPU ×8 default against a dispatcher that selects a split from calibration on separate cases, charging calibration, input partitioning and reassembly. Include controlled CPU contention and a quiet baseline.

## Correctness, cost and reproducibility

- Use the D2.2 pinned `square_stay` fits 110201–110208. No new training. The shared rule uses temperature 0.24, full normalized squaring, a five-weight learned stay gate and two ticks of history. This is a scheduling study with zero extra probes. The [prior JVP, residual and matched-noise comparison](../d22/README.md) remains unchanged.
- The [generator](../../code/scripts/d23/data.py) uses seeds 123101–123108 and 123201–123208. Each size has 128 cases per family. Inputs alternate islands, rooms, slaloms and forks. Reject all 1,920 D2.2 layouts and new duplicates under square symmetries. Check breadth-first tie priority by descending goal distances. The online solver receives no targets or distances.
- The primary workload costs **242,412 ticks on A and 243,168 on B**, identical for every policy and fit. The CPU-only, Metal-only and hybrid strategies respectively averaged 1,802.79 ± 64.73, 457.70 ± 29.31 and 1,058.21 ± 44.13 thousand sparse columns on A. On B the corresponding counts were 1,806.11 ± 64.10, 459.61 ± 29.71 and 1,061.01 ± 43.46 thousand. CPU uses float64. The packed Metal implementation uses float32, skips redundant stationary work and skips exact zeros. The maximum recorded mass drift was 5.96 × 10⁻⁸. These comparisons combine hardware, arithmetic and implementation effects.
- All **3,584 original and 1,024 retest calls** include dispatch, transitions, synchronization, output transfers and assembly. The clock stops after both complete mark arrays and tick vectors return. Grading, compilation, persistent allocation, warmup and generation are excluded. All 2,949,120 case executions are repeated measurements of **2,048 distinct mazes**. The study verifies every timed output against reference masks and ticks, checks repeated digests and records every latency. Order rotates using a balanced Latin square.
- Apple M4 Pro, 12 CPU cores, 16 GPU cores, 24 GB, macOS 27.4, Apple Clang 21, C++17 with `-O3`, Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6. Setup-inclusive elapsed times were 136.53 and 25.91 seconds. [D2.2](../d22/README.md) base `4286ea3`, protocol `f1d85ca` and order control `af306d2`, scorer `268040b`, original results `61c49d3`, retest plan `54461fb`, repeat implementation `db9244a`.

From the repository root with [dependencies](../../code/requirements.txt) installed, use fresh destinations. The report regenerates layouts and audits both committed measurement files without a GPU. The live benchmarks need a Mac with a compatible Metal SDK and clang++. The repeat command checks the committed original records.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m scripts.d23.report --out "$out/results.html"
python -m pytest code/tests/test_d23.py -q
python -m scripts.d23.evaluate --cache "$out/inputs" --out "$out/results.json"
python -m scripts.d23.repeat --out "$out/repeat.json"
```
