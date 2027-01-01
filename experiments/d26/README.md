# D2.6 · Sharing work with Metal at eight CPU workers

**Dense8 beat the faster CPU-only strategy in 62 of 64 base comparisons and 31 of 32 double-size comparisons.** It reduced mean caller time by **13.82%** and **12.04%**, respectively, on this M4 Pro. The [registered test](protocol.md) required at least 10% savings in every pair. The base result was **53/64** and the double-size result was **25/32**. Both missed that stricter target.

Dense8 beat the previous [D2.5 CPU8](../d25/README.md) in every main comparison. A faster CPU implementation accounted for some of that gain. The remaining benefit from using Metal was substantial on average, but the best hybrid assignment changed between sessions. A [separate check](#does-density-generalize) shows why it would be premature to make density the default for every workload.

[Interactive comparison](results.html) · [Question](plan.md) · [Code](../../code/scripts/d26/) · [Tests](../../code/tests/test_d26.py) · [First recording](first.json) · [Second recording](second.json) · [Mix check](mix.json)

Open the HTML locally. Choose a comparator, session and fitted model, then select a batch. The ranking shows all eight strategies. The main-study totals exclude the exploratory session.

## What the comparison measures

A base request returns the ordered paths and stopping ticks for 2,048 side-33 mazes and 128 side-65 mazes. Double batches contain 4,096 and 256. **Dense8** counts open cells in each small maze and sends the densest quarter to Metal. Eight CPU solver workers handle the rest, starting with the large grids. Density sorting, gathering, CPU and GPU work, synchronization and reassembly all run on the caller clock.

- **CPU8** uses the previous eight contiguous CPU shards per size. **Queue8** uses the same CPU engine with the new shared work queue, 16 large or 64 small mazes per tile. It prepares the native parameters once per request and writes directly to disjoint output slices. The faster of these controls is chosen separately for each fit and batch. Queue8 won that comparison in 93 of 96 pairs.
- **Tail8** shares Dense8's CPU queue and GPU count but sends the last quarter of small mazes without sorting. **Share8** sends the latter half of the small batch to Metal. **Half8** sends half of the large batch. **Forward8** sends all small mazes. **Metal** handles both sizes on the GPU.
- We used D2.4's [separate calibration inputs](../d24/calibration.json) for a [pilot](pilot.json) before freezing the assignments. Its timings motivated the rule. There is no calibration on a live request. Neither labels nor reference distances enter the dispatcher.

A pair fixes the fit, session and input batch. Each strategy runs eight times per pair, rotating through every timing position and every within-round predecessor. Decisions use exact medians of caller nanoseconds. Timings below are milliseconds per request, **mean ± sample SD across eight fits** for each batch. Percent savings compare means. Negative savings indicate a slowdown.

## Primary result by batch

D and E replay D2.5 verbatim in both sessions. F and G are new in session 1, H and I in session 2. Two-letter batches concatenate the corresponding inputs by size. These double batches reuse layouts. The same eight fits run throughout on one shared machine.

| Session | Set | Dense8 | Faster CPU control | Saving | Smallest paired saving | ≥10% |
|---|---|---:|---:|---:|---:|---:|
| 1 | D | 9.83 ± 0.72 | 11.23 ± 0.93 | 12.48% | 7.27% | 6/8 |
| 1 | E | 9.64 ± 0.51 | 11.11 ± 0.67 | 13.17% | 6.07% | 6/8 |
| 1 | F | 9.38 ± 0.50 | 11.14 ± 0.75 | 15.80% | 6.94% | 7/8 |
| 1 | G | 9.50 ± 0.75 | 11.04 ± 0.68 | 13.90% | −1.96% | 7/8 |
| 1 | DE | 18.75 ± 1.54 | 21.32 ± 1.73 | 12.06% | 7.05% | 5/8 |
| 1 | FG | 18.53 ± 1.47 | 21.34 ± 1.79 | 13.16% | 8.33% | 6/8 |
| 2 | D | 16.03 ± 13.77 | 19.27 ± 16.13 | 16.81% | 13.89% | 8/8 |
| 2 | E | 19.86 ± 16.32 | 21.99 ± 18.13 | 9.67% | −6.88% | 5/8 |
| 2 | H | 20.30 ± 16.99 | 23.82 ± 20.17 | 14.78% | 7.22% | 7/8 |
| 2 | I | 18.21 ± 16.92 | 21.25 ± 19.35 | 14.28% | 8.55% | 7/8 |
| 2 | DE | 34.63 ± 32.85 | 36.98 ± 32.09 | 6.35% | −15.33% | 6/8 |
| 2 | HI | 25.09 ± 15.61 | 30.64 ± 18.41 | 18.11% | 14.87% | 8/8 |

On base batches the 10% test passed **25/32** times on replays and **28/32** on fresh inputs. On double batches it passed **11/16** and **14/16**. The three outright losses were G on fit 110203 (10.56 vs 10.36 ms), E in session 2 on 110204 (12.09 vs 11.32 ms) and DE in session 2 on 110202 (82.33 vs 71.39 ms). Queue8 won each.

## Which change mattered?

The table pools paired medians within each size, weighting every pair equally. The percentage is one minus the ratio of the two pooled means.

| Candidate vs comparator | Base saving | Base ≥10% | Double saving | Double ≥10% |
|---|---:|---:|---:|---:|
| Dense8 vs faster CPU control | 13.82% | 53/64 | 12.04% | 25/32 |
| Dense8 vs CPU8 | 24.18% | 62/64 | 19.72% | 31/32 |
| Dense8 vs Queue8 | 13.83% | 53/64 | 12.11% | 25/32 |
| Dense8 vs best of all seven alternatives | 1.01% | 45/64 | 1.10% | 19/32 |
| Dense8 vs Tail8 | 22.25% | 53/64 | 9.73% | 23/32 |
| Dense8 vs Share8 | 39.41% | 56/64 | 37.91% | 28/32 |
| Tail8 vs faster CPU control | −10.85% | 10/64 | 2.56% | 8/32 |
| Queue8 vs CPU8 | 12.02% | 39/64 | 8.66% | 13/32 |

Dense8 ranked first among all eight strategies in **53/64** base and **28/32** double comparisons. The strongest alternative can change by fit, so the mean advantage against that benchmark was small. Across all 96 pairs the other winners were Share8 (10), Tail8 (3) and Queue8 (2). The [explorer](results.html) and report command show every batch and control separately.

### Identical layouts changed speed

| Replay | Dense8 change in mean time, session 2 vs 1 | CPU8 change | Share8 change | Winner changed |
|---|---:|---:|---:|---:|
| D | +63.11% | +72.36% | +10.90% | 2/8 |
| E | +106.00% | +95.55% | +18.66% | 3/8 |
| DE | +84.70% | +73.82% | +14.25% | 2/8 |

All seven changes occurred with identical inputs and model parameters. The median one-minute load at block start fell from 10.80 to 8.32, within the target of 32 in both sessions. Block readings ranged from 9.79 to 11.98 and from 7.65 to 15.89. A lower system load statistic did not ensure a faster request. We kept the slow final blocks. These observations do not identify the cause of the slowdown.

## Does density generalize?

Every small room maze in D through I has 809 open cells. Every other small grid has at most 762. Rooms make up exactly one quarter of each balanced batch. Thus the rule selected **only room mazes** in both sessions, even though it saw no family labels.

After inspecting the first recording and layout counts we froze a [separate exploratory protocol](mix-protocol.md). A third session reused F and G while holding the large mazes fixed. It used the same strategies, eight fits and timing rules. Its median load was 10.75. The main-study results above exclude this session.

| Small batch | Dense8 | Faster CPU control | Saving | ≥10% vs CPU | Tail8 | ≥10% vs Tail8 |
|---|---:|---:|---:|---:|---:|---:|
| Original F | 26.78 ± 5.87 | 29.46 ± 5.09 | 9.10% | 4/8 | 26.43 ± 5.51 | 0/8 |
| Shuffled F | 24.11 ± 3.75 | 29.33 ± 5.83 | 17.80% | 6/8 | 25.09 ± 4.11 | 1/8 |
| No rooms | 24.62 ± 3.84 | 29.42 ± 3.54 | 16.32% | 7/8 | 25.24 ± 3.62 | 1/8 |
| Half rooms | 24.14 ± 8.01 | 28.50 ± 8.24 | 15.31% | 7/8 | 25.15 ± 7.32 | 2/8 |

Without rooms the GPU received 197 islands and 315 slalom mazes. Its median command duration averaged 15.75 ± 1.98 ms, up from 5.61 ± 0.21 ms on shuffled F. Dense8 still beat the faster CPU time in **31/32** exploratory comparisons overall, but beat Tail8 by 10% in just **4/32**. Share8 and Dense8 each ranked first 13 times and Tail8 six times. The extra session supports a benefit from sharing work. It provides limited evidence that density alone determines a good assignment under different mixtures. Changing the mixture also changes maze difficulty.

A useful follow-up would randomize new layouts across several room proportions and compare density, random assignment and a fixed quarter in multiple sessions. Hold the number of GPU mazes and the CPU queue constant.

## Verification and scope

- The main study used 8,704 new layouts and 4,352 replays. Rotation and reflection checks excluded all 18,560 D2.2–D2.5 layouts when generating new inputs. The longest reference distances in the two sessions were 1,508 and 1,566.
- All 17,825,792 predictions from 6,144 main calls and 4,456,448 predictions from 2,048 exploratory calls matched the canonical paths at the earliest tick (2d + 1 for distance d). These counts include repetitions. Mean recurrent ticks per maze were 294.18, 294.47 and 294.12 in recording order. There were zero timeouts, zero extra probe columns and maximum recorded drift of about 5.96 × 10⁻⁸.
- Each live block checked per-grid work against the CPU-only and Metal-only calls. The offline audit regenerates inputs, checks assignment and output digests, verifies work counts and recalculates every paired decision. It does not remeasure device speed.
- The original recordings saved a single GPU total per request. For the 768 main and 256 exploratory Metal-only calls, the two individual command durations cannot be recovered. The recordings also lack the per-maze control counts needed to reconstruct split-work digests offline. The audit accepts the old format only for the [SHA-256 verified files](../../code/scripts/recordings.py), with bounds on device times and work.
- We used the frozen D2.2 full-squaring stay gate, temperature 0.24 and seeds 110201–110208. This is an execution result on one machine. No Jacobian probes ran. See [D2.2](../d22/README.md) for model ablations.

## Reproduction

Both main sessions ran at [9eb20de](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/tree/9eb20de08d656725abf80c2ae679fdd184638a1c/code/scripts/d26) after the protocol at `5cf4075` and pilot rounding correction at `0d51c13`. The mix check ran at `58e66f9` with the same scoring source hash. Hardware and software were a 12-core Apple M4 Pro, macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0.

The [pilot](pilot.json) slalom Metal median was 12.674625 ms. The protocol now rounds this to 12.67 ms, correcting the earlier 12.68 ms. This display correction leaves the assignments and decision thresholds unchanged.

With the [dependencies](../../code/requirements.txt) installed, run the offline audit from the repository root. No GPU is needed for replay.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d26.report --out "$out/report.html"
cmp experiments/d26/results.html "$out/report.html"
python3 -m pytest -q code/tests/test_d26.py
```

For new measurements use Apple Metal, clang++ and the macOS SDK. Run separate processes in this order. Use new destinations to preserve the published records.

```sh
python3 -m scripts.d26.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d26.run second --out "$out/second.json" --cache "$out/second"
python3 -m scripts.d26.mix --out "$out/mix.json" --cache "$out/mix"
python3 -m scripts.d26.report --records "$out" --out "$out/new-report.html"
```

New sessions use format version 2. Each `command_ns` pair records side-33 and side-65 Metal time, with zero for a CPU-only side. The separately rounded durations sum to `device_ns` and must fit within `wall_ns`. The `cpu8` and `metal` trials store their per-maze column counts in `work`. Replay uses these controls and the regenerated device assignments to verify every strategy’s column digest and totals. All three sessions must use the same scorer.

Caches hold timed blocks and newly generated panels. The mix check reuses F and G. Without a cache, timed blocks still go into a directory ending in `.blocks`. Rejected timed calls record failure details before propagating. To repeat the development pilot separately, supply the D2.4 calibration NPZ directory to `python3 -m scripts.d26.pilot data/calibration --out "$out/pilot.json"`.
