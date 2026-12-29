# D3.2 · Does GPU ordering make adaptive routing reliable?

[Interactive comparison](results.html) · [Every batch and miss](details.md) · [Protocol](protocol.md) · [Follow-up plan](confirmation-plan.md) · [Code](../../code/scripts/d32/)

**No rule met the full latency target.** On 24 unfiltered batches StepAxes, the primary rule, saved **0.59%** on average against Step8. It beat Flex8 by 4.69% but trailed FixedAxes by 0.10%. It stayed within 10% of the faster control in **171/192** comparisons, up from 168/192 for Step8. The target was 192/192.

**Guard8 had the best mean** among the three candidates at 10.384 ms. It alone beat both control means in each natural session. It saved 5.57% against Flex8 and 0.82% against FixedAxes overall. It still missed the limit nine times, once by reaching 25.01% overhead. Its two changes had opposite effects. Raising the GPU quota earlier helped at S704. Sending everything to the CPU on Half forks hurt in both sessions.

**The clearest gain came from ordering the same 256 GPU cases.** On the ten natural batches where that order changed, FixedAxes cut GPU time by 23.72% and caller time by 4.43%. Across all 24 batches the caller saving was 0.95%. A [fresh check](#fresh-s896-and-s897-check) of two promising mixtures had no order changes and missed the limit twice.

These results measure scheduling on an Apple M4 Pro with eight frozen fits. The solver, stopping rule and fit weights stayed fixed. All repeated outputs matched the reference. This experiment does not test training, general reasoning or a new Jacobian method.

## What the rules do

In [D3.1](../d31/README.md), sending 192 mazes to Metal near the crossover improved the average. A [separate experiment](../d31/follow-up.md) suggested that ordering tied scores could help without changing which mazes ran on the GPU. D3.2 combines these ideas and measures what each contributes.

Each call solves 2,048 small 33×33 mazes and 128 large 65×65 mazes. Eight CPU workers start the large grids while a scan counts rows and columns whose four sampled cells are all walls. Q counts small grids scoring at most five and L counts those scoring at most 15. Metal gets the lowest scores with ties resolved by input position. All hybrid policies queue the remaining CPU cases in the same order by score band, 6–15 first, then 0–5 and then higher scores. No labels, fit identity, reference work or previous timing enters the decision.

**Axes** breaks ties only after the GPU members have been selected. Within the selected cases scoring six, it moves grids with blocked samples in both orientations ahead of those with blocked samples in one orientation. Within each subgroup it preserves input order. It leaves the CPU schedule alone.

| Policy | Small GPU quota | Axes |
| --- | --- | --- |
| Flex8 | Q rounded down to a multiple of 64 and capped at 512 | No score-six cases selected |
| FixedAxes | 256 | Yes |
| Fixed256 | 256 | No |
| Step8 | Flex8 unless Q < 256. In that case send 192 at L = 896–1,023 and 256 at L ≥ 1,024. Below 896 use Flex8. | No |
| StepAxes, primary | Same as Step8 | Yes |
| Guard8 | Same as StepAxes except zero at Q = 0 and L ≤ 1,024, and 192 at 0 < Q < 256 and 768 ≤ L < 896 | Yes |

FlexRepeat and FixedRepeat independently repeat the two matched controls, Flex8 and FixedAxes. CPU8 and Metal run both sizes on one device. The [protocol](protocol.md) fixes the mixtures, schedules and scoring before any new test inputs.

## Registered decisions

The rule must beat both matched control means in each session and take at most 10% more time than the faster of those controls on **every** comparison. Each pair fixes one batch, one session and one of eight fitted models. We take the median of ten full calls per policy. Each includes inspection, sorting, CPU and Metal work, transfers, waits and output restoration. We compare doubled integer medians before rounding and weight all pairs equally. A positive saving means less time, computed as one minus the ratio of means. Worst is the largest percentage overhead against the faster matched control.

The main sweep uses unfiltered shuffled batches with 64 islands, 64 rooms, S slaloms and the remaining small grids filled by forks. Boundary cases are intentionally conditioned and scored separately. Transfer changes the family mix. Eight fits of the same batch share the layouts. A larger count of fit comparisons does not increase the number of independent inputs.

| Group | Session | Rule | Rule ms | Flex8 | FixedAxes | Within 10% | Worst | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | StepAxes | 11.227 | 11.820 | 11.161 | 83/96 | +22.38% | Fail |
| Main | First | Step8 | 11.249 | 11.820 | 11.161 | 85/96 | +38.15% | Fail |
| Main | First | Guard8 | 11.057 | 11.820 | 11.161 | 93/96 | +14.88% | Fail |
| Main | Second | StepAxes | 9.733 | 10.172 | 9.778 | 88/96 | +20.56% | Fail |
| Main | Second | Step8 | 9.837 | 10.172 | 9.778 | 83/96 | +31.13% | Fail |
| Main | Second | Guard8 | 9.711 | 10.172 | 9.778 | 90/96 | +25.01% | Fail |
| Boundary | First | StepAxes | 11.802 | 12.627 | 11.629 | 30/32 | +16.85% | Fail |
| Boundary | First | Step8 | 12.043 | 12.627 | 11.629 | 27/32 | +18.24% | Fail |
| Boundary | First | Guard8 | 11.867 | 12.627 | 11.629 | 31/32 | +14.65% | Fail |
| Boundary | Second | StepAxes | 9.768 | 10.257 | 9.510 | 26/32 | +32.63% | Fail |
| Boundary | Second | Step8 | 10.051 | 10.257 | 9.510 | 22/32 | +17.30% | Fail |
| Boundary | Second | Guard8 | 9.573 | 10.257 | 9.510 | 30/32 | +14.12% | Fail |
| Transfer | First | StepAxes | 13.643 | 14.248 | 14.050 | 63/64 | +20.62% | Fail |
| Transfer | First | Step8 | 13.677 | 14.248 | 14.050 | 62/64 | +28.84% | Fail |
| Transfer | First | Guard8 | 13.856 | 14.248 | 14.050 | 58/64 | +16.00% | Fail |
| Transfer | Second | StepAxes | 11.801 | 12.211 | 12.006 | 62/64 | +21.06% | Fail |
| Transfer | Second | Step8 | 11.753 | 12.211 | 12.006 | 63/64 | +10.27% | Fail |
| Transfer | Second | Guard8 | 11.884 | 12.211 | 12.006 | 61/64 | +18.22% | Fail |

See [all comparator statistics, repeat differences and 95 misses](details.md) and the [unrounded summary](summary.json). To inspect an individual fit and the ten timed rounds, download [results.html](results.html) and open it locally. The interactive view covers the original sessions only.

## When did ordering help?

The two direct comparisons hold GPU membership and CPU order fixed. The stable reference is Step8 for StepAxes and Fixed256 for FixedAxes. GPU time is the measured device duration. It overlaps CPU work, so less GPU time need not translate into an equal caller saving.

| Axes rule | Order | Batches | Stable ms | Axes ms | Saved | Wins | Stable GPU ms | Axes GPU ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| StepAxes | all | 24 | 10.543 | 10.480 | +0.59% | 94/192 | 4.805 | 4.427 |
| StepAxes | changed | 9 | 11.083 | 10.864 | +1.97% | 38/72 | 6.438 | 5.472 |
| StepAxes | same | 15 | 10.219 | 10.250 | -0.30% | 56/120 | 3.825 | 3.799 |
| FixedAxes | all | 24 | 10.570 | 10.470 | +0.95% | 100/192 | 6.345 | 5.649 |
| FixedAxes | changed | 10 | 11.115 | 10.622 | +4.43% | 56/80 | 7.329 | 5.590 |
| FixedAxes | same | 14 | 10.182 | 10.361 | -1.76% | 44/112 | 5.642 | 5.691 |

StepAxes actually reordered cases on 9 of 24 natural batches, all with Q = 127. The pattern depended on the quota.

| Quota when order changed | Batches | Step8 → StepAxes ms | GPU ms | Saved | Wins | Within limit before → after |
| ---: | ---: | --- | --- | ---: | ---: | ---: |
| 192 | 5 | 10.547 → 10.513 | 5.501 → 5.452 | 0.32% | 15/40 | 34 → 35 |
| 256 | 4 | 11.753 → 11.303 | 7.610 → 5.497 | 3.82% | 23/32 | 22 → 31 |

The 256 result comes from only four independent batches. It varied even among these. On the second S1792 batch StepAxes reordered cases but averaged 4.62% slower than Step8. On transfer, StepAxes never changed the order. StepAxes and Step8 each stayed inside on 125/128 comparisons and missed on different pairs.

### A consistent result at a fixed quota

At a fixed quota of 256, the order changed in ten natural batches. **All ten had lower mean caller time with FixedAxes than Fixed256.** The first session saved 4.01% over four such batches and the second saved 4.71% over six. Across these ten, GPU time fell **23.72%** (78/80 wins). Caller time fell **4.43%** (56/80 wins). The other fourteen batches had no change in order and averaged 1.76% slower.

An exploratory check with FixedRepeat also found a lower caller mean on each of the same ten batches, saving 4.60% overall on those ten. It shares the input and Fixed256 reference, so it checks measurement sensitivity without adding independent evidence. See [all 24 comparisons and calculation](fixed-order.md).

On the same five natural batches where StepAxes reordered 192 cases, FixedAxes also reordered 256 cases. Within each quota, comparing against stable order saved 0.32% at 192 and 5.27% at 256. GPU times tell the same story (5.501 → 5.452 ms and 7.351 → 5.630 ms). This isolates the comparison to the same batches. The quotas themselves select different numbers of cases.

### Constructed boundary

S895 and S896 straddle the switch from 192 to 256 GPU cases. Here only the Q = 127 panels deliberately include one room with a score of six and blocked samples in both orientations. “Batches changed” counts how often Axes moved any selected index across two draws. Within counts use the faster matched control. Savings and wins use Step8.

| Batch | Quota | Batches changed | Step8 ms | StepAxes ms | Saved | Wins | Within 10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q127-895 | 192 | 1 | 10.723 | 10.639 | +0.78% | 10/16 | 13/16 |
| Q128-895 | 192 | 0 | 11.342 | 11.201 | +1.24% | 13/16 | 14/16 |
| Q127-896 | 256 | 2 | 11.259 | 10.472 | +6.99% | 13/16 | 15/16 |
| Q128-896 | 256 | 0 | 10.865 | 10.827 | +0.35% | 8/16 | 14/16 |

The largest direct saving was 6.99% on Q127-896, where coverage rose from 10/16 to 15/16. Conditioning gives more examples of a potential effect but changes how often it appears. Across all four boundary conditions StepAxes still missed eight times.

## Separate the two Guard8 changes

Only S704 and Half forks changed quota relative to StepAxes. Savings in this table use StepAxes as the reference.

| Session | Batch | StepAxes GPU | Guard8 GPU | StepAxes ms | Guard8 ms | Saved | StepAxes within | Guard8 within |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S704 | 64 | 192 | 11.960 | 11.083 | +7.33% | 1/8 | 8/8 |
| Second | S704 | 128 | 192 | 9.232 | 9.126 | +1.14% | 7/8 | 7/8 |
| First | Half forks | 256 | 0 | 11.103 | 12.184 | -9.73% | 8/8 | 5/8 |
| Second | Half forks | 256 | 0 | 11.466 | 12.068 | -5.25% | 7/8 | 5/8 |

At S704 the earlier 192 step saved **4.63%**, won 13/16 pairs and improved coverage from 8/16 to 15/16. On Half forks the CPU fallback cost **7.46%**, losing 12/16 pairs. It missed the limit on 6/16 versus 1/16 with StepAxes. Guard8 covered 119/128 on transfer. Each of these contrasts spans just two new batches.

## Fresh S896 and S897 check

The four original unfiltered S896 and S897 batches suggested a larger effect. StepAxes averaged 9.893 ms against 10.521 ms for Step8, saved 5.97%, won 26/32 and stayed within the limit on all 32. This slice was selected after inspecting the sweep. We registered a [separate test](confirmation-plan.md) at `29a58e2` before drawing eight new batches. We required a lower mean than Step8 and no breaches against the faster control in **each** new process.

**The perfect record did not replicate.** StepAxes beat Step8 by 3.10% and 0.06% in the two sessions, with one breach in each. It beat both matched means only in the first session. Neither session passed either test. In all eight fresh batches Q was 128 and Axes changed **zero** positions. These data test the unfiltered rule but give no new evidence about the benefit when an order actually changes.

Times are mean caller milliseconds. Changed counts reordered batches. Wins and savings compare StepAxes with Step8. Within and worst compare it with the faster original control.

| Session | Changed | Step8 | StepAxes | Flex8 | FixedAxes | Saved | Wins | Within | Worst |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 0 | 10.366 | 10.044 | 11.003 | 10.164 | +3.10% | 20/32 | 31/32 | +13.18% |
| Second | 0 | 9.706 | 9.700 | 10.469 | 9.626 | +0.06% | 16/32 | 31/32 | +10.50% |
| Pooled | 0 | 10.036 | 9.872 | 10.736 | 9.895 | +1.63% | 36/64 | 62/64 | +13.18% |

| Session | Batch | Q | Moved | Step8 | StepAxes | Flex8 | FixedAxes | Saved | Wins | Within | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First | S896-1 | 128 | 0 | 10.273 | 9.973 | 11.071 | 10.308 | +2.92% | 6/8 | 8/8 | +2.10% |
| First | S896-3 | 128 | 0 | 10.488 | 10.125 | 10.952 | 10.080 | +3.46% | 5/8 | 8/8 | +7.04% |
| First | S897-2 | 128 | 0 | 10.314 | 10.075 | 10.855 | 10.029 | +2.31% | 3/8 | 7/8 | +13.18% |
| First | S897-4 | 128 | 0 | 10.390 | 10.004 | 11.133 | 10.239 | +3.71% | 6/8 | 8/8 | +2.37% |
| Second | S896-1 | 128 | 0 | 9.705 | 9.644 | 10.633 | 9.532 | +0.62% | 4/8 | 8/8 | +6.89% |
| Second | S896-3 | 128 | 0 | 9.852 | 9.809 | 10.434 | 9.787 | +0.44% | 3/8 | 8/8 | +6.21% |
| Second | S897-2 | 128 | 0 | 9.537 | 9.518 | 10.373 | 9.527 | +0.20% | 4/8 | 8/8 | +2.98% |
| Second | S897-4 | 128 | 0 | 9.732 | 9.831 | 10.436 | 9.659 | -1.02% | 5/8 | 7/8 | +10.50% |

Both misses involved fit 110204 and FixedAxes. In the first process, S897-2 took 11.654 ms against 10.297 ms (+13.18%). In the second, S897-4 took 10.974 ms against 9.931 ms (+10.50%). Only the first also exceeded the limit against the faster repeated control. Median block loads were 8.37 and 12.76. StepAxes and Step8 shared GPU members, their order, CPU order and solver work on every new pair. Their pooled mean GPU times were 5.435 and 5.433 ms respectively. The measured 1.63% caller difference cannot be attributed to changed GPU packing.

[First recording](confirm-first.json) · [Second recording](confirm-second.json) · [Separate decisions and misses](confirmation.json)

## How variable were the timings?

In 24 of 192 natural comparisons at least one repeated control differed from its original by more than 10%. Of the 21 StepAxes misses, ten also exceeded 10% relative to the faster repeat. For Guard8 that count was five of nine. Even identical assignments sometimes crossed the limit. The original controls determine every registered decision.

Both sessions met the load check at the start (26.21 and 20.09). The median one-minute load at block starts was 37.42 and 19.81 respectively. Other work ran on the machine. The [load split](load.md) was specified partway through the first session. “Batches” counts distinct batches represented in a row, and a batch can span both rows. “Within” counts fit comparisons. Repeat outliers count pairs with either control differing by more than 10% in either direction.

| Group | Session | Load | Pairs | Batches | StepAxes ms | Within | Guard8 ms | Within | Repeat outliers |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | ≤32 | 27 | 12 | 10.534 | 23 | 10.278 | 26 | 4 |
| Main | First | >32 | 69 | 12 | 11.499 | 60 | 11.361 | 67 | 11 |
| Main | Second | ≤32 | 96 | 12 | 9.733 | 88 | 9.711 | 90 | 9 |
| Main | Second | >32 | 0 | 0 | — | — | — | — | — |
| Half forks | First | ≤32 | 2 | 1 | 10.008 | 2 | 9.973 | 2 | 0 |
| Half forks | First | >32 | 6 | 1 | 11.468 | 6 | 12.921 | 3 | 1 |
| Half forks | Second | ≤32 | 8 | 1 | 11.466 | 7 | 12.068 | 5 | 2 |
| Half forks | Second | >32 | 0 | 0 | — | — | — | — | — |

These are observational comparisons. Load, order, fit and batch composition can vary together. No observations were dropped or rerun. Use within-session comparisons and avoid inferring speed changes from absolute times in other studies.

## Next test

Test the earlier 192 step by itself, keeping the existing StepAxes quota for Half forks. Repeat S704 and its neighboring mixtures on more independently generated batches. At 256, compare the two GPU orders on the same members with a repeated identical-order control. Separate cases where the order changes and measure the frequency of those cases in unfiltered samples. Keep the original full-sweep ceiling and report transfer separately.

## Reproduce

The two original processes used revisions `c353886` and `55070f4` with identical timed code. They added 98,560 fresh grids to the 418,176 earlier layouts. Each process made 19,200 timed calls over 192 blocks. The longest reference paths were 1,504 and 1,508 steps. The two follow-up processes used `364eccf` and added 16,640 grids. Future experiments should exclude **533,376** distinct layouts by regenerating both original sessions, then both follow-ups in order.

Across the four processes, **44,800 calls** covered **97,484,800 repeated maze solves**. All returned the canonical path mask at tick 2d + 1 for reference distance d. Maximum recorded drift was 1.19 × 10⁻⁷. There were no timeouts, extra Jacobian probes or performance retries. Counts include repeated measurements and shared large grids. The environment was macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0.

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The offline audit regenerates the input panels from seeds, checks the source hash and fit pins, and validates timing order, quotas, assignments, work, references and decisions without a GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d32.report --out "$out/report.html" --confirmation "$out/confirmation.json" > "$out/summary.json"
cmp experiments/d32/results.html "$out/report.html"
cmp experiments/d32/summary.json "$out/summary.json"
cmp experiments/d32/confirmation.json "$out/confirmation.json"
python3 -m pytest -q code/tests/test_d32.py
```

For new timings, run each session in a separate process on a Mac with Metal, clang++ and the macOS SDK. Use separate, fresh destinations. The default command regenerates the exclusions. The optional `--prior-archive` argument accepts only the D3.1 study ZIP pinned in the [protocol](protocol.md).

```sh
python3 -m scripts.d32.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d32.run second --out "$out/second.json" --cache "$out/second"
python3 -m scripts.d32.confirm first --out "$out/confirm-first.json" --cache "$out/confirm-first"
python3 -m scripts.d32.confirm second --out "$out/confirm-second.json" --cache "$out/confirm-second"
```

The live commands use the checked-in manifests to verify all preceding layouts. Fresh recordings use the same seeded layouts. Timings will differ. The follow-up can optionally load the pinned D3.1 archive with `--archive` and the two verified D3.2 caches with `--first` and `--second`. The audit always regenerates from seeds.
