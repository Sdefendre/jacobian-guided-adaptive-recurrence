# D2.5 · Prospective test of the one-worker split

[Plan](plan.md) · [D2.4 observation](../d24/README.md) · Base `c1d53edc0e41a8c00790c4772a1178e5024f8e4d`

Publish this protocol and freeze the scorer before generating test inputs. Keep the same M4 Pro, packed Metal kernels, CPU engine and eight frozen D2.2 `square_stay` pairs (110201–110208). Use full squaring, temperature 0.24, the learned stay gate and zero probes. There is no tuning, prediction-based scheduling or training.

## Cases and sessions

Use [D2.4 generation](../../code/scripts/d24/data.py) to exclude all 14,208 previous D2.2–D2.4 layouts up to rotations and reflection, ignoring endpoints. Build D with seeds 125101–125108, then E with 125201–125208, also excluding D. Each set has 2,048 side-33 and 128 side-65 grids with equal, interleaved contributions from islands, rooms, slalom and forks. Verify all independent reference masks, distances and tie order. Use the first 128, 256, 512, 1,024 or 2,048 small grids with all 128 large grids. These nested batches are paired comparisons. They share layouts.

Use two separate processes and fresh engine contexts, D then E. Warm up all strategies on the old calibration set, once per size using fit 110201. Do not add background jobs, run other benchmarks, stop unrelated processes or throw out busy observations. Before timing, wait up to 90 seconds per session for three one-minute load samples five seconds apart at or below 32. Keep every sample. If the wait expires, measure anyway. Record load before every block. A **lower-load replication** requires both sessions to have median block-start load at most 32 each, below the minimum of D2.4's ordinary A, B and C sessions. This is a relative target. The Mac is shared. An unmet load target leaves the lower-load claim open even if timings pass.

Run fits in ascending order for D and descending for E. Rotate the five sizes by the fit's position in the session, reversing size order for E. Use ten timed rounds per block (one fit, size and session). Use a balanced Latin square on the ten strategies below with first row indices 0,1,9,2,8,3,7,4,6,5. Rotate row order by block and reverse the schedule in E. Each strategy appears once in each position and follows every other strategy once within rounds. Save each caller time and device time. Use each strategy's median over ten calls in a block.

## Strategies in index order

| Name | CPU solver workers | Assignment |
|---|---:|---|
| CPU | 1 | Both batches on CPU |
| Metal | 0 | Both batches on GPU |
| Forward | 1 | Small on GPU, large on CPU concurrently |
| Reverse | 1 | Large on GPU, small on CPU concurrently |
| Half | 1 | Latter half of large on GPU, remaining work on CPU concurrently |
| Sequential | 1 | Small on GPU then large on CPU, same assignments as Forward |
| CPU8 | 8 | Both batches on CPU, eight shards per batch |
| Forward8 | 8 | Small on GPU concurrent with large on CPU |
| Half8 | 8 | Like Half with eight CPU workers |
| Share8 | 8 | Latter half of small on GPU, all large and first half of small on CPU concurrently |

Use D2.4's strategies and D2.3's sequential call. Share8 submits the large shards first, then small shards. Each CPU batch has eight equal contiguous shards. Reassemble in original order. Each grid is solved once per call. Time the complete synchronous request from dispatch to assembled marks and stop ticks, including slices, transfers, joins and any queuing. Exclude common compilation, persistent buffer and pool creation, input generation and grading. Grade every call, check repeated outputs, record work and maximum numerical drift. Retain failures, partial blocks and slow observations. No fallback or reruns for speed.

## Decisions

All timing claims require every answer on both sets to match its canonical path and earliest tick (2d + 1), with no timeouts or extra probe columns. Use unrounded paired medians. Report means and sample standard deviations across eight fits separately per session. Summarize savings as one minus the ratio of means. Also show the smallest paired saving, win counts and the load qualification. There are 16 fit and session pairs per size on one machine.

1. **Primary replication.** At 2,048 + 128, Forward must take at least 10% less time than the fastest of CPU, Metal, Reverse and Half in all 16 pairs. This is the exact D2.4 comparison. Report the stricter result after including Sequential as well.
2. **Overlap.** Does Forward save 10% over Sequential in all 16 pairs at 2,048 + 128? Compare with CPU8 separately at the same margin, without a general speed claim across worker limits.
3. **Batch size.** Report the same comparisons at each tested size. Report the smallest tested count from which the primary margin holds in every pair at that size and every larger tested size. Show individual sizes even if there is no such range. Do not interpolate.
4. **New eight-worker split.** At 2,048 + 128, Share8 must save at least 10% over the fastest of CPU8, Forward8, Half8 and Metal in all 16 pairs. Report other sizes descriptively. No performance-based adjustment of the split.

This study isolates device assignment and concurrency. It makes no new claim about Jacobian features. The [D2.2 ablations](../d22/README.md) remain the relevant model comparison.
