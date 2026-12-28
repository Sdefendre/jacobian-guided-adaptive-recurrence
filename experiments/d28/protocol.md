# D2.8 · Frozen wall cutoff and partial GPU batches

[Question](plan.md) · [Source of the cutoff](../d27/README.md#next-test)

## Decisions before measurement

**Gate8** uses the D2.7 cutoff without tuning. Score each 33×33 grid by counting the sampled lines whose four tokens are all walls, as in Span8. Sample rows and columns 4 through 28 at offsets 4, 12, 20 and 28 (zero-based). Count each orientation separately. A grid qualifies at a score of at most five. If 512 or more qualify, send the lowest 512 scores to Metal, breaking ties by input order. Otherwise send nothing to Metal. Use eight CPU workers for everything else.

**Flex8** is a secondary candidate. Use the same ordering and send up to 512 qualifying grids, rounding down to a multiple of 64. Do not replace Gate8 as the primary candidate after seeing results.

The primary fixed policies are **Queue8** (CPU queue alone) and **Fixed512** (always send 512, using the same native score scan as Gate8). Both branches of Gate8 must reproduce the corresponding control's output and per-grid work. Include **Fixed256** to test whether a smaller constant split is enough. **Span8** is the unmodified D2.7 NumPy version of Fixed512. **CPU8** uses eight contiguous CPU shards. **Metal** takes all grids. These last two also supply the per-maze work controls.

We seek a policy that handles changing workloads with low overhead. A single switch cannot be expected to beat both branches on every individual request. Use these criteria on the eight main batches in each of two sessions.

1. **Primary.** Gate8 must have lower mean caller time than both Queue8 and Fixed512 in each session. In addition, it must stay within 10% of the faster of those two on **every** fit and batch (128/128 pairs). This uses a per-pair hindsight comparator with no selection cost. Report branch agreement, mean and worst overhead. Apply the same test separately to Flex8.
2. **Size of benefit.** For each candidate count outright wins and savings of at least 10% against each fixed policy, Fixed256, Span8 and the faster CPU implementation in each pair. Report the mean benefit relative to the fastest single fixed policy across the main workload. Also compare Flex8 directly to Gate8 on CPU fallback batches.
3. **Transfer.** Apply the primary rules separately to four shifted mixtures per session (64 pairs), excluded from the main result. Report every breach even when mean time improves.

Compute a median of eight caller times per strategy and pair. Use integer doubled medians, strict improvement for wins, 10a ≤ 9b for savings of at least 10% and 10a ≤ 11b for the overhead limit. Weight each pair equally and define mean savings as one minus the ratio of means. Report mean ± sample SD across fits per batch. Do not treat fits on the same inputs as independent datasets.

## Inputs and timing

Use fresh layouts and randomized input order for every row in both sessions. The four columns give counts of 33×33 mazes. Each session also uses one new, shuffled set of 128 large (65×65) mazes, 32 per family, common to all requests within it. Family names, mixture, labels, distances and timings are unavailable to the dispatcher.

| Batch | Islands | Rooms | Slalom | Forks |
|---|---:|---:|---:|---:|
| I0 | 0 | 0 | 1024 | 1024 |
| I256 | 256 | 0 | 896 | 896 |
| I448 | 448 | 0 | 800 | 800 |
| I511 | 511 | 0 | 769 | 768 |
| I512 | 512 | 0 | 768 | 768 |
| I683 | 683 | 0 | 683 | 682 |
| Balanced | 512 | 512 | 512 | 512 |
| Rooms | 171 | 1536 | 171 | 170 |
| Fork-heavy | 64 | 64 | 128 | 1792 |
| Slalom-heavy | 64 | 64 | 1792 | 128 |
| Room edge | 0 | 512 | 768 | 768 |
| Room surplus | 0 | 768 | 1152 | 128 |

I511 and I512 bracket the quota by family count. Decisions always use actual scores. These are independently generated batches, not a one-maze intervention. The last four rows are the transfer test. Use D2.7's generation and PCG64 shuffle with bases 130000 and 131000. Add 10 times the slot (large set 0, then table order 1–12), then 0–3 in family order and 4 for the shuffle. Exclude all 64,512 D2.2–D2.7 layouts, then every earlier new layout up to square symmetry, ignoring endpoints. Expect 24,704 new layouts per session. Regenerate and verify preceding manifests. Freeze all measurement code before generating inputs.

Run two fresh processes on the M4 Pro with the eight pinned D2.2 fits 110201–110208. Use full squaring, temperature 0.24, the stay gate and zero Jacobian probes. Use D2.1 CPU and packed D2.2 Metal. Every hybrid starts 16-case large CPU tiles first, then makes its decision and queues 64-case small tiles in input order. Use a persistent pool, one synchronous caller and persistent GPU contexts. Include inspection, sorting, allocations for outputs, gathering, transfers, solving, waits and reassembly. Exclude model loading, compilation, pool setup, warmup, generation and validation. Selection can overlap CPU work. Record it separately inside the clock.

Warm all eight strategies on D2.4 calibration inputs with the first fit, including fallback on a second calibration request with the small batch drawn from slalom only. Apply the D2.5 load rule (three readings ≤32 five seconds apart, wait up to 90 seconds). Record median one-minute load across block starts. Keep all observations, no performance retries.

Use ascending fits in session one and descending in session two. Start with slots 5, 1, 9, 4, 7, 10, 2, 12, 6, 3, 11, 8 then reverse for session two. Rotate left by five slots per fit position. Use policy order CPU8, Metal, Queue8, Span8, Fixed256, Fixed512, Gate8, Flex8. In each block shift indices 0,1,7,2,6,3,5,4 by round plus block number modulo eight. Reverse rounds and columns for session two. Every policy appears once in each position and follows each other policy once within rounds.

Check every path and tick against the canonical reference at 2d + 1 for distance d. Require no timeout or extra columns. Check ordered GPU membership against an independent implementation, validate per-grid work against CPU8 and Metal and compare repeat digests. Save all elapsed times, device times, score statistics, work, checkpoints and failed attempts. This study tests scheduling, with no change to the model.

## Recording history

See the [interruption and recovery amendment](interruption.md) for the lost checkpoint directory, all surviving summaries, seed change from 130000 to 132000 for the first session and expanded exclusions. The original threshold and tests above remain in force.
