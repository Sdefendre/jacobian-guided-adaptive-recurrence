# D2.9 · Prospective test of a larger GPU share

[Question and origin of the cutoff](plan.md) · [D2.8 measurements](../d28/README.md#next-test)

## Decisions before generating inputs

The primary candidate **Boost8** follows Flex8 unless fewer than 256 small mazes qualify and the 512th lowest score is at most seven. In that case it sends the lowest 256 to Metal. Compute the condition by counting how many score at most seven. This proposal came from D2.8. Do not refit the cutoff.

**Slope8** is a prespecified secondary candidate. It tests a gradual alternative inspired by the [D2.8 histograms](../d28/first.json). Let L count scores at most 15, a broad cutoff between the observed slalom and fork scores. Reserve one GPU case for roughly every eight such inputs, rounded to the nearest tile of 64 (ties up). Use the larger of this quota and Flex8's, i.e. max(Flex8, 64 × floor((L + 256) / 512)). This can raise a small quota to 64, 128, 192 or 256. Evaluate separately even if Boost8 fails.

For each 33×33 grid, count rows 4 to 28 whose cells at offsets 4, 12, 20 and 28 are all walls and add the analogous column count. Index from zero. A score of at most five qualifies. Flex8 sends the qualifying count rounded down to a multiple of 64, capped at 512. Fixed256 and Fixed512 always send that many. All five policies use the same D2.8 native scan, stable ascending scores with ties in input order, eight CPU workers on the remaining grids and all 128 large grids. No labels, times, expected paths or batch names reach the dispatcher. Queue8 uses the same CPU queue alone. CPU8 uses contiguous shards. Metal takes every grid.

### Success criteria

1. **Primary comparison.** For each main session separately, Boost8 must have a lower mean caller time than both Flex8 and Fixed256. In every main pair it must take at most 10% more time than the faster of those two. Both sessions must pass (128/128 pairs within the limit). Repeat the same test separately for Slope8. The faster branch is a hindsight comparator.
2. **Transfer.** Repeat the complete rule on the eight additional rows per session, scored separately. Report every miss, even on identical assignments. A pass on the main sweep alone does not establish transfer.
3. **Magnitude and mechanism.** Report wins, savings of at least 10%, mean savings and worst overhead vs both branches, the per-pair faster branch, Queue8, Fixed512, CPU8 and Metal. Also report the D2.8 comparison to the per-pair faster of Queue8 and Fixed512. Split comparisons with Flex8 by changed and unchanged assignments. Check whether Fixed256 beats Flex8 on the two original extremes across fresh fits and sessions. Do not change the decision rule based on these diagnostics.

A pair fixes the session, shuffled batch and model fit. Use each policy's median of eight wall times. Compute strict wins, savings (10a ≤ 9b) and the slowdown limit (10a ≤ 11b) using integer doubled medians. Weight pairs equally. Mean saving is one minus the ratio of means. Report mean ± sample SD across fits by batch. Fits share inputs within a batch, so these are descriptive measures. The two sessions have distinct inputs.

## Fresh layouts

Each request carries 2,048 small 33×33 grids in the following counts plus a common shuffled batch of 128 large 65×65 grids per session (32 per family). The eight main rows hold islands and rooms constant and vary slalom count, including the two D2.8 extremes. The eight transfer rows change the number of low-score mazes and include higher quotas and the CPU fallback case.

| Group | Slot | Batch | Islands | Rooms | Slalom | Forks |
|---|---:|---|---:|---:|---:|---:|
| Main | 1 | S128 | 64 | 64 | 128 | 1792 |
| Main | 2 | S512 | 64 | 64 | 512 | 1408 |
| Main | 3 | S960 | 64 | 64 | 960 | 960 |
| Main | 4 | S1280 | 64 | 64 | 1280 | 640 |
| Main | 5 | S1440 | 64 | 64 | 1440 | 480 |
| Main | 6 | S1536 | 64 | 64 | 1536 | 384 |
| Main | 7 | S1664 | 64 | 64 | 1664 | 256 |
| Main | 8 | S1792 | 64 | 64 | 1792 | 128 |
| Transfer | 9 | Pure slalom | 0 | 0 | 2048 | 0 |
| Transfer | 10 | Half forks | 0 | 0 | 1024 | 1024 |
| Transfer | 11 | Low 64 | 32 | 32 | 1728 | 256 |
| Transfer | 12 | Low 192 | 96 | 96 | 384 | 1472 |
| Transfer | 13 | Edge 255 | 255 | 0 | 1536 | 257 |
| Transfer | 14 | Edge 256 | 256 | 0 | 1536 | 256 |
| Transfer | 15 | Islands 448 | 448 | 0 | 800 | 800 |
| Transfer | 16 | Balanced | 512 | 512 | 512 | 512 |

Regenerate the 138,624 excluded layouts through D2.8, including its interrupted inputs. Reject duplicate layouts ignoring endpoints under all square symmetries. Use bases 140000 and 141000 respectively. Add ten times the slot (zero for large), then offsets zero through three for the families in table order and four for the PCG64 shuffle. Expect 32,896 new layouts per session, 204,416 total including exclusions. No input reuse between sessions.

## Recording

Use two fresh processes on the M4 Pro. Keep the pinned D2.2 fits 110201–110208, full squaring, stay gate, temperature 0.24, zero Jacobian probes and the D2.8 timing boundary. Start the 16-case large CPU tiles first, scan while they run, enqueue small 64-case CPU tiles in input order and solve the GPU share concurrently. Time one synchronous call including allocation of outputs, selection, transfers, sorting, gathering, waits and reassembly. Exclude setup, compilation, fitting, generation, calibration and validation. Keep persistent pools and contexts. Warm all policies on D2.4 calibration and repeated calibration slaloms with the first fit. Apply D2.5's three load samples at most 32, five seconds apart with a 90-second wait limit. Log the median block-start load.

Use ascending fits and slots 5, 10, 1, 14, 7, 12, 3, 16, 8, 11, 2, 15, 6, 9, 4, 13. Reverse both lists in the second session. Rotate the slot list left five places per fit position. Policies in index order are CPU8, Metal, Queue8, Fixed512, Fixed256, Flex8, Boost8 and Slope8. Shift indices 0, 1, 7, 2, 6, 3, 5, 4 by block number plus round modulo eight, both zero-based. Reverse row order and column order in session two. Each policy occupies each position once and follows every other policy once within rounds.

Freeze the measurement code before new input generation. Check every call against the canonical path and earliest tick (2d + 1 at distance d), independent GPU membership and single-device work per grid. Verify score counts, ordering, repeat stability, no timeouts and no extra probe columns. Retain timings, selections, device times, digests, work, checkpoints and failures. No performance retries.
