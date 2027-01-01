# D3.6 · Registered calibration test

[Plan](plan.md) · [Prior experiment](../d35/README.md) · [Previous inputs and queue rules](../d35/protocol.md)

## Hypothesis and frozen rule

D3.5 found that the device finishing last can change with the GPU allocation. Before each fit, use a fresh, independent S512 batch and independent large grids. Run three pairs of complete calibration requests, one with 128 and one with 256 small mazes on Metal. Alternate which quota runs first by fit position plus pair index, starting at 128 in session one and 256 in session two. Use the same batch for all six calls within a fit.

Compare the **median last CPU tile finish at 128** with the **median synchronous Metal return at 256**, each an offset from the start of the corresponding request. Choose 256 only if the first is later, otherwise 128. Freeze that choice before timing any test request for this fit. Apply it only for **0 < Q < 256 and 640 ≤ L < 768**, the disputed range from D3.5. Everywhere else use Direct256. Both adaptive calls use the same precomputed choice. Do not refresh it, inspect test outcomes to choose a quota, or use fit or batch identity for routing.

Q counts the small mazes with sampled wall score at most five. L counts those scoring at most 15. Flex8 takes Q rounded down to 64-case groups with a cap of 512. Direct256 uses Flex8 except that positive Q below 256 sends 256 when L ≥ 768. For Q = 0 use zero below 896, 192 up to 1,023 and 256 above that. Fixed128 and FixedAxes always take 128 and 256 respectively. Keep the [D3.5 ordering](../d35/protocol.md#dispatch) on all arms including Axes ties except on Flex8 and its repeat. Eight CPU workers start on the large mazes before the scan.

## Price of calibration

Measure all six calibration calls from dispatch through restored outputs with the same instrumentation as the matched hybrid arms. Charge their sum plus the time to compute the decision. Exclude generation, compilation, audit, checkpoint I/O and common warmup. One policy would serve **528 requests** per fit (44 batches × 12 rounds). Add exactly 1/528 of this price to each measured Calibrated median and separately to CalRepeat. No sharing with competing policies or repeats to dilute the charge. Report raw and charged results, full expense and how many calls per calibration would recover it against Direct256 if raw savings are positive.

A pair fixes session, small batch and fit. Use equal pair weights, median of twelve calls per arm, and exact integer comparisons using twice the median in nanoseconds times 528, plus twice the fit price when charged. Savings are one minus the ratio of mean times. A batch win compares means over eight fits on the same layouts. Repeats are separate calls on the same inputs. No substitution or pooling to pass.

## Decisions

1. **Primary natural sweep.** After charging, Calibrated must beat both Flex8 and FixedAxes on mean time in each session and come within 10% of the faster original control on every natural pair. Require all 192, using the inclusive 10a ≤ 11b. Score Direct256 the same way. Show all misses and repeat behavior. Score crossover, transfer and controlled boundary separately.
2. **Does calibration predict the winner?** Score only the disputed range, first on the controlled L = 640 batches and separately on the crossover sweep. Compare the chosen quota with the faster of Fixed128 and FixedAxes per fit and batch. Require strictly more correct picks than the better constant prediction in each session. Repeat independently against Fixed128Repeat and FixedRepeat. Ties give no credit. Require both comparisons in both sessions. Report the choice distribution and any constant behavior.
3. **Does it pay?** On the same two subsets separately, require lower charged mean and a strict majority of batch wins over Direct256, plus both conditions for CalRepeat against DirectRepeat. Require both sessions. Show all four controlled L = 640 batches by Q, the neighbors and both ordinary S512 batches. Report unchanged inputs separately. Empty subsets fail. A narrower result cannot change the primary decision.

## Data and order

Use two fresh processes on the M4 Pro. Exclude all 992,896 previous layouts up to rotations and reflections ignoring endpoints. Live setup can use the verified D3.5 study archive with SHA-256 `f662576ee208198f4075887adf26a57a9cad87a0ca7291f7011f4f75819ec61e`. Replay regenerates from seeds. Use bases 210000 and 211000. Within each panel group use offsets 0–3 for islands, rooms, slaloms and forks and offset 4 for PCG64 shuffling.

Generate the shared 128 large grids (32 per family) and 44 test slots with the exact [D3.5 composition and conditioning](../d35/protocol.md#inputs), adding ten times the slot index to the base. Then for each fit index i = 0…7 in ascending seed order generate a separate 128 large at base + 500 + 20i and 2,048 small at base + 510 + 20i. The small calibration composition is 64 islands, 64 rooms, 512 slaloms and 1,408 forks without conditioning. No overlap with test or other calibration layouts. Expect 107,648 fresh grids per process, 1,208,192 cumulatively.

Use eight frozen D2.2 fits 110201–110208, full squaring, stay gate, temperature 0.24. Use D3.5 fit and batch order, reversed in session two, rotating slots left seven per fit. Arms in order are CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, Direct256, DirectRepeat, Fixed128, Fixed128Repeat, Calibrated, CalRepeat. For twelve rounds shift 0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6 by zero-based block plus round modulo twelve. Reverse rows and columns in session two. Every arm appears in every position once and each directed predecessor occurs once per block.

## Timing integrity

Use D3.5 warmup, load gate (three readings ≤32 spaced five seconds apart, up to 90 seconds), caller clock and hybrid timestamps. Charge scoring, selection, transfers, solving, synchronization, restoration and timing instrumentation. CPU finish includes Python scheduling, and Metal host return includes preparation and synchronization. Verify earliest tick 2d + 1, exact masks, work by device and maze, zero extra probes and no timeouts. Checkpoint each fit calibration and each block including failures. No filtering, replacements or timing retries.

Use a temporary idle-sleep assertion during each process. Record elapsed wall and monotonic time from immediately before the first fit calibration through every completed block. Flag any interval over 60 seconds wall time or any absolute wall/monotonic discrepancy over five seconds, including the interval from start. Flag a session if any such interval occurs, if the load gate expires without settling, or if more than 10% of block-start loads exceed 32. Retain all results and report arithmetic decisions, but require **both sessions unflagged** to claim replication or a breakthrough.
