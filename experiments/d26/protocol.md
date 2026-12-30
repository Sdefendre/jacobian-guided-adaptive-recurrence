# D2.6 · Eight-worker CPU and Metal protocol

[Question](plan.md) · [D2.5](../d25/README.md) · [Development diagnostic](pilot.json)

## Why this split

The separate D2.4 calibration set supplied the only development timings for choosing a new assignment. A [pilot](../../code/scripts/d26/pilot.py) measured 512 small mazes per family and a balanced 512-case batch with fit 110201. It alternated CPU and Metal order, discarding one warmup pair per batch, then kept all five measurements per device. Sequential CPU / GPU caller medians in milliseconds were 12.63 / 7.51 (islands), 13.38 / 9.08 (rooms), 22.16 / 12.67 (slalom), 3.85 / 3.75 (forks) and 14.80 / 14.57 (mixed). These are diagnostics on known data with one CPU worker.

The densest group had similar open-cell counts and took less GPU time than the mixed batch. A quarter of the small mazes may occupy the GPU for roughly the time eight workers need for the remaining work. Use this single choice for both sizes. No timing feedback, labels, family names, paths, deadlines or distances may guide dispatch. Test a fixed quarter separately because the benefit may come from sending less work to Metal.

## Jobs and comparators

Use the eight original D2.2 route and gate pairs (110201–110208), full squaring, temperature 0.24, stay gate, no probes or new training. Keep the D2.1 CPU engine and D2.2 packed Metal code and precision. Only increase buffer capacity for larger batches. A request returns ordered, complete masks and stopping ticks on both sides. Exactly one solve per maze. Time the full synchronous call, including all inspection, allocation of outputs, copies, transfers, slicing, submissions, waits, joins and reordering. Exclude compilation, persistent pools and device buffers, data generation, warmup and grading.

| Strategy in timing order | GPU work | CPU work |
|---|---|---|
| CPU8 | None | D2.5 CPU8, eight contiguous shards per size |
| Metal | Both batches | None |
| Forward8 | Small grids | All large grids across eight workers |
| Half8 | Second half of large grids | All small and first half of large grids across eight workers |
| Share8 | Second half of small grids | All large and first half of small grids across eight workers |
| Queue8 | None | Shared queue with eight workers |
| Tail8 | Last quarter of small grids | Same queue for remaining work |
| Dense8 | Densest quarter of small grids | Same queue for remaining work |

For Dense8, count nonzero tokens per small maze. Stable sort by increasing count and send the last quarter in sorted order. Break ties by original index. Preserve input order among remaining CPU cases. Use CPU tiles of 16 large or 64 small, submitted large first, on the same persistent pool. Return the original order. Queue8 and Tail8 avoid unnecessary sorting. Keep the previous assignments on both sizes, scaling the equal halves and shards proportionally.

## Cases and timing

Freeze the scorer before generating new layouts. Each of two separate processes runs six batches. Replay D and E from D2.5 and concatenate D then E by side for a double batch DE. Generate fresh F and G in session 1, H and I in session 2, and concatenate FG or HI as appropriate. Base batches have 2,048 small (side 33) and 128 large (side 65) grids. Double batches have 4,096 and 256. Use starting seeds 126101, 126201, 126301 and 126401 in order. Each set uses eight consecutive panel seeds, side then family, and D2.5's balanced interleaving. Exclude all 18,560 D2.2–D2.5 layouts and every earlier new set up to square symmetry, ignoring endpoints. The double batches reuse all base layouts.

Use the D2.5 load rule before scoring, waiting up to 90 s for three one-minute load readings at or below 32, five seconds apart. Report whether both medians across block starts are at most 32. Retain every observation regardless of load. No deliberate competition. Use a fresh engine and warm each arm once per size on the D2.4 calibration data with the first fit, repeating the small array for the double batch. Record the build, seeds, full timing order, all elapsed and GPU command times, device counts, assignment checks, drift, ticks and work. Validate masks and earliest ticks against independent reference targets after every timed call. Check repeated outputs for stability. Save completed blocks and preserve partial failures before raising. No performance retries.

Session 1 starts with D, F, E, G, DE, FG. Session 2 starts with HI, DE, I, E, H, D. Rotate batches by fit position. Reverse fit order in session 2. Within each block (fit and batch), time eight rounds using a balanced Latin square starting at 0,1,7,2,6,3,5,4 with cyclic shifts. Rotate the starting row by block, reversing rounds and columns in session 2. Every strategy appears in each position and follows each other strategy once within rounds.

## Decisions

Every prediction must match the canonical mask and earliest tick 2d + 1 without a timeout or additional probe columns. Use unrounded medians of eight calls for each fit, batch and strategy. Compare each pair at a 10% margin using integer times. Report means and sample standard deviations across fits for each batch and session, savings as one minus the ratio of means, and pass counts. A repeated layout or fit does not constitute an independent sample.

1. **Primary** at 2,048 + 128. Dense8 must save at least 10% against the faster of CPU8 and Queue8 separately for every fit, batch and session (64/64, equally divided between repeated and fresh inputs). Report comparisons against each CPU implementation too.
2. **Stronger test** at the same size. Require the same margin against the fastest of all seven other strategies. Compare directly against Tail8 to isolate selection and against Share8 to measure the change from D2.5.
3. **Scale** at 4,096 + 256. Apply the same tests across 32 pairs, including both repeated and fresh double batches. Report this independently of the primary result.
4. **Controls and stability.** Apply the CPU comparison to Tail8 separately, compare Queue8 with CPU8, and report which arm wins each pair without a margin. Quantify within-layout changes for D, E and DE between sessions. Do not substitute a post hoc winner for Dense8 or infer a Jacobian benefit from scheduling.
