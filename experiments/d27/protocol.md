# D2.7 · Registered comparison of GPU assignments

[Question](plan.md) · [D2.6 evidence](../d26/README.md)

## Design

Run two separate processes on the M4 Pro. Each uses eight frozen D2.2 fits (110201–110208, full squaring, stay gate, temperature 0.24) and six randomized mixtures. Do not train or adapt. Use the D2.1 native CPU engine and packed D2.2 Metal solver. Only the input tokens, parameters and predeclared random seed enter dispatch. No labels, family names, distances, prior measurements or extra probes.

Each request has 2,048 small (33×33) and 128 large (65×65) mazes. Generate a new small set for every mixture and session. Use 0, 256, 512, 1,024, 1,536 or 2,048 rooms. Divide the remaining slots as evenly as possible among islands, slalom and forks, giving any remainder to the earlier families. Use 32 large mazes of each family, shuffled once per session and held constant within it. Exclude all 27,264 D2.2–D2.6 layouts and every earlier D2.7 layout up to rotations and reflections, ignoring endpoints. This gives 24,832 new layouts. Use D2.2 generation and independent canonical path checks.

For session index s = 0, 1, start at 127000 + 1000s. Generate the large set first (slot 0), then the six small sets in the order above (slots 1–6). In slot j add 10j, then 0–3 for family seeds in D2.2 order and 4 for the input permutation. Use NumPy PCG64. For the random GPU draw add 500 + 10j + the zero-based fit index to the session start. Regenerate that same draw in every timed repetition of a pair. Random8 and Sort8 use the same draw.

## Strategies

CPU8, Queue8 and Metal run on one device each, as in D2.6. In each hybrid, eight workers take the large mazes first in tiles of 16, then 1,536 small mazes in tiles of 64 in input order. Metal takes 512 small mazes. All return masks and ticks in original order. The five hybrids differ only in assignment and associated copying.

| Strategy | GPU assignment in processing order |
|---|---|
| Tail8 | Last 512 in input order, using slices |
| Random8 | First 512 of a fresh seeded permutation, in draw order |
| Dense8 | Last 512 after stable ascending sort by nonzero count, as in D2.6 |
| Sort8 | Random8's 512, stably sorted by nonzero count |
| Span8 | First 512 after stable ascending sort by number of apparently blocked lines |

Span8 is a second, predeclared hypothesis. Long straight walls can force detours. Inspect rows and columns 4 through 28 inclusive, counting a line as blocked when all four tokens at offsets 4, 12, 20 and 28 are zero (zero-based). Prefer fewer blocked lines. This is a cheap input heuristic, without path search. Sort8 isolates GPU ordering from membership. At 100% rooms Dense8 and Tail8 should agree exactly in membership and order. That cell is a negative control for any selection advantage.

## Timing and integrity

Use one persistent pool and Metal contexts per session. Warm every strategy once on the D2.4 calibration request and first fit. Apply D2.5's bounded load check, seeking three readings at or below 32 five seconds apart with a 90 s maximum wait. Retain everything regardless of load. Report the median one-minute load at block start for each session. No performance retries.

Use fit order ascending then descending. Start the first session with room counts 512, 0, 1536, 256, 2048, 1024 and the second in reverse. Rotate left one slot per successive fit. Each block is one fit and one mixture. Use eight balanced rounds per block with policy order CPU8, Metal, Queue8, Tail8, Random8, Dense8, Sort8, Span8. Shift indices 0,1,7,2,6,3,5,4 by the round and block numbers modulo eight. Reverse rounds and columns in session two. Every strategy gets each position and follows each other strategy once within rounds.

Time the whole synchronous call, including assignment, gathering, copies, transfers, waits and reassembly. Record selection time inside that call for hybrids, before gathering. It can overlap large CPU jobs. Record GPU command duration separately. Exclude setup, generation, warmup and grading. After every call check canonical masks, earliest ticks (2d + 1), no timeout, zero extra columns and repeated stability. Verify actual GPU indices against an independent calculation and per-grid work against CPU and Metal controls. Keep all eight integer nanosecond measurements, block checkpoints and any failures. Freeze the scorer before generating test layouts.

## Decisions

Use medians of eight caller times per strategy and block, retaining half-nanoseconds. For a win require strictly less time. For the 10% test require ten times candidate time at most nine times comparator time. Choose the faster comparator separately in each block. Report passes, wins, mean and sample SD across fits, and savings as one minus the ratio of means. Report each session separately as well as pooled counts. Repeated measurements of shared inputs and models are paired observations, not independent datasets.

1. **Primary selection test.** Dense8 must save at least 10% against the faster of Random8 and Tail8 in every nonuniform block (80/80). Report individual comparisons too. Show the 16 all-room negative controls separately.
2. **Sharing test.** Compare Dense8, Tail8, Random8, Sort8 and Span8 separately against the faster of CPU8 and Queue8 over all 96 blocks. Require the same margin on every block for a robust speedup. Report which policy is fastest with no margin.
3. **Mechanism.** Compare Sort8 to Random8 to isolate order, Span8 to the faster of Random8 and Tail8, and Span8 to Dense8. Report selection and GPU timings, assigned family counts and how often the all-room control clears the margin. Keep these comparisons secondary even if they win. No Jacobian claim follows from this scheduling test.
