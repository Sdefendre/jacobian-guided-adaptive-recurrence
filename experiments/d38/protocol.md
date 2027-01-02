# D3.8 · Registered 128-maze minimum

[Question](plan.md) · [D3.7 findings](../d37/README.md) · [Inherited queue and inputs](../d35/protocol.md)

## One change

Q and L count small mazes scoring at most 5 and 15 respectively under the D2.8 scan. Floor128 takes Direct256 and raises a 64-maze allocation to 128 **only at 64 ≤ Q < 128 and 640 ≤ L < 768**. At Q = 128 the two rules agree. No calibration calls, added probes, model changes, label access or history. The hypothesis is that one more 64-maze tile on Metal reduces time waiting on CPU workers here.

Keep the D3.5 dispatch. Flex8 sends Q rounded down to a multiple of 64, capped at 512. Direct256 does the same except that it sends 256 for 0 < Q < 256 and L ≥ 768. At Q = 0 send zero below L = 896, then 192 below 1,024 and 256 thereafter. Fixed64 and FixedAxes always send 64 and 256. Use stable score selection and the Axes ordering of selected ties on all these hybrids except Flex8. Eight CPU workers start the 128 large mazes before scanning. Queue remaining small mazes in score bands 6–15, 0–5 and above 15. Freeze the eight D2.2 fits 110201–110208, full squaring, stay gate and temperature 0.24.

## Decisions

A pair fixes process, fit and batch. Use the median of twelve caller times, computing with twice that median in integer nanoseconds. Weight pairs equally. A batch win means strictly lower mean across its eight fits. Savings are one minus the ratio of means. Measure repeats independently in the same block. Never replace originals. Require both processes separately and both clean for any confirmed result.

1. **Primary.** Floor128 must beat both Flex8 and FixedAxes on mean natural time in each process. On all 192 natural pairs, require 10a ≤ 11b where a is Floor128 time and b is the faster original control. Score Direct256 identically. Report repeats against their matched controls, every miss and other cohorts separately. No secondary result can change this decision.
2. **Controlled effect.** On the eight Q = 127, L = 640 batches per process, require a lower mean and at least five batch wins against each of Direct256 and Fixed64. To claim 128 beats both fixed alternatives require the same against FixedAxes as well. Require the corresponding repeats to pass each comparison too. At Q = 128, L = 640 report the same contrasts as a check on identical routing with Direct256. Report adjacent L = 639 and 641 separately. The shared large batch and repeated fits do not supply extra independent small batches.
3. **Unconditioned effect.** Pool the natural and crossover batches where the quota changes within each process. Require a lower mean and strict majority of batch wins against Direct256, also for repeats. Empty subsets fail. Show the unchanged subset and transfer separately.

Report repeat spreads above 10% for each repeated rule (10 × larger > 11 × smaller), matching CPU and GPU orders against the faster control on misses, recurring misses, finish times and the fraction of calls in which the last CPU worker returns later than Metal. These are diagnostics. Both finish timestamps are host observations and include scheduling.

## Inputs and timing

Two fresh processes on the Apple M4 Pro. Exclude all 1,423,488 earlier layouts under reflection and rotation, ignoring endpoints. Live generation may read the D3.7 archive with SHA-256 `0db0e1173523ccf43cb21b382693620c14d425653bd96daeefdfb13751dfb22e`. Full replay regenerates from seeds. Use bases 230000 and 231000 with [D3.5 generation and conditioning](../d35/protocol.md#inputs). Slot zero has 128 shared 65×65 layouts. Slots 1–36 retain the 12 natural, 16 crossover and eight transfer mixtures. Slots 37–56 use Q = 127 then 128 with S = 511, eight independent S = 512 batches a–h, then S = 513 for each. L = S + 128. Each small batch has 2,048 fresh 33×33 mazes. Verify counts before timing. Add 114,816 layouts per process, reaching 1,653,120.

Start with fit 110206 and continue cyclically. Use slots 1 + ((8 + 13i) mod 56) for i = 0…55. Reverse both lists in session two. Then rotate the slot list left by seven per fit position. Use CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, Direct256, DirectRepeat, Fixed64, Fixed64Repeat, Floor128 and FloorRepeat in index order. For twelve rounds shift 0, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6 by zero-based block plus round modulo twelve. Reverse rows and columns in session two. Each arm occupies each position and follows each other arm once within rounds per block. Expect 448 blocks and 64,512 calls per process.

Time caller entry through selection, transfers, solving, synchronization and output restoration. Exclude compilation, generation, common warmup, validation and checkpoint I/O. Verify ordered assignments, exact masks at earliest tick 2d + 1, per-grid work, no extra probes or timeouts. Use an idle-sleep assertion during recording and check competing jobs. Warm on prior layouts. Seek three load readings ≤32 five seconds apart for up to 90 seconds. Start elapsed clocks just before the first block. Flag a process if the gate fails, more than 10% of block starts exceed 32, or any block interval from start or the previous block exceeds 60 seconds wall time or differs from monotonic time by more than five seconds. Save completed blocks and failures, with no timing retries or replacements. Report arithmetic outcomes even if flagged.
