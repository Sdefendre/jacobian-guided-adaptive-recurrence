# D3.7 · Registered live two-call test

[Plan](plan.md) · [D3.6 design](../d36/protocol.md) · [Batch compositions](../d35/protocol.md#inputs)

## What is being tested

D3.6 suggested after the fact that just two calls might be enough. Run two separate passes per frozen fit. Each starts with its own D3.6 warmup, then calibrates on the same independent batch for that fit, then completes all 44 test batches. The short pass makes exactly two calibration calls. The long pass makes six new calls. Never share calls, decisions or timings between passes. Neither pass sees test results when choosing. Both passes use the same devices, so warmup cannot guarantee a complete hardware reset. Alternate pass order and report results by order.

Each calibration pair sends 128 then 256 small mazes to Metal or vice versa. Compare the median last CPU tile finish when sending 128 with the median synchronous Metal return when sending 256. Both are host times from dispatch start. Choose 256 only if the CPU time is strictly later. For one pair the median is the single value. Freeze the choice for the complete pass.

Apply the choice only to the disputed range **0 < Q < 256 and 640 ≤ L < 768**. Q and L count small mazes with sampled wall scores at most five and 15. Elsewhere use Direct256. Switch640 is the same live code with its choice fixed at 256 and no calibration. Keep [D3.6 ordering and policies](../d36/protocol.md#hypothesis-and-frozen-rule), with eight CPU workers and the same frozen D2.2 fits 110201–110208, full squaring, stay gate, temperature 0.24 and no extra probes.

## Cost and decisions

Use the D3.6 price for each pass separately. Charge the complete two or six dispatches plus the time to compute the choice. Spread each price over 528 requests per fit (44 batches × 12 calls per arm), including every request outside the disputed range. Apply the full rate to the adaptive arm and separately to its repeat. Do not charge any controls. Exclude common warmup, compilation, input generation, checkpoint I/O and audit. Measure from caller start through selection, transfers, solving, synchronization and output restoration. A pair fixes session, fit and test batch. Use equal weights and exact integer units of twice the twelve-call median time in ns times 528 plus twice the price where applicable. Report raw and charged means, savings as one minus the ratio of mean times, and full prices. Batch wins use means over all eight fits.

1. **Primary.** In each process the charged short policy must beat both Flex8 and FixedAxes on natural mean latency and satisfy 10a ≤ 11b against the faster original control on every natural pair. Require **192/192**. Score long, Direct256 and Switch640 the same way. Report all misses, assignment matches, repeats against matched repeats, crossover, transfer and controlled boundary separately. No substitutions.
2. **Does shortening help?** On the natural sweep require lower charged mean than long and than the short pass's Direct256 in each process. Also require a lower ratio of charged adaptive mean to its own Direct256 mean than in the long pass. This checks for drift between passes. Require all three comparisons on repeats too. Separately report decisions agreeing, a first-pair reconstruction within long, and savings by which pass ran first.
3. **Is the choice useful?** Test the disputed crossover batches and the four controlled L = 640 batches separately. Within the short pass require lower charged mean **and** a strict majority of batch wins against both Direct256 and Switch640. Require originals and repeats in each process. Empty subsets fail. Report the two ordinary S512 batches, the controlled neighbors and unchanged assignments separately. Secondary tests never rescue the primary.

## Fresh data and order

Two fresh processes on the M4 Pro. Exclude all 1,208,192 prior layouts under rotation and reflection, ignoring endpoints. Live generation may use the verified D3.6 study ZIP with SHA-256 `022f022b00bded7a72b1095dbe88aae40e8f234c0623327f5382a7afa754ba12`. Full replay regenerates from seeds. Use bases 220000 and 221000 with the [D3.6 generation order and offsets](../d36/protocol.md#data-and-order). Generate 128 shared large grids and 44 × 2,048 small test grids. Each fit additionally gets its own independent 128 large and 2,048 small S512 calibration grids. The two passes share only the inputs. This adds 107,648 layouts per session and brings the total to 1,423,488.

Start with 110204, continue cyclically in ascending order and reverse that list in session two, starting with 110203. For zero-based fit position j use short first for even j and long first for odd j. The first calibration pair starts at 128 for even floor(j/2), otherwise 256. Alternate the starting quota on successive pairs within long. Each fit thus switches both pass order and first quota across sessions. Both passes at a fit use identical test order. Use the [D3.6 balanced schedule](../d36/protocol.md#data-and-order) replacing Fixed128 and its repeat in the timing slots by Switch640 and SwitchRepeat. Keep Fixed128 in calibration. Every arm appears once per position and each ordered pair of different adjacent arms once per block.

## Timing quality

Use a temporary idle-sleep assertion and check for competing jobs. Warm before the load check and again before each pass using only earlier warmup layouts. Start after three readings ≤32 spaced five seconds apart or record a failed gate after 90 seconds. Record block loads and elapsed wall and monotonic times from before the first pass warmup. Retain every checkpoint including errors. Verify exact masks at the earliest tick 2d + 1, device assignments, CPU order, per-grid work, zero extra probes and zero timeouts.

Flag the process if its load gate fails, if more than 10% of its 704 block starts exceed 32, or if any interval from start or between consecutive blocks exceeds 60 seconds wall time or differs from monotonic time by more than five seconds. Keep all measurements, with no timing retries or replacements. Report arithmetic outcomes separately. **Both sessions must be clean for any confirmed claim.**
