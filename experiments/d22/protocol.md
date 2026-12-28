# D2.2 · Transfer and performance protocol

[Motivation](plan.md) · [Parent results](../d21/README.md)

## Freeze and panels

Use the eight D2.1 paired fits (110201–110208) and their D1.9 refit routes, plus the D2.0 window gates on those routes. No learning, reselection or temperature tuning. Publish the protocol and scorer before generating scored panels. Development checks may use prior examples or separate synthetic grids.

Generate 640 fresh mazes. Use 128 per family at side 33 and 32 per family at side 65. These differ in size from all D2.0 and D2.1 training and test squares. Reject disconnected endpoint pairs and repeated layouts under the eight square symmetries. Use seeds 122201–122208 in ascending size and the following family order.

- **Islands.** Rectangular obstacles in an open field.
- **Rooms.** A grid of rooms joined by multiple random doors.
- **Slalom.** Alternating gaps in vertical baffles force a long detour.
- **Forks.** Chains of equal-length upper and lower paths that rejoin.

Use the reference north, south, west, east breadth-first path. Independently check by following decreasing goal distances. Do not supply paths, distances, arrival times or a precomputed symbol field to the online solver.

## Comparisons

Use the D2.1 full-sharpening learned stay rule at temperature 0.24 as the primary treatment. Compare with the native D2.0 linear stay rule at 0.08 (primary baseline) and D2.1 linear stay at 0.24 (temperature control). Separately test the D2.1 85% sharpening mixture with its directional JVP, learned stay, lookahead, residual-only and matched Gaussian gates, all at 0.24. Use the paired five-weight gates, two-tick history, peak mass > 0.5, strict positive logit and 2 × grid area + 1 timeout. Keep the synchronous three-symbol wave, advancing from the old field once per nonterminal tick. No threshold pruning. Count an extra product or forward on every post-initial tick for JVP or lookahead. Report wall time and actual sparse column counts.

Run the original double-precision CPU code and an independent Apple Metal float32 implementation. Use on-device Gaussian noise with the fitted mean and population scale for the random control, with a separate deterministic stream from the CPU. Fix the stream per fit and size across timing repetitions. Check output masks and halt ticks against the CPU, including failures. Check numerical mass drift and compare intermediate probe features on small development cases. The original exact-arithmetic argument does not certify the GPU implementation.

Warm up pipelines before scoring. Group each size into one batch per method per fit. Use one untimed warmup per size and method and three timed passes in cyclic order rotated by fit, size and pass. Keep input order fixed between methods. Use synchronous caller wall time including input staging, GPU submission, completion and reading back the full mask and stop ticks. Also report GPU command-buffer time. Exclude compilation, persistent allocation, reference labels, data generation and grading. Charge transition-table preparation on the caller clock. Keep the CPU and GPU calls sequential. Sum per-size medians per fit, then report mean and sample standard deviation across fits. Save all trials.

## Decisions

1. **Transfer** requires the primary GPU arm to return the exact mask at tick 2d + 1 for distance d on every new case, for all eight fits. Report each family and any CPU disagreement.
2. **GPU speedup from sharpening** requires transfer and ≥10% lower total GPU caller time than the original cool linear GPU rule in each paired fit, with no loss in correct on-time cases. Report the same-temperature comparison separately and disclose any failed baselines.
3. **Acceleration over CPU** requires transfer and ≥10% lower GPU caller time than the same primary CPU method in all eight fits.
4. **Distinct Jacobian benefit** requires perfect timely mixed JVP transfer and ≥10 percentage points more timely cases than each matched residual and Gaussian control in each fit. Additionally require either a ≥10 point advantage over both mixed lookahead and learned stay or ≥10% less GPU caller time than every equally timely one of those two, with at least one tie.

These are locked decisions for this device, batch size and sparse implementation. Any later implementation change after scoring is a separate exploratory test. Preserve all failures and report any changes of scope.
