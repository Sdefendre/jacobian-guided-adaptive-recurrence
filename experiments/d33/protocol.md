# D3.3 · Protocol before drawing test layouts

[Question](plan.md) · [Prior findings](../d32/README.md) · [Prior timing protocol](../d32/protocol.md)

## Primary claim

**EarlyAxes** changes just the start of the intermediate GPU quota. Use the D3.2 native wall scan on each small grid. Q counts grids scoring at most five. L counts those scoring at most 15. Begin with the Flex8 quota, Q rounded down to a multiple of 64 and capped at 512. At Q < 256 send 256 for L ≥ 1,024 and 192 for 896 ≤ L < 1,024. This is StepAxes. EarlyAxes also sends 192 for **0 < Q < 256 and 768 ≤ L < 896**. At Q = 0 follow StepAxes, including its 256 cases on Half forks.

Preserve all other decisions. Send the lowest scores first, stable for ties. After selecting members, move score-six cases with sampled walls along both axes ahead of those with just one axis among their selected ties. Preserve order within groups. Queue remaining CPU cases in score bands 6–15, then 0–5, then above 15, preserving input order within bands. Neither rule uses labels, mixture, fit, reference work, or observed time.

Require a lower mean caller time than Flex8 and FixedAxes separately **in each session** and at most 10% overhead against the faster of those controls **on every pair** in the natural sweep (192/192). Score StepAxes independently. Apply the same criteria separately to the supplemental sweep and transfer. No pooling to pass a test. List every breach for each rule.

## Two narrower questions

1. **Earlier allocation.** On the extra batches in the changed interval, require lower mean caller time than StepAxes and at least as many pairs inside the original limit in each session. Report every supplemental mixture, including neighboring unchanged batches. Report wins by fit and by independent small batch. Compare S704 and Half forks separately in the original sweeps.
2. **Ordering at 256.** Compare FixedAxes vs Fixed256, then FixedRepeat vs StableRepeat. Each repeat is an independent call to the corresponding implementation. Verify the same GPU members, CPU order and per-case work. Use changes in ordered GPU indices to split the natural sweep, with the full sweep always visible. For a narrow replication require at least one changed batch per session, ≥10% lower mean device time and lower mean caller time in **both** comparisons in **each** session on the changed batches. Also report every batch, the unchanged subset and both other cohorts. Compare the repeated controls against their originals to show variation. Repeats are not new layouts.

Neither result can substitute for the primary test. These are performance measurements with frozen weights on one M4 Pro.

## Inputs

Run two new processes using bases 180000 and 181000. Exclude all 533,376 distinct prior layouts including both D3.2 follow-ups. Exclude earlier new grids up to rotation and reflection ignoring endpoints. Use the D2.7 shuffled generator at base + 10 × slot. Use offsets 0–3 for islands, rooms, slaloms and forks and offset 4 for PCG64 shuffling. Slot zero is 128 shared 65×65 grids, 32 per family per process. Each other slot is an independent shuffled batch of 2,048 grids of size 33×33. No filtering on scores, order changes or labels.

- Slots 1–12 use the D3.2 natural sweep in order, S = 128, 512, 704, 768, 831, 832, 864, 895, 896, 897, 960, 1792. Use 64 islands, 64 rooms, S slaloms and 1,920 − S forks.
- Slots 13–24 use the same formula with S = 639, 640, 672, 704, 736, 767, 768, 639, 640, 704, 767, 768. S639 and S768 bracket the changed range. Use the actual quota change to classify the effect.
- Slots 25–32 use the [D3.2 transfer counts](../d32/protocol.md#inputs) for Pure slalom, Half forks, Low 64, Low 192, Edge 255, Edge 256, Islands 448 and Balanced in order.

This adds 65,664 layouts per process for a cumulative 664,704. Live generation can load the verified D3.2 study ZIP, SHA-256 `3fe85f8061f98aeec2606fc98f83bcc2f5184c1ba5529dfcd7f67869ab7508d3`. Offline replay regenerates the layouts from seed.

## Measuring and scoring

Use pinned D2.2 fits 110201–110208 with full squaring, temperature 0.24, stay gate and no Jacobian probes. Follow the [D3.2 caller clock, warmup and load check](../d32/protocol.md#live-recording). Start CPU work on large cases before scanning, use eight CPU workers and persistent Metal contexts. Include scanning, ranking, allocation, transfers, solving, waiting and restoring order. Exclude compilation, initialization, warmup, input generation and validation. Require canonical masks at the earliest tick 2d + 1 for distance d, zero timeouts or extra probes, stable per-maze work and independent CPU and GPU assignment checks. Keep checkpoints including failures. Never retry performance observations.

Use ascending fits and one-based slot order 1 + ((8 + 13i) mod 32) for i = 0…31. Reverse both for session two. Rotate slots left seven places per fit position. Use ten policies in index order CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, Fixed256, StableRepeat, StepAxes, EarlyAxes. For ten rounds shift indices 0, 1, 9, 2, 8, 3, 7, 4, 6, 5 by zero-based block plus round modulo ten. Reverse rows and columns in the second session. This balances position and within-round predecessor.

A pair fixes session, batch and fit. Use the median of ten calls per policy and equal weight per pair. Compare doubled integer medians for strict wins and the inclusive limit 10a ≤ 11b. Savings are one minus the ratio of means. Report caller and device times separately. Count repeated control deviations beyond ±10% and show how many original breaches also exceed the faster repeat. The first measured controls determine the original decision. Report load for context and retain all measurements.
