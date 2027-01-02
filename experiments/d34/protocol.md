# D3.4 · Protocol frozen before generating test mazes

[Question](plan.md) · [D3.3 prediction](../d33/next.md) · [Previous results](../d33/README.md)

## Primary test

**Direct256** is the live implementation of the D3.3 estimate. In each session it must beat both Flex8 and FixedAxes separately on mean caller time and stay at most 10% slower than the faster original control on **every natural comparison**. The main sweep requires 192/192 in total. Report the prior 184/192 estimate alongside the observed coverage. It is not the pass threshold. Also score EarlyAxes and LowJump independently. Apply the same criteria separately to the additional sweep and transfer. No pooling to pass a test. List every miss with session, mixture, model fit, quotas, faster control and timings.

The D3.2 native scan counts sampled rows and columns whose four sampled cells are all walls. Q is the number of small cases scoring at most five, L the number scoring at most 15. Flex8 sends Q rounded down to a multiple of 64, capped at 512. FixedAxes sends 256. For the adaptive policies use these rules.

| Condition | EarlyAxes | Direct256 | LowJump |
| --- | --- | --- | --- |
| Q ≥ 256 | Flex8 | Flex8 | Flex8 |
| Q = 0 | 256 for L ≥ 1,024, 192 for 896–1,023, otherwise zero | Same | Same |
| 0 < Q < 256 | 256 for L ≥ 1,024, 192 for 768–1,023, otherwise Flex8 | 256 for L ≥ 768, otherwise Flex8 | 256 for L ≥ 512, otherwise Flex8 |

Each policy selects the lowest scores, stable for ties. Only after selecting members, move score-six cases with sampled walls in both orientations ahead of the other selected score-six cases. Preserve both subgroups' internal order. Queue remaining small CPU cases by score band 6–15, 0–5, then above 15, stable within bands. Routing cannot use batch identity, labels, fitted model, timing or reference work. The two controls and Direct256 each get a separate identical-implementation repeat. CPU8 and Metal provide single-device controls.

## Two narrower questions

1. **Live 256 vs 192.** Where the Direct256 quota differs from EarlyAxes, require both Direct256 and DirectRepeat to take less mean caller time than EarlyAxes and win a strict majority of independent small-batch means. Require this in both sessions, scoring natural and additional mixtures separately. Also report how many cases stay within 10% of EarlyAxes and whether any exceed it, as in the D3.3 prediction. Compare unchanged calls separately.
2. **Switching at L = 512.** On the additional batches where LowJump differs from Direct256, require lower mean caller time and a strict majority of batch means against both Direct256 and DirectRepeat in each session. Show every mixture and report whether performance varies around either cutoff. Include S128 and S512 on the natural sweep as sparse and intermediate checks.

An empty changed subset cannot pass. Neither narrow result alters the primary decision. Report the fraction of original misses also over the faster control repeat, how often DirectRepeat misses on the same pairs, and counts of absolute repeat deviations over 10%. Never substitute the repeats for originals.

## Inputs

Use two fresh processes. Start from the [D3.3](../d33/protocol.md) cumulative exclusions of 664,704 layouts. Reject all earlier or already included layouts up to rotation and reflection ignoring endpoints. Live setup may use the audited D3.3 study ZIP with SHA-256 `859e165260a8b176368d6053e7ecfb559bedcd6b292c62919f36b6de6423a2fa`. Offline verification rebuilds from seed. Use bases 190000 and 191000 with D2.7 shuffling, ten times slot number added to the base, offsets 0–3 for islands, rooms, slaloms and forks and offset 4 for PCG64 shuffling. No filtering on order, scores, labels or times.

Each request includes 128 shared 65×65 grids, 32 per family from slot zero in each session, and one independently shuffled batch of 2,048 grids of size 33×33. The first two groups use 64 islands, 64 rooms, S slaloms and 1,920 − S forks.

- Slots 1–12 keep the natural sweep. S = 128, 512, 704, 768, 831, 832, 864, 895, 896, 897, 960, 1792.
- Slots 13–28 add a crossover sweep. S = 160, 192, 256, 320, 383, 384, 416, 448, 512, 576, 639, 640, 672, 704, 736, 767. Slots that share S with the main sweep use new layouts.
- Slots 29–36 use the [D3.2 transfer counts](../d32/protocol.md#inputs) in order for Pure slalom, Half forks, Low 64, Low 192, Edge 255, Edge 256, Islands 448 and Balanced.

Expect 73,856 new layouts per process, 812,416 cumulatively. The eight fits share layouts within each batch.

## Live timing and checks

Use the D3.3 clock on the M4 Pro and the same eight pinned D2.2 fits (110201–110208, full squaring, temperature 0.24, stay gate, zero Jacobian probes). Start large-grid jobs on eight persistent CPU workers before scanning. Include scoring, ranking, allocation, transfers, solving, synchronization and restoration to input order. Exclude compilation, setup, generation, warmup and validation. Warm all ten policies on D2.4 calibration and repeated calibration slaloms. Use the D2.5 starting load check of three readings ≤32 spaced five seconds apart with a 90-second wait limit. Report block-start loads. No post-hoc filtering or timing retries. Keep failures and all checkpoints.

Use ascending fits and one-based slots 1 + ((8 + 13i) mod 36) for i = 0…35. Reverse both for session two. Rotate the slots left seven places per fit position. Policy order is CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, EarlyAxes, Direct256, DirectRepeat, LowJump. For ten rounds shift the indices 0, 1, 9, 2, 8, 3, 7, 4, 6, 5 by zero-based block plus round modulo ten. Reverse rows and columns for session two. This balances within-round predecessors and position.

A pair fixes session, small batch and model fit. Weight each pair equally. Use medians of ten calls, comparing doubled integer medians for strict wins and the inclusive limit 10a ≤ 11b. Report savings as one minus the ratio of mean times, with GPU duration separate. Verify exact masks at the earliest tick 2d + 1 for distance d, no extra probes or timeouts, stable per-maze work and independent CPU and GPU assignments.
