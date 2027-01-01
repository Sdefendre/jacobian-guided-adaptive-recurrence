# D3.5 · Registered live test

[Question](plan.md) · [D3.4 estimate](../d34/next.md) · [Prior controls and scheduling](../d34/protocol.md)

## Decisions

**Primary.** On the natural sweep, Switch640 must beat both Flex8 and FixedAxes on mean caller time in each session. For every individual comparison it must also finish within 10% of the faster original control. The requirement is 192/192. Score Direct256 identically. Apply the same test separately to the crossover, boundary and transfer sweeps. Compare with the D3.4 exploratory forecasts of 184/192 natural and 244/256 crossover. Those counts do not lower the target.

**Crossover gain.** On crossover batches where Switch640 and Direct256 choose different quotas, require a lower mean caller time and wins on a strict majority of batch means against Direct256. Require this separately for SwitchRepeat against DirectRepeat and require both comparisons in both sessions. Report coverage relative to the faster original control for all four rules. Compare the unchanged subset separately.

**Boundary robustness.** On the controlled batches at L = 640 only, apply the same lower-mean and strict-majority test against each corresponding direct call. Require both comparisons in both sessions for Q = 127 and Q = 128 separately. Each stratum has two batches, so a strict majority requires both. Show the adjacent batches, the two ordinary S512 batches and transfer separately. Empty subsets cannot pass. Neither narrower decision changes the primary one.

One comparison pairs a session, small batch and frozen fit. Compare medians of ten calls with equal weight per pair. Use doubled integer medians and inclusive 10a ≤ 11b. Savings are one minus the ratio of means. Batch means average eight fits on the same inputs. Repeats remeasure the identical rule in different positions. Never substitute them for an original. Pool only for description. Keep every failure.

## Dispatch

Use the [D3.4 queue and ordering](../d34/protocol.md#primary-test). Q and L count small mazes with a wall score at most five and 15 respectively.

- Flex8 sends Q rounded down to a multiple of 64 and capped at 512, FixedAxes sends 256.
- Direct256 and Switch640 both use Flex8 for Q ≥ 256. For Q = 0 send 256 if L ≥ 1,024, 192 if 896 ≤ L < 1,024 and zero otherwise.
- For 0 < Q < 256 send 256 at L ≥ 768 for Direct256 and at L ≥ 640 for Switch640. Otherwise use the Flex8 quota. Use Axes ties for both. No timing, family, slot or label information enters the decision.
- Select by ascending score, stable within ties. Axes moves selected score-six cases with sampled walls in both orientations first within that tie. Queue small CPU cases by bands 6–15, 0–5, then above 15. Run the 128 large cases on eight CPU workers starting before the scan.

## Inputs

Two fresh processes on the Apple M4 Pro. Start from 812,416 unique layouts through D3.4, rejecting repeats up to rotation and reflection without endpoints. Live setup may use the audited D3.4 study ZIP with SHA-256 `76134df808e2e044f60853546ab0b433dd1b4bb00aef8c5a6d5e979bb8f1d256`. Offline replay rebuilds from seeds. Use bases 200000 and 201000, with ten times the slot number added. Use offsets 0, 1, 2, 3 for islands, rooms, slaloms and forks and 4 for the PCG64 permutation.

Slot zero contains the shared large grids, 32 per family at 65×65. Each of the following slots holds 2,048 fresh 33×33 grids.

- Slots 1–36 use exactly the [D3.4 mixtures in order](../d34/protocol.md#inputs), 12 natural, 16 crossover and eight transfer. Retain the unconditioned S512 in each of the first two sweeps.
- Slots 37–44 use Q = 127 then 128, each with S = 511, 512, 512, 513 in that order. L = S + 128. Use 64 islands, 64 rooms, S slaloms and 1,920 − S forks. Apply the D3.2 conditioning only to the two low-score families. For Q = 127 the first room must score six with both orientations, all other low-family scores at most five. For Q = 128 all low-family scores must be at most five. Verify Q and L before timing. No timing-based filtering or regeneration.

Expect 90,240 new layouts per process, 992,896 cumulatively. Use the eight frozen D2.2 fits 110201–110208 with full squaring, stay gate and temperature 0.24. Verify exact masks at the earliest tick 2d + 1, per-maze work, stable ordering and no extra probes or timeouts.

## Timing

Keep the D3.4 warmup, load check and caller clock. Include scoring, transfers, allocation, solving, synchronization and output restoration. Exclude compilation, generation, setup, warmup and validation. After warmup wait for three load readings ≤32 five seconds apart, up to 90 seconds. Record load and retain all observations once started. No retries. Save each completed block or failure.

Use ascending fits and one-based slots 1 + ((8 + 13i) mod 44), i = 0…43. Reverse both in session two. Rotate slots left by seven per fit position. Use CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, Direct256, DirectRepeat, Switch640, SwitchRepeat in index order. For ten rounds shift 0, 1, 9, 2, 8, 3, 7, 4, 6, 5 by the zero-based block plus round modulo ten. Reverse rows and columns in session two. Each arm appears in every position once and every directed predecessor occurs once per block.

For every hybrid call record offsets from caller start to the final worker timestamp after its tile, the start and synchronous return of the Metal call (zero if unused), and full return. Charge instrumentation equally on all hybrid arms. Report device duration separately. The CPU timestamp includes reacquiring the Python interpreter, and Metal host time includes preparation and synchronization. Neither measures pure compute. For each natural miss show whether the two ordered assignments match, which side returned last by round, post-completion time and repeat behavior. Count absolute repeat deviations over 10%. These diagnostics cannot change a verdict.
