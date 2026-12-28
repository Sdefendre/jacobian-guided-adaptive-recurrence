# D3.2 · Test plan before drawing inputs

[Question](plan.md) · [D3.1 findings](../d31/README.md) · [Tie-breaker](../d31/follow-up.md)

## Strategies

**StepAxes** is primary. Each request contains 2,048 shuffled 33×33 mazes and 128 shuffled 65×65 mazes. The D2.8 native scan counts sampled lines with four blocked cells, in both orientations using lines 4–28 at offsets 4, 12, 20, 28. Q counts small grids scoring ≤5 and L counts those scoring ≤15. Send the lowest scores first, stable for ties. The default Flex quota is min(512, 64 × floor(Q/64)). When Q < 256, send 256 for L ≥ 1,024 and 192 for 896 ≤ L < 1,024. Otherwise use Flex.

Use D3.1 Axes only **after** selecting GPU members. Among selected cases scoring six, put cases with blocked samples in both orientations first. Preserve order within both subgroups. All hybrids queue the remaining small CPU cases with scores 6–15 first, 0–5 next and higher scores last, stable within each band, even at zero GPU quota. The caller restores input order. No labels, device timings, batch identities, distances or work estimates from solved grids enter routing.

- Flex8 always uses Flex. All selected scores are ≤5. FixedAxes always sends 256 with Axes. These are the two matched controls. FlexRepeat and FixedRepeat are fresh calls to the same implementations at separate positions. Use only the originals for primary scoring.
- Step8 is the identical adaptive rule without Axes. Fixed256 is FixedAxes without Axes. Score Step8 against matched controls too. Compare StepAxes directly with Step8 and FixedAxes with Fixed256. Check equal memberships, CPU permutations and work for these pairs.
- **Guard8** is a separate secondary candidate. Keep StepAxes except for two disjoint changes. If Q = 0 and L ≤ 1,024, send zero cases. If 0 < Q < 256 and 768 ≤ L < 896, send 192. D3.1 had six transfer misses on Half forks and a main miss at S704. Test whether avoiding GPU work in the former and moving the intermediate step earlier in the latter helps. Never substitute it for the primary.
- CPU8 and Metal solve both sizes on one device, providing time and per-grid work references.

## Criteria

1. Require a lower mean caller time than **both** Flex8 and FixedAxes separately in each natural session. Require at most 10% overhead relative to the faster original on **every** pair, 192/192 total. Apply the same test independently to Guard8 and Step8. Score the 64 boundary and 128 transfer comparisons in separate cohorts. No pooling to pass a test. List all misses with batch, fit, session, winner and GPU quotas.
2. A pair fixes session, batch and fit. Time ten full calls per policy, take the median and weight all pairs equally. Use doubled integer nanoseconds for strict wins, ≥10% saved (10a ≤ 9b) and within (10a ≤ 11b). Savings equal one minus the ratio of means. Report mean times, wins, saves, within counts and maximum overhead against each control, per-pair faster control, faster repeat and single-device references.
3. Isolate the two effects. Compare StepAxes with FixedAxes, Step8 with Fixed256, StepAxes with Step8, and FixedAxes with Fixed256. Report caller and device time, wins and number of independent batches by whether the ordered GPU indices actually change. Report Q = 127 and 128 separately on the boundary and separate the 192 and 256 quotas. Natural frequency governs the headline. Fits within a batch share layouts.
4. For each repeat vs its original, report mean change, median and maximum absolute percentage difference, counts beyond ±10% and control winner changes. Never adjust the limit based on these diagnostics. Compare Guard8 on Half forks and the other altered quotas separately. No performance retries, exceptions or retrospective changes to cutoffs.

## Inputs

Every main batch holds 64 islands and 64 rooms, with S slaloms and remaining forks. Draw once per slot without filtering in main and transfer. At the boundary, S895 and S896 straddle L = 1,024. Cross each with Q = 127 and Q = 128. Use independent layouts. Draw 64 islands with scores ≤5. For Q = 127 require one room with a score of six and both orientations represented, followed by 63 rooms with scores ≤5. For Q = 128 require all rooms to score ≤5. Use the usual random layout stream, rejecting before inclusion when the condition fails. Use unfiltered slaloms and forks. Shuffle the entire batch, never filter on whether Axes moves anything. Check Q and L before timing.

| Group | Slot | Batch | Islands | Rooms | Slalom | Forks |
|---|---:|---|---:|---:|---:|---:|
| Main | 1 | S128 | 64 | 64 | 128 | 1792 |
| Main | 2 | S512 | 64 | 64 | 512 | 1408 |
| Main | 3 | S704 | 64 | 64 | 704 | 1216 |
| Main | 4 | S768 | 64 | 64 | 768 | 1152 |
| Main | 5 | S831 | 64 | 64 | 831 | 1089 |
| Main | 6 | S832 | 64 | 64 | 832 | 1088 |
| Main | 7 | S864 | 64 | 64 | 864 | 1056 |
| Main | 8 | S895 | 64 | 64 | 895 | 1025 |
| Main | 9 | S896 | 64 | 64 | 896 | 1024 |
| Main | 10 | S897 | 64 | 64 | 897 | 1023 |
| Main | 11 | S960 | 64 | 64 | 960 | 960 |
| Main | 12 | S1792 | 64 | 64 | 1792 | 128 |
| Boundary | 13 | Q127-895 | 64 | 64 | 895 | 1025 |
| Boundary | 14 | Q128-895 | 64 | 64 | 895 | 1025 |
| Boundary | 15 | Q127-896 | 64 | 64 | 896 | 1024 |
| Boundary | 16 | Q128-896 | 64 | 64 | 896 | 1024 |
| Transfer | 17 | Pure slalom | 0 | 0 | 2048 | 0 |
| Transfer | 18 | Half forks | 0 | 0 | 1024 | 1024 |
| Transfer | 19 | Low 64 | 32 | 32 | 1728 | 256 |
| Transfer | 20 | Low 192 | 96 | 96 | 384 | 1472 |
| Transfer | 21 | Edge 255 | 255 | 0 | 1536 | 257 |
| Transfer | 22 | Edge 256 | 256 | 0 | 1536 | 256 |
| Transfer | 23 | Islands 448 | 448 | 0 | 800 | 800 |
| Transfer | 24 | Balanced | 512 | 512 | 512 | 512 |

Use bases 170000 and 171000 plus ten times slot number. Use slot zero for each session’s shared large grids (32 per family). Family offsets are 0–3 in table order and 4 seeds PCG64 shuffling. Reject the 418,176 prior layouts including the D3.1 confirmation sets, then all earlier included layouts, up to rotation and reflection ignoring endpoints. Use 49,280 new grids per session for 516,736 in all. Recording can use the verified D3.1 ZIP, SHA-256 `6edf30fae76b36ff1ac3282796e7b804b694e0e17e859e8589d47614f3e67882`. Offline replay regenerates all panels from seeds.

## Live recording

Freeze the implementation before input generation. Run two fresh processes on the M4 Pro with pinned D2.2 fits 110201–110208, full squaring, temperature 0.24, stay gate and zero Jacobian probes. Keep the D3.1 caller boundary. Start large 16-case CPU tiles before scanning small inputs. Use eight persistent CPU workers and packed Metal with persistent contexts. Include inspection, sorting, allocation of outputs, gathering, transfers, solving, synchronization and reassembly. Exclude setup, compilation, warmup, generation and validation. Record selection separately inside the clock. Warm all policies on D2.4 calibration and repeated calibration slaloms with the first fit. Use the D2.5 load check (three readings at most 32, five seconds apart, wait limit 90 seconds). Record median block-start load.

Start with ascending fits and slots 9, 18, 1, 14, 21, 7, 12, 3, 24, 8, 15, 2, 20, 6, 16, 17, 4, 23, 10, 5, 19, 11, 13, 22. Reverse both for session two and rotate slots left seven positions per fit position. Policies in index order are CPU8, Metal, Flex8, FixedAxes, FlexRepeat, FixedRepeat, Fixed256, Step8, StepAxes and Guard8. Shift indices 0, 1, 9, 2, 8, 3, 7, 4, 6, 5 by zero-based block plus round modulo ten. Reverse rows and columns for session two. Each policy occupies every position and follows every other policy once per block within rounds.

Require exact path masks at the earliest tick (2d + 1 at distance d), stable repeated work with no extra probes or timeouts and independently verified CPU/GPU order, membership and per-case work against the device controls. Save raw times and per-block checkpoints including failures. Score all observations.
