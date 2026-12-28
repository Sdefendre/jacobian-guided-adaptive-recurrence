# D3.1 · Matched CPU queues

[Question](plan.md) · [Previous evidence](../d30/README.md#next-test)

## Decisions before new inputs

**Order8** is primary. Reuse D2.8's native wall scan. For each 33×33 maze, count sampled rows and columns with all four cells blocked. Use lines 4 through 28 and offsets 4, 12, 20, 28 in both orientations, zero based. Let Q count scores ≤5 and L count scores ≤15. Send the lowest 256 scores to Metal if Q < 256 and L ≥ 1,024. Otherwise send the Flex8 quota, min(512, 64 × floor(Q/64)). Ties preserve input order. No labels, fit identity, reference work or device timing enter routing.

**Ordered controls.** Flex8 always uses the flexible quota. Fixed256 always sends 256. Both take the lowest scores. Give them and all ordered candidates the same CPU queue as D3.0 Order8. Process remaining small cases with scores 6–15 first, 0–5 second and 16–50 last, stable within bands. Submit 64-case tiles and restore input order inside caller time even for zero GPU cases. FlexRepeat and FixedRepeat independently run the corresponding ordered implementation from scratch each round. Keep these separate from primary scoring. CPU8 and Metal are single-device references for time and per-grid work.

**Secondary tests.** Early8 lowers only the Order8 threshold from L ≥ 1,024 to L ≥ 960. Step8 uses Order8 except when Q < 256 and 896 ≤ L < 1,024, where it sends 192. Switch8 is a diagnostic with Order8's GPU choice and original CPU input order. Score all separately. D3.0 suggested a stronger case for 256 from S832 than near S768. Test the original and repeated control wins for S < 768, 768 ≤ S < 832 and S ≥ 832.

## Criteria

1. For each main session separately, require Order8 to have lower mean caller time than both ordered controls. It must also take at most 10% more time than the faster original ordered control in **every** paired comparison. Both sessions must pass, including 192/192 comparisons inside the limit. Apply the identical criterion separately to each secondary test.
2. Repeat on eight transfer rows per session, scored separately (128 comparisons). Report all breaches even if the candidate matched the faster control's assignment. No timing retries or threshold changes.
3. Report mean savings, wins, counts with at least 10% saved, within-limit counts and worst overhead against both controls, the faster original, CPU8, Metal and other candidates. Compare selecting the original control median to the actual Order8 timing. Count how often Order8 selects the faster control, including ties. Separate the cost of choosing a slower control from the observed difference vs the chosen control.
4. For each repeat vs its own original, report signed relative mean change, median absolute percentage difference, both directions of 10% breaches and the largest absolute difference. Also score each candidate against the faster repeat and compare the two pairs of controls' winners. These describe variation only. Do not relax or subtract anything from the primary limit.
5. Report timing and quota by batch and compare Order8 directly to Switch8 for the main and transfer sets. Count wins and illustrate the crossover over the slalom sweep. The boundary rows are independent shuffled sets, not single-maze interventions.

Each pair fixes session, batch and fit. Use medians of ten full caller times. Score strict wins, savings (10a ≤ 9b) and the limit (10a ≤ 11b) with integer doubled medians before rounding. Weight pairs equally, define time saved as one minus the ratio of means, and report sample SD across the eight fit medians by batch. A duplicate is over 10% faster when its time is strictly below 90% of its original. Shared layouts across fits limit independent replication.

## Inputs and order

Every request has 2,048 shuffled 33×33 grids plus a common shuffled set of 128 new 65×65 grids per session (32 of each family). Slots 1–12 are the main sweep. S counts slaloms. Keep 64 islands, 64 rooms and fill the rest with forks. The spacing concentrates on the crossover. Always use observed scores. Slots 13–20 repeat the D3.0 transfer compositions on fresh inputs.

| Group | Slot | Batch | Islands | Rooms | Slalom | Forks |
|---|---:|---|---:|---:|---:|---:|
| Main | 1 | S128 | 64 | 64 | 128 | 1792 |
| Main | 2 | S512 | 64 | 64 | 512 | 1408 |
| Main | 3 | S704 | 64 | 64 | 704 | 1216 |
| Main | 4 | S768 | 64 | 64 | 768 | 1152 |
| Main | 5 | S800 | 64 | 64 | 800 | 1120 |
| Main | 6 | S831 | 64 | 64 | 831 | 1089 |
| Main | 7 | S832 | 64 | 64 | 832 | 1088 |
| Main | 8 | S833 | 64 | 64 | 833 | 1087 |
| Main | 9 | S864 | 64 | 64 | 864 | 1056 |
| Main | 10 | S895 | 64 | 64 | 895 | 1025 |
| Main | 11 | S896 | 64 | 64 | 896 | 1024 |
| Main | 12 | S1792 | 64 | 64 | 1792 | 128 |
| Transfer | 13 | Pure slalom | 0 | 0 | 2048 | 0 |
| Transfer | 14 | Half forks | 0 | 0 | 1024 | 1024 |
| Transfer | 15 | Low 64 | 32 | 32 | 1728 | 256 |
| Transfer | 16 | Low 192 | 96 | 96 | 384 | 1472 |
| Transfer | 17 | Edge 255 | 255 | 0 | 1536 | 257 |
| Transfer | 18 | Edge 256 | 256 | 0 | 1536 | 256 |
| Transfer | 19 | Islands 448 | 448 | 0 | 800 | 800 |
| Transfer | 20 | Balanced | 512 | 512 | 512 | 512 |

Use bases 160000 and 161000 plus ten times the slot (zero for large), then family offsets 0–3 in table order, 4 for PCG64 shuffling. Reject all 286,592 previous layouts through D3.0, including the D2.8 interruption, then every earlier new layout up to square symmetry ignoring endpoints. Expect 41,088 new layouts per session, 368,768 total including exclusions. The recording may use the verified D3.0 archive for exclusions (SHA-256 `e525826c78ea192bab05bc6b023e46d55582c768ecaa48b9b352b9e164fb1759`). The offline replay must regenerate earlier panels and both D3.1 sessions and check all manifests.

## Live recording

Freeze the implementation before input generation. Run two fresh processes on the M4 Pro with pinned D2.2 fits 110201–110208, full squaring, temperature 0.24, stay gate and zero Jacobian probes. Keep the D2.9 caller boundary. Start large 16-case CPU tiles before scanning small inputs. Use eight persistent CPU workers and packed Metal with persistent contexts. Include inspection, sorting, allocation of outputs, gathering, transfers, solving, synchronization and reassembly. Exclude setup, compilation, warmup, generation and validation. Record selection separately inside the clock. Warm all policies on D2.4 calibration and repeated calibration slaloms with the first fit. Use the D2.5 load check (three readings at most 32, five seconds apart, wait limit 90 seconds). Record median block-start load.

Start with ascending fits and slots 9, 14, 1, 18, 7, 12, 3, 20, 8, 15, 2, 17, 6, 13, 4, 19, 10, 5, 16, 11. Reverse both lists for the second session. Rotate slots left seven places per fit position. Policy order is CPU8, Metal, Flex8, Fixed256, FlexRepeat, FixedRepeat, Switch8, Order8, Early8 and Step8. Shift indices 0, 1, 9, 2, 8, 3, 7, 4, 6, 5 by zero-based block plus round modulo ten. Reverse rows and columns for session two. Each policy occupies each position once and follows every other policy once within rounds.

Require canonical masks, earliest tick (2d + 1 at distance d), no timeouts or extra probe work, stable repeats, matched work against both device controls, independently checked ordered assignments and CPU grouping. Retain raw timings, per-block checkpoints, failures, work and score records. Do not replace any observation.
