# D1.8 · Can local search or gradients recover the D1.7 maze solver?

**The [structured neural follow-up](gradient-results.md) passed on all eight new splits.** Training with sampled symbol transitions recovered a shortest-path rule from answers to 2–8 move problems. Each hard readout matched all 768 fresh masks, including a 2,110-move route. A continuous writer with the same 105 parameters failed on every fresh maze. The architecture supplies first-arrival propagation, three symbols, a moving token and stopping. The original experiments below used different assumptions.

A separate [22-parameter continuous model](soft-writer/README.md) fixed the endpoint roles and learned through backpropagation alone. All eight fits trained with noise on the writer logits matched 768/768 new masks without hard decoding. Two of eight matched controls did the same. This extension used its own splits, architecture and budget.

## Original five arms

**Hill-climbing found a D1.7 survivor on every official split, using at most 14,683 program checks, and then matched 384/384 unseen 101×101 mazes.** Random sampling did that on 3/8 splits. A learned sampler (REINFORCE) did it on 1/8. Straight-through training of the same tables scored **0/4,000** on every split. An unrestricted neural cellular automaton scored **0/310** exact long routes (`d > 16`) on every split. Only hill-climb passes the locked rule that every one of eight fits must succeed.

D1.7 already proved that 16 programs in a 3,276,800-member family fit short answers and then solve the large mazes. This experiment asks whether a method that never lists the family can still find one. The search language, labels, and test panels are unchanged. No Jacobian probe is involved.

[Plan](plan.md) · [Locked protocol](protocol.md) · [Frozen discrete fits](fits.json) · [Discrete test results](transfer.json) · [Straight-through fits](ste.json) · [Neural fits](neural.json) · [Neural length test](neural-transfer.json)

## Decision

A discrete method passes only if all eight seeds (91801–91808) match 4,000/4,000 training masks within 100,000 scored programs **and** then exceed 90% exact masks on each frozen D1.7 panel (128 DFS, 128 Prim, 128 tied).

| Arm | Train perfect | Transfer test | Passes |
|---|---:|---:|---|
| Hill-climb `(1+λ)` | 8/8 | 384/384 on every perfect fit | yes |
| Uniform random | 3/8 | 384/384 on those three | no |
| Factorized REINFORCE | 1/8 | 384/384 on that one | no |
| Straight-through tables | 0/8 | not scored (none perfect) | no |
| Neural CA (protocol test is `d > 16`) | n/a | 0/310 long routes at 21×21 and 31×31 on every split | no |
| Labelled D1.7 oracle `[3, 3, 2, 30, 140, 1]` | 8/8 (not searched) | not a discovery arm | no |

Every program that reached 4,000/4,000 was one of the 16 recorded D1.7 survivors. Transfer used that survivor's write-cycle stop (writer 30 or 39). Mean updates on the 384 mazes were 735.22, the same figure D1.7 reported for those programs.

## What local search did

Each hill-climb starts from a random three-symbol program. A neighbor changes one field: the source or mark seed, one write-table entry, one permission bit, or the compass order. The first neighbor that matches more training masks is accepted. If the whole neighborhood is worse, the search draws a new start.

| Seed | Climb first perfect | Recovered code | Writer |
|---:|---:|---|---:|
| 91801 | 2,388 | `[3, 3, 2, 39, 115, 1]` | 39 |
| 91802 | 2,519 | `[3, 3, 2, 39, 98, 1]` | 39 |
| 91803 | 11,585 | `[3, 3, 2, 39, 354, 1]` | 39 |
| 91804 | 3,005 | `[3, 3, 2, 39, 370, 1]` | 39 |
| 91805 | 6,010 | `[3, 3, 2, 39, 370, 1]` | 39 |
| 91806 | 265 | `[3, 3, 2, 39, 354, 1]` | 39 |
| 91807 | 14,683 | `[3, 3, 2, 30, 397, 1]` | 30 |
| 91808 | 6,412 | `[3, 3, 2, 39, 115, 1]` | 39 |

First-hit index 5,858 ± 4,980 (mean ± sample SD). The largest climb used 0.45% of the three-symbol family. These climbs started before the in-batch first-hit fix, so a recorded index can be up to 44 later than the true evaluation. That offset cannot change the pass/fail decision.

Random search scored 3,969.5 ± 33.5 training hits after 100,000 draws. Its three successes were survivors `[3, 3, 2, 30, 396, 1]`, `[3, 3, 2, 39, 114, 1]`, and `[3, 3, 2, 39, 371, 1]`, first found at 24,010, 963, and 70,731 draws. REINFORCE scored 3,987.1 ± 5.7 hits; the single success was `[3, 3, 2, 39, 99, 1]` at 27,480 samples. Near-miss programs were often a D1.7 table with the wrong source/mark seeds or compass order, so they matched almost every short mask and failed the rest.

Nine of the 16 D1.7 survivors appeared at least once. Both write-cycle orientations appeared.

## Straight-through tables

The straight-through arm is a hard copy of the D1.7 tick. Softmax and sigmoid stand-ins carry gradients into the write table, permission table, compass scores, and two endpoint-seed logits. After 80 epochs the tables are read out by argmax / sign and scored with the packed discrete simulator.

All eight seeds decoded to `[3, 3, 2, 0, 0, 1]`, which is the blank initialization: source and mark seeds break a zero-logit tie in favor of 3 and 2, the write and permission tables stay off, and the compass order is the first listed permutation. Training loss stayed near 1.15 from epoch 1 through epoch 80. Packed hits were 0/4,000 on every split, so the 101×101 panels were not run. Mean wall time was 535.5 s per seed on Apple MPS (4,288.81 s for the eight fits).

The original gradient test starts from the oracle. A [separate diagnostic](audit.json) used the first 64 examples of each split and the epoch-one loss on CPU. From the blank start, the write and permission gradients were exactly zero on all eight batches. Both gradients were nonzero with the oracle initialization. This helps explain the training failure, although it only measures one batch per split.

## Neural cellular automaton

The network is a write-once 4-state simplex with 13,733 parameters. It never sees D1.7 tables. After 80 epochs the mark logit is thresholded at 0. The locked test is exact whole-mask agreement on unseen 21×21 and 31×31 mazes whose shortest path is longer than 16. Matching the training horizon `d ≤ 8` on a larger grid does not count.

All eight fits scored **0/310** exact on the protocol's `d > 16` test. On the plan's broader `d > 8` test, 91804 matched 1/356 and the other seven matched 0/356. On `d ≤ 8`, 91804 matched 27/28, 91802 matched 25/28 and 91807 matched 0/28. No fit advanced to the 101×101 panels.

Training used MPS, 113.5 ± 5.0 s per seed, 914.24 s for the eight fits. Length-test scoring took 10.61 s. Weights froze at `bbb1711` before those panels were generated.

## What this does not show

Hill-climbing still searches inside the family D1.7 enumerated. It does not invent the three-symbol write-once rule language, and it does not replace the exhaustive proof that only 16 programs fit. Random sampling and REINFORCE can stumble on a survivor, but 100,000 evaluations (about 3% of the family) is not enough for every split. Gradients through that family, and an unrestricted network with the same short answers, did not recover a long-horizon solver. Capacity checks that start from a known solution are labelled and cannot count as discovery. Development pilots used seeds 718xx and are not these scores.

## Reproduction

The plan, protocol and discrete implementation locked at `0406a1f`. Discrete fits froze at `1dddc8e` before any D1.8 101×101 scoring. Discrete transfer is `89c6fa3`. Straight-through fits froze at `211881b`. Neural weights froze at `bbb1711` before the 21×21 and 31×31 panels. Neural length scores are in `ddde350`. The original neural training driver constructs the network before setting its training seed. Use the saved weights for exact replay. The subsequent restart budget guard affects only exhausted hill-climbs, so it leaves all eight successful records intact.

The Apple M4 Pro run used Python 3.11.15, NumPy 2.4.6 and Apple Clang 21.0.0. Fitting the three discrete arms on eight seeds took 1,840.65 s on CPU. Transfer of the 12 perfect programs took 10.01 s. Straight-through training used MPS and took 4,288.81 s. Neural training used MPS and took 914.24 s.

Use Python 3.11, the repository requirements, and a C++17 compiler. Run from the repository root. The drivers refuse to replace saved records.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
python -m unittest discover -s code/tests -v
python -m pytest code/tests/test_d18.py -q
out=$(mktemp -d)
python -m scripts.d18.audit --out "$out/audit.json"
python -m scripts.d18.evaluate --fits experiments/d18/neural.json --out "$out/neural-replay.json"
# Optional new fits in a separate directory
python -m scripts.d18.fit --out "$out/fits.json" --cache "$out/arrays" --arm random,climb,reinforce
python -m scripts.d18.evaluate --fits "$out/fits.json" --out "$out/transfer.json"
python -m scripts.d18.fit --out "$out/ste.json" --arm ste
python -m scripts.d18.evaluate --fits "$out/ste.json" --out "$out/ste-transfer.json"
python -m scripts.d18.fit --out "$out/neural.json" --arm neural
python -m scripts.d18.evaluate --fits "$out/neural.json" --out "$out/neural-transfer.json"
```
