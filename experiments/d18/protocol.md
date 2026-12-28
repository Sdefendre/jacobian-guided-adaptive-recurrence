# Locked D1.8 protocol

## Shared training data

Seeds 91801–91808. Each fit receives 2,000 unique and 2,000 tied 11×11 masks from `scripts.d17.data.training`, using generator offsets +100 and +1100 as in D1.7. Layouts are unique modulo rotation and reflection **across the eight D1.8 splits**. They may overlap D1.7 training layouts; that is disclosed, not used as a test set. Only tokens and the final BFS mask supervise any method.

## Discrete family

A program is a D1.7 three-symbol code `(3, source, mark, writer, allowed, order)` with `source, mark ∈ {2, 3}`, `writer ∈ 0…63`, `allowed ∈ 0…511`, `order ∈ 0…24`. Encoding, simulation and the BFS target are exactly D1.7. A training score is the number of 11×11 examples whose 32-tick packed prediction equals the mask. Perfect means 4,000.

## Discrete arms

Each arm is an independent fit per seed. Stop at the first perfect program or after 100,000 scored candidates.

| Arm | Proposal rule |
|---|---|
| `random` | Uniform independent draws. |
| `climb` | `(1+λ)` hill-climb. Neighbors flip one seed, one write entry, one permission bit, or the order. If every neighbor is worse, draw a fresh start. Accept the first strict improvement. |
| `reinforce` | Factorized categorical sampler over the five fields. Reward is exact / 4,000. Update with REINFORCE and an exponential-moving-average baseline. Sample one program per evaluation. |

The labelled `oracle` arm is the first D1.7 survivor `[3, 3, 2, 30, 140, 1]`. It is scored, not searched, and cannot pass the discovery criterion.

## Straight-through arm

`ste` is a hard-forward copy of the D1.7 tick. Softmax/sigmoid straight-through estimators carry gradients. The only target is the final walkable mask. Because marks are monotone, the loss is binary cross-entropy on the mark bit **at every tick** of an unroll of 22–32 steps, so a cell that first turns on still receives a gradient. Temperature anneals from 1.0 to 0.15. Eight Adam runs, 80 epochs, batch 64, learning rate 0.05. After the last epoch, decode tables by argmax / 0.5-threshold into a D1.7 code and score that code with the packed simulator. Partial-table ablations that freeze known-correct fields are mechanism checks on seed 91801 only.

## Neural cellular automaton

`neural` is a write-once 4-state simplex lattice with an unbounded mark logit, a 1×1 MLP over the cell and its four neighbors, 13,733 parameters, the same 4,000 masks, 80 epochs, AdamW 3e-3, temperature 1.0 → 0.06, noise 0.03. No D1.7 tables. After training, discretize the mark logit at 0. Evaluate on fresh 21×21 and 31×31 panels (64 DFS, 64 Prim, 64 tied each; seeds 93811–93816; random endpoints; no length filter). Report exact counts in buckets `d ≤ 8`, `9–16`, `d > 16`. The locked test is `d > 16`.

## Transfer for discrete programs

After freezing every discrete code, including failures, score perfect training fits on the published D1.7 panels in `experiments/d17/` (seeds 93701–93703, 128 mazes each). Use D1.7's learned stop for that program's write-cycle (writer 30 or 39) when the decoded program equals a recorded D1.7 survivor; otherwise read the mask at first unchanged state. Do not generate new 101×101 labels before the codes are written.

## Reporting

Publish fits before transfer. Record evaluations, first-hit index, decoded code, training exact count, wall time, and whether the 90% panel tests passed. Mean ± sample SD over the eight seeds. Disclose the 718xx pilots. No Jacobian or finite-difference probes.
