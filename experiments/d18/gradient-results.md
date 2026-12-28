# D1.8 · Learning the three-symbol route rule

**Each of eight sampled-writer models matched the entire reference path on all 768 new mazes.** Training routes were 2–8 moves long. The longest test route took 2,110 moves. All eight continuous-writer controls missed every fresh mask. Both groups used the same 105-parameter architecture, splits, batches and update counts.

This is a separate follow-up to the [original five arms](README.md). There, hill-climbing succeeded on all eight splits and the unrestricted neural cellular automaton matched zero of 310 routes longer than 16 moves. The question here is narrower. Given a first-arrival wave and a moving token, can gradient training recover the distance code, orientation and local decisions from short terminal masks?

[Question and threshold](followup.md) · [Protocol](gradient-protocol.md) · [Frozen weights](flow.json) · [Transfer and controls](flow-transfer.json) · [Post-hoc checks](flow-diagnostics.json) · [Original audit](audit.json)

## What was supplied

The architecture propagates a label out from one endpoint, writes it once per cell, then routes a token from the other endpoint. We supplied three symbols, the initial symbol, both endpoint assignments during fitting, an antisymmetric pair score, four direction biases per assignment, a zero-score stay action and the stopping rules. The hard decoder finishes propagation before walking and stops on the first unchanged mask. It can use more rounds on a larger maze.

The learned writer maps a symbol to the next symbol. During sampled training, each example draws one three-row map and reuses it for both orientations, all cells and all steps. A score-function gradient trains these logits. Ordinary backpropagation trains the routing MLP and biases. A final scalar learns which endpoint assignment to use from a mixture of the frozen heads. Supervision is the terminal mask alone. The continuous control propagates soft label probabilities and differentiates through them.

The writer has only 27 deterministic maps. Each sampled fit makes 14,400 draws, so repeated exposure to the good transitions is plausible. The result concerns learning to retain and use a code in this small space. It does not demonstrate unconstrained program discovery, learned stopping, or a benefit from Jacobian probes.

## Frozen test

The question was recorded at `4a6086d`, the protocol at `aaab94f` and both learning paths and the evaluator at `5dc6cf6`. All 16 final checkpoints were published at `41e4508` before generating the fresh panels. Results froze at `7560e5a`. No fit was dropped. The decision required all 4,000 training answers, over 90% exact on **each** small panel at **both** length cutoffs and over 90% on **each** large panel, for all eight splits.

Each row below counts distinct mazes per model. All eight sampled fits agree on every count. All eight continuous controls scored zero on every fresh row, under both hard and tested soft decoding. The samples are shared across fits, so repeated predictions do not increase the number of distinct mazes.

| Fresh panel | Route lengths | Hard exact | Hard, >8 | Hard, >16 | Soft, 4 × side per phase |
|---|---:|---:|---:|---:|---:|
| 21×21 DFS | 2–125 | 64/64 | 59/59 | 55/55 | 54/64 |
| 21×21 Prim | 1–56 | 64/64 | 58/58 | 45/45 | 64/64 |
| 21×21 tied | 10–77 | 64/64 | 64/64 | 58/58 | 64/64 |
| 31×31 DFS | 10–229 | 64/64 | 64/64 | 59/59 | 46/64 |
| 31×31 Prim | 1–88 | 64/64 | 57/57 | 50/50 | 64/64 |
| 31×31 tied | 8–103 | 64/64 | 63/63 | 62/62 | 64/64 |
| 101×101 DFS | 19–2,110 | 128/128 | 128/128 | 128/128 | untested |
| 101×101 Prim | 5–327 | 128/128 | 127/127 | 126/126 | untested |
| 101×101 tied | 16–213 | 128/128 | 128/128 | 127/127 | untested |

On the training splits, sampled models scored 4,000 ± 0 masks with either decoding. Continuous models scored 71.0 ± 15.3 hard and 73.0 ± 12.6 soft (mean ± sample SD over eight splits). The 32,000 training layouts were distinct under rotation and reflection and excluded 4,430 distinct development layouts. The fresh 768 layouts were distinct under those transformations from each other and from the 768 reused test layouts.

On the reused panels each sampled hard readout also scored 384/384 on the original D1.8 small mazes (356/356 above eight, 310/310 above sixteen) and 384/384 on the D1.7 large mazes. These comparisons use different inductive biases and compute budgets from the earlier models.

## What the failures tell us

* **Removing symbol information.** Forcing a constant symbol or zeroing the learned pair scores gave 0/384 valid shortest routes at 101×101 in every sampled fit.
* **Reversing direction priority.** All 256 tree paths still matched. On the 128 mazes with ties, every path was still shortest and **zero** matched the requested route. Compass priority resolves the ambiguity.
* **Limiting the soft model.** With the original limit of four times the side per phase, all sampled fits scored 356/384 on the small panels, including 337/365 above eight moves and 301/329 above sixteen. Both DFS panels fell below 90%. On exactly 28 mazes the wave could not reach the opposite endpoint in time. The probability-flow decoder failed every one of those 28 and no others.

**Post-hoc length check.** Without changing weights or thresholds, increasing the soft limit to eight times the side per phase yielded 384/384 for every sampled fit and 0/384 for every continuous fit. This check used the same small panels after inspecting the errors. It cannot replace the original soft score. No soft result on 101×101 is claimed.

## Why the hard readout generalizes

All eight models started the wave at the goal. Four learned each orientation of a three-cycle. In zero-based notation their maps are `[1,2,0]` and `[2,0,1]`. All preferred north, south, west, east in descending order.

1. In a finite four-neighbor grid with distinct connected endpoints, the first wave reaches each cell after a number of hops equal to its distance to the goal. All first arrivals there have the same symbol by induction. A three-cycle therefore records distance modulo three.
2. Adjacent cells differ in distance by at most one. Checkerboard parity rules out zero. For symbol i and transition w, a closer neighbor carries w(w(i)) and a farther one carries w(i).
3. The [post-hoc verifier](../../code/scripts/d18/inspect_flow.py) checks the learned action scores against every pattern of blocked, closer and farther neighbors. For each of three residues there are 65 patterns with at least one closer neighbor. There are 15 nonempty patterns at the goal. On **210/210** patterns in all eight checkpoints the desired action strictly outranks every alternative, including stay where applicable. The smallest winning margin is 0.7229. An isolated goal can only stay.
4. Every step therefore decreases distance by one, with ties broken in the reference BFS order. This produces the lexicographically first shortest route. At the goal the token stays. The argument covers the hard rule with sufficient rounds on this grid class. It says nothing about diagonals, weighted edges, disconnected endpoints or numerical soft flow.

The representation has [prior precedent in distributed BFS](https://faculty.cc.gatech.edu/~vempala/papers/symmetric.pdf#page=7) and is the same idea recovered in [D1.7](../d17/README.md). The advance here is the repeatable training result inside a deliberately structured model.

## Cost and reproduction

Apple M4 Pro CPU, Python 3.11.15, NumPy 2.4.6, PyTorch 2.16.0 with one Torch thread, Apple Clang 21.0.0. No GPU, JVP or finite-difference probes were used in this follow-up. Adam ran 300 minibatches of 48 plus 80 scalar updates per fit. Both phases used ten steps in training. The full fit job took 65.67 s including generation. Sampled fits took 3.41 ± 0.15 s each, continuous fits 4.11 ± 0.13 s. The evaluation job took 43.11 s including generation, compilation, scoring and interventions. The additional diagnostics took 90.08 s with other local work running.

Hard evaluation of the training and both transfer sets took 0.070 ± 0.010 s per sampled fit and 0.068 ± 0.004 s per continuous fit, excluding compilation and interventions. Soft scoring of the six new small panels took 1.93 ± 0.16 s and 1.97 ± 0.20 s respectively. On the fresh 101×101 panels, sampled hard inference averaged 725.42 wave and 338.72 walk rounds (1,064.14 ± 0 total). The failing control used 738.66 ± 0.63 total. The sampled readouts averaged 1,081.20 rounds on the old large panels where D1.7 used 735.22. A full wave costs extra. These event-driven timings and logical round counts are different measures.

Run from the repository root with a C++17 compiler and the dependencies in `code/requirements.txt`. CLI outputs must be new paths. Regenerated timings will vary.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
out=$(mktemp -d)
# Replay from the published checkpoints, with panel generation
python -m scripts.d18.flow_eval --out "$out/replay.json"
python -m scripts.d18.inspect_flow --transfer "$out/replay.json" --out "$out/diagnostics.json"
# Fit both arms from scratch and score the new checkpoints
python -m scripts.d18.flow --cache "$out/data" --out "$out/fits.json"
python -m scripts.d18.flow_eval --cache "$out/data" --fits "$out/fits.json" --out "$out/transfer.json"
python -m pytest code/tests/test_d18_flow.py -q
```
