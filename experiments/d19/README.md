# D1.9 · A maze solver learns when to stop

**Each of eight learned controllers stopped on the first tick with the exact reference path on all 864 fresh mazes.** Eight independent routing refits followed by controller training on those same short splits also passed. Training paths took 2–8 moves. Fresh paths reached 7,331 moves.

On 101×101 grids the new schedule used **34.26% fewer logical rounds** than the full-wave D1.8 solver. A hand-written stopping rule on the same concurrent schedule tied the learned gate on every maze. Overlapping wave propagation with motion accounts for the savings. The learning result is that an eight-weight controller recovered the right stopping behavior from terminal answers.

[Offline replay](replay.html) · [Plan](plan.md) · [Locked protocol](protocol.md) · [Weights](fits.json) · [Transfer records](transfer.json) · [Scale checks](stress.json) · [Source](../../code/scripts/d19/)

## Experimental design

[The previous study](../d18/gradient-results.md) completed an entire wave before allowing a token to move. It stopped walking once the output stopped changing. Here both processes run concurrently. An unlabelled token cell waits. A labelled cell uses the same learned D1.8 route policy. A positive gate logit stops execution. Neither a stationary token nor a finished wave can stop the learned solver on its own.

The gate sees which of four states the token occupies (blank or one of three symbols) and three flags indicating the presence of each neighboring symbol. A bias brings the total to eight weights. It sees no endpoints, time, distance, route scores, actions, mask history or whole-grid features. The **router** still uses ordered cardinal neighbors, first-arrival propagation, three write-once symbols and two endpoints. A moving token, staying on blank cells and a linear decision rule are supplied. The architecture and the experimenters benefited from knowledge of D1.7's solution.

We trained gates from the probability of stopping with exactly the target mask, discounted for time over a 20-tick rollout. This allows the loss to compare each candidate answer with the terminal mask. No teacher supplied a halt time, intermediate route or distance. Each fit had 4,000 distinct training layouts but only **seven distinct observation and reward histories**, one per length. The learned decision is correspondingly small.

* **Frozen** pairs controller seeds 101901–101908 with the eight sampled route models 96101–96108 in order. This is the primary comparison.
* **Refit** trains the original 105-parameter sampled route model from scratch at each new seed. It freezes the final route and learns the gate separately on that split. This tests the full staged recipe.
* Each arm uses the same 32,000 training layouts across its eight splits. We checked for duplicates up to rotation and reflection and excluded 36,430 previous training and development layouts. All fits share the same test panels.

## Results

The [plan](plan.md) required all 4,000 training masks, an exact stop at the earliest possible correct tick for every new maze and at least 20% fewer rounds on the pooled 101×101 panels. Both arms passed on eight of eight seeds. Every row reports counts **per model**. No early decisions, late decisions or timeouts occurred with the local gate. The numbers below have zero between-fit variation.

| Side | DFS | Prim | Multiple shortest paths | Longest route | Mean D1.8 rounds | Mean D1.9 rounds | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21 | 64/64 | 64/64 | 64/64 | 128 | 98.63 | 62.96 | 36.16% |
| 31 | 64/64 | 64/64 | 64/64 | 253 | 173.83 | 113.35 | 34.79% |
| 101 | 128/128 | 128/128 | 128/128 | 2,269 | 1,054.65 | 693.36 | 34.26% |
| 201 | 32/32 | 32/32 | 32/32 | 7,331 | 3,344.83 | 2,211.33 | 33.89% |

The 864 layouts were distinct up to symmetry from one another and the D1.8 replay set. We independently checked reference masks by descending goal distances in compass order and verified the round counts. On the 768 reused D1.8 layouts all 16 gates also stopped exactly on time. On the 384 reused large cases, mean rounds fell from 1,064.14 to 676.44.

### What the controls show

| Execution on the 864 fresh mazes | Exact final mask | Exact with a stop | Exact at the earliest tick |
|---|---:|---:|---:|
| Learned local gate | 864 | 864 | 864 |
| Supplied stay rule on a labelled cell | 864 | 864 | 864 |
| Learned clock | 23 | 23 | 4 |
| Fixed at tick 20 | 27 | 27 | 0 |
| Gate disabled | 864 | 0 | 0 |

Every clock fit matched 4,000/4,000 training masks by stopping at tick 17. Only 570 were on time. On the fresh 101×101 mazes the clock solved 2/384. Without a gate, correct masks persisted to the safety cap, but the solver never halted. This is why mask accuracy alone cannot measure stopping. The supplied stay control has access to the chosen move and whether the token is on a labelled cell.

### Three constructed 1,001×1,001 examples

These [additional checks](stress-plan.md) were selected during short fitting before transfer. They are separate from the random panels. All 16 learned gates matched the geometric path at the first possible tick. The stay control tied them.

| Case | Moves | D1.8 rounds | D1.9 rounds |
|---|---:|---:|---:|
| Winding corridor, end to end | 499,998 | 999,999 | 999,997 |
| Same corridor, adjacent endpoints | 1 | 500,001 | 3 |
| Open interior, opposite corners | 1,996 | 3,995 | 3,993 |

The savings depend on how much of the maze lies beyond the start's distance from the goal. Traversing a whole corridor saves just two rounds. The adjacent case shows why finishing the entire wave can be wasteful.

## Why the learned rule works

For distinct connected endpoints on a four-neighbor, unit-cost square grid, let d be the shortest distance and e the largest reachable distance from the goal.

1. All 16 route models seed the wave at the goal. Each writer is a three-cycle. At tick t every cell at distance at most t − 1 has the symbol for its distance modulo three. All first arrivals agree. A neighbor differs in distance by exactly one because an edge changes checkerboard parity.
2. When the token cell first receives its symbol at tick d + 1, every closer neighbor already has a symbol. Farther neighbors can still be blank. The [route check](../../code/scripts/d18/inspect_flow.py) verifies all 210 nontrivial local move patterns for each model. Ignoring unlabeled neighbors is equivalent to omitting those choices. The highest-scoring action always picks the first closer neighbor in north, south, west, east order, or stays at the goal. This yields the reference BFS route.
3. For a waiting token, there are four possible observations. Its neighbors have either no symbol or just one distinct symbol. For a labelled non-goal token, there are six observations. Each of three residues has a predecessor present, with or without the successor. At the goal the symbol is zero with only its successor present. The [gate check](../../code/scripts/d19/evaluate.py) found a strictly negative logit in every continue case and a strictly positive logit in the single stop case for all 16 models. The smallest signed margin exceeded 3.06.
4. Waiting d ticks and walking d moves from the initial tick gives exactly **2d + 1**. Earlier completion is impossible under this schedule. D1.8 takes **e + d + 3** including its two unchanged checks. The new schedule saves **e − d + 2**. [D1.7](../d17/README.md) already achieved 2d + 1 by discrete program search.

This argument concerns the hard readout on the stated grid class. It does not establish learned stopping for disconnected endpoints, arbitrary graphs, a soft rollout or an unrestricted neural cellular automaton. No Jacobian probe or finite-difference estimate entered these experiments.

## Compute and reproduction

The plan was published at `ffad335`, protocol at `3facad8`, simulator and training at `8ead0a1`, and evaluator at `dc78005`. All final weights froze at `58aa604` before generating new panels. The random results are in `29c049a` and the scale results in `c7a7a89`. No fits were dropped or restarted.

Apple M4 Pro CPU with one PyTorch thread, Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6 and Apple Clang 21.0.0. Training including generation took 34.06 s. Refitting the route took 3.24 ± 0.04 s per model. The main evaluation took 17.18 s including generation, compilation, replay and controls. No GPU was used.

| Execution time for 384 new 101×101 cases | D1.8 | Local gate | Stay rule |
|---|---:|---:|---:|
| Frozen | 22.20 ± 0.65 ms | 19.98 ± 0.68 ms | 19.72 ± 0.40 ms |
| Refit | 21.88 ± 0.20 ms | 19.58 ± 0.17 ms | 19.68 ± 0.29 ms |

These are means ± sample SD across eight fits. The timer includes the batched C++ call, array preparation in its wrapper and mask allocation. It excludes generating inputs, building the 32-entry gate table, compiling C++, and checking labels. Fixed execution order and single calls per panel limit latency comparisons. The measured reduction for frozen fits was about 10%. Logical rounds and elapsed time are different measures.

Run from the repository root with a C++17 compiler and `code/requirements.txt` installed. All output paths must be new. The [offline replay](replay.html) uses model 101901 with route 96101 on four illustrative examples selected after scoring. It shows the longest cases on 31×31 tied, 101×101 tied and 31×31 DFS panels and the shortest 21×21 DFS case. Download the HTML and open it locally. No server is needed.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m pytest code/tests/test_d19.py -q
python -m scripts.d19.evaluate --out "$out/replay.json"
python -m scripts.d19.stress --out "$out/stress.json"
python -m scripts.d19.replay --out "$out/replay.html"
# Optional independent refit and transfer
python -m scripts.d19.fit --cache "$out/data" --out "$out/fits.json"
python -m scripts.d19.evaluate --fits "$out/fits.json" --cache "$out/data" --out "$out/transfer.json"
```
