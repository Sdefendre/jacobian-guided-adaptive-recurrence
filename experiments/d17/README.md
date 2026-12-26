# D1.7 · Learning one shortest route without storing directions

**All eight searches found a cell-only program that picked the exact reference route on 384/384 unseen 101×101 mazes.** On the 128 mazes with ties, the earlier D1.6 program returned a union every time. On the 256 trees where both were correct, D1.7 used 33.31% fewer synchronous updates.

This is a milestone for the maze experiments. The recovered method is a known form of breadth-first search. The evidence here is that a constrained search selected the memory code, direction priority and stop condition from short final answers. The search language already supplies local communication, write-once storage, access to ordered neighbors, and ways to break ties. No neural network, Jacobian probe or gradient update is involved.

[Plan](plan.md) · [Locked protocol](protocol.md) · [Fits and all surviving programs](fits.json) · [Test results](transfer.json) · [Counterfactual audit](audit.json) · [Open the offline replay](replay.html)

## What the programs learned

Every cell starts with a blank symbol and a zero output bit. Five fits selected a repeating 1 → 2 → 3 → 1 sequence. Three selected the same cycle with labels 2 and 3 exchanged. All eight assigned the goal to seed symbol 1, the start to seed the output bit, and chose north, south, west, east priority for sending a mark to a single eligible neighbor. On a four-neighbor grid the learned pair table permits exactly one step toward the goal. No per-edge information survives a tick.

The logical state requires two bits for blank or one of three symbols, plus one output bit. D1.6 used two cell bits and eight directed bits per interior cell. The C++ implementation uses separate bit planes, temporary buffers and the static input. The logical count does not measure process memory.

### Why the program works

Let d be the shortest distance from start to goal, for distinct connected endpoints.

1. The goal gets symbol 1 at tick 1. Inductively, a cell at distance k from the goal first gets a symbol at tick k + 1. All its neighbors that could already be labeled then are one layer closer. They have the same symbol. The chosen writer therefore encodes distance modulo three.
2. Adjacent walkable cells on this grid differ in distance by exactly one. An edge changes checkerboard parity, ruling out equal distances. The two possible layers have different residues. The learned permissions select the preceding layer. At first arrival the lower layer is already labeled and no future label can change that choice.
3. The start has a mark at tick 1 and gets its symbol at d + 1. One tick per hop then propagates the mark to the goal. Every choice decreases distance by one. Repeated sends go to the same neighbor. The priority gives the lexicographically first shortest route in the repository's BFS order. At **2d + 1** the entire route is marked.
4. In the first coding, completion requires a marked 1 with no adjacent 3. Every non-goal 1 already has a 3 nearer the goal. In the second coding, the cell must be marked with its low symbol bit on, have a 3 neighbor and no 2 neighbor. A 3 cannot border another 3. The remaining candidate is a 1, and every non-goal 1 has a 2 predecessor. In both codings the event first fires at the marked goal. In a disconnected maze no marked cell ever receives a symbol.

The [audit](../../code/scripts/d17/audit.py) checked this interpretation for every surviving program. Both orientations of the cycle and the eight unused diagonal choices account for all 16 variants. It also verified all 3,072 learned stops and first unchanged ticks using independent graph distances. The latter equal one plus the larger of 2d + 1 and the maximum distance from the goal plus one. The earlier solver stopped at 3d + 1 on the same inputs. No distance was supplied to either solver.

There is direct precedent for this representation. Pritchard and Vempala use a repeating three-label distance code for distributed BFS in [Symmetric Network Computation, §4.3](https://faculty.cc.gatech.edu/~vempala/papers/symmetric.pdf#page=7). Naor, Parter and Yogev describe using residues and an ordered neighbor choice to identify a parent in [The Power of Distributed Verifiers in Interactive Proofs](https://www.wisdom.weizmann.ac.il/~naor/PAPERS/distributed_ip.pdf#page=34). This comparison was made after the experiment. No priority claim is made for program synthesis of the method.

## Locked transfer and controls

Each fit saw 2,000 unique and 2,000 tied 11×11 masks, using paths of 2–8 moves. The eight splits have 32,000 distinct wall layouts up to rotation and reflection. All fits share **384 distinct test mazes**, with random endpoints and no length filter. The tied panel was conditioned on multiple shortest routes. A test success requires the entire output mask at the policy's own event to equal the repository BFS mask. A separate validity check accepts any single shortest path. Missing events cost the cap and count as failures.

| Policy | DFS /128 | Prim /128 | Tied /128 | Any single /384 | Mean updates |
|---|---:|---:|---:|---:|---:|
| D1.7 learned event | 128 | 128 | 128 | 384 | 735.22 |
| Full convergence | 128 | 128 | 128 | 384 | 893.20 |
| Fixed 404 | 20 | 116 | 127 | 263 | 404 |
| Local changes (residual_only) | 0 | 0 | 0 | 0 | 1 |
| Independent noise (random_probe) | 0 | 0 | 0 | 0 | 1 |
| Broadcast to all eligible neighbors | 128 | 128 | 0 | 256 | 893.20 |
| Reverse the learned priority | 128 | 128 | 0 | 384 | 893.20 |
| Collapse positive labels to 1 | 0 | 0 | 0 | 0 | 713.09 |
| D1.6 first saved adaptive fit | 128 | 128 | 0 | 256 | 1,102.34 |

The first three columns give exact reference counts. D1.7 row values are means with sample SD zero across all eight fits. Interventions read at convergence to isolate the changed routing rule. The local change family found no perfect training trigger and the earliest tied choice fired immediately. Noise matched the training feature marginals, but some cell among thousands triggered on the first tick. Full convergence is the stronger change-based comparison. All state policies have zero JVP and finite-difference evaluations.

* DFS routes spanned 32–2,209 moves, Prim 11–343 and tied 23–203. Early stopping saved 17.69% of total updates versus full convergence. On 210/384 mazes it saved just one tick. The largest saving was 1,821.
* The matched correct comparison on the two tree panels is 998.84 updates for D1.7 versus 1,497.77 for D1.6. Joint simulation includes controls and extra checking, so these are step counts only. Wall-clock speedup is unmeasured.
* All fits matched every connected 3×3 case, including 5,792 unique routes and 1,000 ties. All 2,424 disconnected cases stayed silent through 31 ticks. Silence provides no explicit unreachable answer.
* All solved the 4,998-move corridor at tick 9,997. On opposite corners of an open 101×101 square all chose one 201-cell route at tick 401. The [replay](replay.html) shows tied case 65, selected for the largest excess union size. It checks the two independent NumPy traces against their recorded stopping events.

## How much did the answers determine?

Each seed enumerated all 3,291,600 programs in the [specified family](protocol.md), rejecting a candidate on its first incorrect terminal answer at tick 32. The counts were identical across seeds.

| Positive symbols | Candidates | After unique examples | After ties |
|---|---:|---:|---:|
| 1 | 400 | 0 | 0 |
| 2 | 14,400 | 0 | 0 |
| 3 | 3,276,800 | 800 | 16 |

Three nonblank symbols were necessary **within this family for perfect terminal training accuracy**. Other architectures or approximate programs could use less memory. The fitting procedure tests local Boolean conditions separately, using only answer correctness and total updates at each first event. Ties between solutions are broken as specified in the protocol. These results do not estimate the probability of success on arbitrary tasks.

The reference happens to use the first enumerated priority. In a [follow-up](followup.md) we kept split 91701 fixed and changed only the answers for the other 23 permutations. All 24 conventions, including the original, were uniquely identified among the survivors. The selected symbol tables and stopping condition stayed unchanged. Each matched all 128 relabeled tied cases. These checks reuse the same physical mazes.

## Reproduction

The plan began at `c857611`, detailed protocol at `de73273`, locked implementation at `8efebca`, frozen fits at `b01d5e2` and test results at `b934611`. The later clarification in the plan documents the already implemented BFS target. No model was retried or excluded.

The Apple M4 Pro CPU runs used Python 3.11.15, NumPy 2.4.6 and Apple Clang 21.0.0. The original fit driver took 22.37 s, evaluation 24.43 s and the separate audit using cached inputs 22.58 s. Each fit scored 4,946,555 ± 19,778 program–grid pairs. Search took 1.10 ± 0.07 s, stopping selection 0.83 ± 0.03 s and evaluation including interventions 1.99 ± 0.05 s per D1.7 fit. Driver totals also include data generation or loading, compilation and other setup. No GPU was used.

Use Python 3.11, the repository requirements, and a C++17 compiler supporting unsigned 128-bit integers. Run from the repository root. The drivers refuse to replace saved records. The audit and replay use the published fits and scores. Refitting independently can be done in the same checkout.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m unittest discover -s code/tests -v
python -m pytest code/tests -q
python -m scripts.d17.fit --out "$out/fits.json" --cache "$out/arrays"
python -m scripts.d17.evaluate --fits "$out/fits.json" --out "$out/transfer.json" --cache "$out/arrays"
python -m scripts.d17.audit --out "$out/audit.json" --cache "$out/arrays"
python -m scripts.d17.replay --out "$out/replay.html" --cache "$out/arrays"
```

Array digests can be checked directly. Runtime fields and the digest of the entire fit file can vary across runs.
