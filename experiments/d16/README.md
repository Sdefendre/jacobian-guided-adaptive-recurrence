# D1.6 · Learning what to remember and when to stop

**All eight fits solved all 256 unseen 101×101 tree mazes.** Each fit learned from 4,000 short 11×11 examples with a final path mask as the only target. Each also learned when its answer was complete. Stopping saved 12.64 ± 0.02% of recurrent updates versus waiting for the entire state to settle, at identical exact accuracy. Most individual mazes saved only one update. A smaller group with unfinished exploration accounts for most of the benefit.

The [advance criterion](plan.md) passed on both maze families in every run. **Freezing the sampling distribution also worked in all eight runs.** Both arms use answer-guided ranking and exhaustive search over conditional link choices. We have no evidence here that gradient updates to the sampler are needed. This discrete program search does not test the paper's Jacobian hypothesis.

[Protocol](protocol.md) · [Mechanism and timing argument](mechanism.md) · [Standalone replay](replay.html) · [Fits](fits.json) · [Transfer](transfer.json) · [Follow-up audit](audit.json)

## What changed from the earlier maze work

Earlier experiments supplied predecessor and message roles, seeded a reached bit, and specified the endpoint to check for completion. Here two cell bits and two bits per directed port all start at zero. Four gates choose what to read, how to combine it, and whether to retain the output. A separate selection over 80 conditions uses the same answers to choose the first local event that should stop the entire grid. It has no endpoint input, clock, distances or target masks at inference.

The designer still supplies a binary gate language, four-neighbor communication, directional storage, synchronous updates, endpoint tokens, wall gating, a designated output bit and a global OR for stopping. Prior maze results informed those choices. The result demonstrates discovery of **roles within that design**. It leaves open how to learn the storage architecture itself.

## Locked transfer results

The 128 depth-first (DFS) and 128 randomized Prim examples each use two random distinct open cells. No length filter was applied. Training routes were 2–8 moves. Test routes were 12–2,704 on DFS and 11–292 on Prim. The panel is shared across all fits, so there are 256 distinct test mazes. The unit of success is an exact match of the entire mask, including both endpoints.

| Adaptive search, eight fits | DFS exact /128 | Prim exact /128 | Overall exact | Updates per maze |
|---|---:|---:|---:|---:|
| Learned first event | 128 | 128 | 100 ± 0% | 1,335.72 ± 0.00 |
| Full-state convergence | 128 | 128 | 100 ± 0% | 1,528.96 ± 0.32 |
| Fixed 404 | 11 | 78 | 34.77 ± 0% | 404 ± 0 |
| Local change condition (residual_only) | 0 | 0 | 0 ± 0% | 1 ± 0 |
| Independent noise (random_probe) | 0 | 0 | 0 ± 0% | 1.003 ± 0.003 |

Values are means ± sample SD across fits. Counts were identical across fits. Full-state convergence is the strong global change baseline. The two local controls are restricted to an existential condition at one cell. The local change family could find no successful training condition and broke ties in favor of the earliest stop. The random family matched marginal activation rates, but on a large grid some cell almost always fired immediately. These controls have no JVP or finite-difference costs. They address a narrower question than the continuous JGAR baselines.

Every learned stop was earlier than convergence. Relative savings were 13.93 ± 0.01% on DFS and 3.83 ± 0.07% on Prim. On 180 or 181 of 256 cases, depending on which endpoint was used for exploration, the gap was one update. The maximum was 1,942. Savings are calculated from total steps within each run. The shared evaluator measures multiple policies together. The wall-clock benefit of early stopping remains unmeasured.

## What the search found

Seven distinct gate encodings across eight primary fits implement the same process up to swapping endpoints, swapping link slots and redundant retention flags. A wave records directions toward an earlier layer. The other endpoint sends a mark back along those directions. The selected stop occurs when a cell is both reached and marked with no stored direction. Among reached cells only the source satisfies the last condition. All 16 fitted programs and stop conditions passed the [equation check](../../code/scripts/d16/audit.py).

For endpoints separated by d moves, the first event came at **3d + 1** in every connected example. This timing explains why 404 updates solved only paths up to 134 moves. An independent graph traversal verified both the first-event tick and the first unchanged tick on all 4,096 fit–maze combinations. See the [derivation](mechanism.md). No route length is passed to the simulator.

* **Preplanned interventions.** At update 404, clearing either link slot, both link slots, or the exploration cell bit on every update reduced the intact 89/256 score to 0/256 in every primary fit.
* **Follow-up interventions.** Removing only the directed retention flag gave 0/256 at the signal and at convergence. Signals still fired on all 256. Disabling both optional cell retention flags preserved 256/256 in all eight fits. This isolates persistent directional memory in these solutions.
* **Exhaustive 3×3 grids.** Every fit solved 5,792/5,792 unique-path cases and gave no false signal in 2,424 disconnected cases within 31 ticks. Silence is not a learned declaration that no path exists. On 1,000 tied cases all fits returned the union of shortest paths, with 0/1,000 valid single routes.
* **Follow-up extremes.** All eight primary fits solved a 4,998-move corridor at update 14,995. Between opposite corners of an open 101×101 grid all marked 10,201 cells at update 601. A single shortest route needs only 201 cells.

## Search budget and reproducibility

The [development runs and locked protocol](protocol.md) document two less successful pilot designs. The reported study used all seeds 91601–91608, with no discarded fits or retries. Both arms found every solution through conditional enumeration. Neither produced a winning direct sample first. Each arm kept the same cap of 128 rounds and stopped at its first complete fit. Frozen means no distribution updates. Within-round ranking, rejection and conditional enumeration still use training answers.

A packaging audit regenerated all 32,000 official training layouts and confirmed that they are distinct up to rotation and reflection. The earlier 4,000-example development set was sampled separately, without excluding its layouts from subsequent training. Of those layouts, 581 also occur in official training, with only one matching the ordered endpoints as well. The pilot therefore provides no independent validation. The larger 101×101 transfer panel was generated only after freezing the fits. The pilot array SHA-256 is `2578eb7e016d33c13a05283ccc47dac3073afabf06852049799146193ca54b28`.

| Per fit, mean ± sample SD | Adaptive | Frozen |
|---|---:|---:|
| Training masks at learned stop | 4,000 ± 0 | 4,000 ± 0 |
| Transfer masks at learned stop | 256 ± 0 | 256 ± 0 |
| Updates per transfer case at convergence | 1,528.96 ± 0.32 | 1,528.70 ± 0.36 |
| Search rounds | 36.6 ± 10.7 | 30.4 ± 24.6 |
| Direct samples | 300,032 ± 87,350 | 248,832 ± 201,755 |
| Conditional link completions | 3,628,352 ± 1,081,297 | 2,990,176 ± 2,469,124 |
| Program–grid scores during search | 8,526,657 ± 2,504,873 | 7,050,357 ± 5,731,462 |
| Search seconds | 2.16 ± 0.74 | 1.49 ± 1.18 |
| Stop fitting seconds | 0.255 ± 0.004 | 0.255 ± 0.004 |

Across both arms, fitting took 37.74 s, locked evaluation 19.72 s and the separate follow-up audit 25.55 s. These local session times include data generation and compilation in each driver. They exclude package setup and development pilots. Search timing includes first-use initialization. Evaluation includes extra interventions for the adaptive arm only. Hardware was an Apple M4 Pro CPU with Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6 and Apple Clang 21.0.0. No GPU or paid API was used.

The plan was committed at `0f7cc0c`, the complete primary implementation at `3c95942`, all fitted programs at `55469b9` before generating the transfer panel, and primary results at `5684246`. Split hashes and exact gate indices are in the JSON files. Arrays are regenerated deterministically. Use Python 3.11, packages in `code/requirements.txt` and a C++17 compiler supporting unsigned 128-bit integers. From the repository root, use fresh paths because drivers refuse to replace results.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m unittest discover -s code/tests -v
python -m pytest code/tests -q
python -m scripts.d16.evaluate --out "$out/transfer.json"
python -m scripts.d16.audit --transfer "$out/transfer.json" --out "$out/audit.json"
python -m scripts.d16.replay --out "$out/replay.html"
# Optional independent refit and transfer
python -m scripts.d16.search --out "$out/fits.json"
python -m scripts.d16.evaluate --fits "$out/fits.json" --out "$out/refit-transfer.json"
```

The replay uses seed 91601 on DFS index 121, the longest DFS route. It records first activations from the independent NumPy simulator, checks monotonicity, checks the first signal and verifies the entire final mask. The saved times and hashes bind the original runs. Refitting on other numerical stacks may change sampling order, and wall times will differ.
