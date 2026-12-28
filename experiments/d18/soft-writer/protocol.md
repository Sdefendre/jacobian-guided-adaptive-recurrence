# D1.8 extension · Can backpropagation alone learn the symbol cycle?

The [original experiment](../README.md) recovered programs by hill-climbing. Its straight-through network never left the blank program. This separate test of the [follow-up question](../followup.md) removes all discrete writer draws during fitting. It is distinct from the [two-orientation study](../gradient-protocol.md). The architecture supplies more information here, including which endpoint starts each phase and when to absorb the moving token.

## Development

On 512 short masks from seed 77221, an annealed soft writer fit every mask on 12/12 trials, yet 11 writers decoded to the identity. A lower, constant writer temperature with noise and a column-balance penalty fit all 512 masks and decoded to a three-cycle on 10/10 development seeds. This motivated the following test. No larger-grid measurements informed these settings. We know the D1.7 solution and the target convention.

## Architecture and training

Give the network a first-arrival wave from the goal, a three-component state and a unit mass starting at the start. The goal writes (1,0,0). An unreached floor cell reached by the wave averages the incoming states, multiplies by a shared row-stochastic matrix and latches forever. The matrix is row softmax of (A + sG)/0.18 for learned 3×3 logits A. G is independent standard Gumbel noise per example and entry, shared over space and time. No argmax, discrete proposal scoring, teacher path, distance, direction label or intermediate-state loss is used to train the network.

After the wave, each cell u scores reached neighbors v by q(u)ᵀ(W − Wᵀ)q(v) + b(direction). W is 3×3 and b has four entries in north, south, west, east order. The antisymmetry favors directed moves. A softmax splits mass across neighbors. Mass entering the goal is recorded and disappears on the next step. The predicted mask is peak mass per cell across time including time zero. Use ten rounds per phase in training, with no motion from unreached cells.

* Fit seeds 97201–97208 once each on 4,000 D1.7 training cases (half tied, 11×11, 2–8 moves). Exclude both development sizes at seed 77221 (256 and 2,000 per class) and reject repeated layouts up to grid symmetries across these eight splits. This study makes no claim of disjointness with other studies' training sets.
* Initialize A and W with independent normal entries of SD 0.3 and b with SD 0.02. CPU PyTorch, one thread, seed equal to split. Adam at 0.1, global gradient clip 2, 240 updates of 48 rows with replacement. At zero-based update i let t = max(0.2, 1 − i/240), s = clip(2t − 0.4, 0.1, 1), routing temperature = max(0.3, t). Minimize mean cellwise terminal binary cross entropy (positive weight five, correct probability floored at 1e−6) plus 0.05 times mean squared deviation of column sums of row-softmax(A) from one. This explicitly favors using all symbols.
* Match each fit with a no-noise control (s = 0) using identical initialization, random draws, batches and penalty. Keep only final weights. Freeze all 16 before generating transfer panels.

## Evaluation and decision

Use the D1.8 panel generator with fresh seeds 99501–99509 in side order 21, 31, 101 and family order DFS, Prim, tied. Share the nine panels across all fits, with 64 cases per smaller panel and 128 per large panel. Use a common layout exclusion set. Report whole-mask equality to the canonical BFS target, including ties.

At evaluation settle the wave and allow one move per floor cell. The **primary** readout keeps both matrices continuous with noise off, writer temperature 0.18, routing temperature 0.1 and threshold strictly above 0.5. For a trajectory to the goal carrying more than half the initial mass, its visited set is exactly the threshold mask. At each step every other position has less than half the mass, including all residual mass after absorption. This permits a probability bound with full propagation as fallback. The separate **hard** readout chooses the largest logit per writer row and the largest allowed move score (first index on ties). Check each readout independently on every seed, including failures.

Passing requires all eight fits to achieve 4,000/4,000 training masks, strictly above 90% exact separately for both d > 8 and d > 16 within each of six smaller panels, and strictly above 90% separately on all three 101×101 panels. Empty buckets fail. On 101×101 also test hard readout with constant symbols and with negated compass biases, reporting exact masks and validity of any shortest route. No restarts or transfer-based selection. The experiment addresses structured gradient learning. Wave propagation, endpoint roles, the three slots, absorption and a size-dependent budget are supplied. No learned stopping or Jacobian claim is tested.
