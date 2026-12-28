# D1.9 · Locked stopping experiment

See [the decision rule](plan.md). We know the D1.7 distance code and the D1.8 results. No D1.9 fits or development pilots preceded this protocol.

## Runs

Use D1.7 training splits 101901–101908, each with 2,000 unique and 2,000 tied shortest routes of 2–8 moves on 11×11 grids. Reject layout repeats across splits up to square symmetries and exclude D1.8 sampled training layouts and its seed 77221 development layouts. Each split has two arms.

* **Frozen** pairs in order with the eight sampled routes from [D1.8](../d18/flow.json), seeds 96101–96108. This isolates the stopping problem.
* **Refit** trains the D1.8 sampled writer and route from scratch with the unchanged recipe and the new split seed. Use that last checkpoint even on failure. Freeze routing, then fit the controller on the same short answers. Report the same decision separately.

No restarts or transfer selection. Report all 16 pairs. This is staged learning with hard route decisions.

## Recurrence

At tick one seed the wave at one endpoint and a marked token at the other, using the route network's endpoint choice. At every tick test the controller at the current token. Otherwise advance the first-arrival wave one layer and move the token simultaneously using only the old layer. A blank token cell waits. A labeled cell scores labeled neighbors with the D1.8 pair scores and compass biases. Stay wins against nonpositive moves. Marks accumulate. Staying, revisiting and wave exhaustion never terminate this execution. A timeout at 2 × side² + 1 ticks is scored as failure even if the mask is exact. Count the initial tick, and no extra check after a positive decision.

The controller has eight scalar weights. Its inputs are one-hot token symbol (including blank), three flags for the presence of each symbol among the four neighbors, and a bias. No action, incoming direction, memory of past steps, global pooling, endpoint identity, time or mask enters it. Halt if its logit is strictly positive.

## Objective

Roll out 20 ticks without stopping during training. For each tick t let C(t) be one if the accumulated mask equals the supplied terminal answer, zero otherwise. For logit z(t), the stopping probability p(t) is sigmoid(z(t)) times the product of all previous continue probabilities. Minimize the mean negative log of

    max(1e-30, sum over t of C(t) × p(t) × exp(−0.25 × (t−1))).

This rewards exact masks with a time cost. There are no halt-time targets, supplied intermediate paths or distance labels. A trajectory with no exact mask contributes constant loss. Group identical histories with frequency weights. Initialize eight CPU float64 weights from a normal distribution with SD 0.02 using the split seed. Adam at 0.12 for 400 full-batch updates. Use the final weights.

Fit a paired clock control by replacing the seven nonconstant features with Gaussian functions of the tick (centers 2, 5, 8, 11, 14, 17, 20 and width 3). Use the same seed and optimization. For a cutoff with no positive clock logit by tick 20, continue testing the clock through the safety cap.

## Transfer

After publishing the weights generate fresh panels with the D1.8 generator. Use seeds 102901–102912 in side order 21, 31, 101, 201 and family order DFS, Prim, tied, with 64, 64, 128, 32 cases per family respectively. Use a shared layout exclusion set. Replay D1.8's 768 fresh cases separately. Evaluate exact canonical masks. The earliest possible correct tick for this schedule is 2d + 1 for shortest distance d. The wave needs d steps to enable motion and the token then needs at least d moves. Use distances only for evaluation. Verify halt timing, early and late decisions and timeouts. An arm passes only if all eight fits meet [the rule](plan.md), including the 201×201 test.

Run the D1.8 full-wave then walk baseline on identical panels. On the fresh set also report the clock, a stop at tick 20, a supplied rule that halts when the token cell has a symbol and stay wins, and a disabled gate. Record both mask-only matches and matches with a real stop, even for timeouts. Compare rounds, matched wall times and spread across fits. Check all possible local observations for the learned three-cycles. Tests include simultaneous semantics and a timeout. No JVP or finite-difference probes. Savings from concurrency must be distinguished from the value of the gate.
