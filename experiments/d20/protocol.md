# D2.0 · Locked protocol

[Questions](plan.md) · [D1.9](../d19/README.md). We know the D1.9 hard action margins and chose the temperature in light of those margins. No D2.0 model fit or panel preceded this protocol. This is an exploratory maze study.

## Recurrence and information

Use all eight **refit** routes at seeds 101901–101908 in D1.9's fits.json. Discard their gates. Seed the same discrete symbol wave and put unit mass at the other endpoint at tick 1. Advance the wave and mass simultaneously using the old symbols. The column-stochastic matrix P scores a move from a labeled cell to each labeled neighbor by the frozen symbol-pair score plus compass bias. Include stay with score zero everywhere. Softmax these scores at 0.08. A cell with no available moves stays. All mass propagates, including off-path mass. No beam, sampling, pruning threshold, goal absorption or lookup of the correct route. Use float64. The output includes each cell whose running peak mass exceeds 0.5.

Starting on tick 2 let h be incoming mass, y = Ph, delta = y − h, and u = delta / max(norm(delta), 1e−6). All norms are Euclidean. The detached Jacobian concerns the actual linear mass step with the wave held fixed. It does not differentiate through the discrete wave. The gate sees five scalars including a bias. Use norm(y) − 1, norm(delta), the previous norm(delta) (zero initially), the following fourth feature and a constant one.

| Arm | Fourth feature |
|---|---|
| jgar (primary) | norm(Pu), directional JVP of F |
| residual_only | norm(delta)², no probe |
| random_probe | Independent Gaussian draws with the training mean and population SD of norm(Pu) |
| residual_jvp | norm(Pu − u), directional JVP of G = F − I |
| lookahead | norm(Py − y) / max(norm(delta), 1e−6), an extra forward with the same P |
| stay | One minus the probability of staying, averaged under y using the diagonal of P |

No gate sees the local symbol, endpoint indicators, maze size, time, target, distance or per-cell coordinates. The stay control gets a global statistic of the transport weights. Compare the implementation with PyTorch autograd on short trajectories. The affine identity Py − y = P delta predicts equivalence of the first and fifth features up to roundoff.

## Training

Use eight new D1.7 training splits 110201–110208 paired in order with the routes, each with 2,000 unique and 2,000 tied cases, side 11 and lengths 2–8. Reject duplicates under square symmetries across splits, including the D1.9 training rows, D1.8 sampled training rows and their development exclusions. Only the path mask supervises the gate. Record ungated rollouts through tick 20. Use D1.9's negative log of time-discounted probability of stopping with the exact mask, discount exp(−0.25) per tick. Shifting the first possible decision from tick 1 to 2 subtracts a constant from the loss on reachable cases.

Initialize each five-weight linear gate with identical independent normal entries at SD 0.02 using the split seed. Adam at 0.12 for 600 steps, 128 examples sampled with replacement per step using seed + 800. Same batches and initial weights for all arms. Generate a fixed independent noise realization per training example and tick using seed + 1800. Draw fresh noise on transfer from a separate stream. Optimize only on the short training rows. Keep the last weights. No retries or selection. Publish the full fits before generating transfer labels.

## Evaluation

Halt at the first strictly positive logit, with timeout at 2 × side² + 1 counted as failure. Use the D1.8 generator with seeds 111201–111212 in side order 21, 31, 101, 201 and DFS, Prim, tied order, 64, 64, 128, 32 cases per family respectively. Shared test set with distinct layouts. Report accuracy at any real stop, exact stops at the earliest physically possible tick (2d + 1 for distance d), early/late stops, timeouts and charged rounds. One probe or extra forward per post-initial tick in the relevant arms, even with zero tangent. Measure batched CPU time including online features, probes and decisions. Rotate arm order by seed and panel. Report actual timings, transport applications and the distinction between a sparse tangent and a forward. Separately test all gates without refitting at a warmer temperature of 0.20 on the same small panels. This tests sensitivity to the amount of mass splitting and has no role in the locked decisions.

1. **Transfer.** Every jgar fit must get 4,000/4,000 training masks and every fresh mask exactly at the earliest possible tick. No averaging away failures.
2. **Timing information.** Require that transfer result plus a gain of at least ten percentage points in earliest exact rate over each of residual_only and random_probe for every paired fit across the fresh panels. Also report the gain in ordinary exact rate, which may be zero.
3. **Unique efficiency advantage.** Require transfer, no loss of earliest exact accuracy and at least 10% lower summed fresh-panel latency than every other fully timely method in every fit. Require a fully timely comparator. Also report cost relative to the best ordinary exact control. A one-tick advantage can be expensive. Compare against both lookahead and stay before drawing any conclusion about the value of a JVP.

Log compute and report mean ± sample SD over eight paired fits. These cases test learned stopping on a specific soft transport, not the unrestricted JGAR hypothesis.
