# Separate exploratory test · Is density a room detector?

We identified this issue after examining the first session and the six small layout sets, while the second session was running. Each small room maze has 809 open cells. Every other maze has at most 762. On the original balanced workload Dense8 sends exactly the room mazes to Metal. This study checks sensitivity to that mixture and to ordering. It cannot change the [primary decision](protocol.md).

Use one separate session with the frozen scorer, all eight fits and all eight strategies. No tuning. Reuse F and G so we can change the small-grid population in a controlled way. Keep the 128 large mazes from F unchanged throughout. Apply these four conditions to the 2,048 small grids.

1. **Ordered** uses F in its original order.
2. **Shuffled** uses the same F mazes permuted with NumPy default_rng seed 126901.
3. **No rooms** replaces F's 512 room slots with the first 256 islands and first 256 slalom mazes from G, alternated. Apply the same permutation. The batch now contains 768 islands, 768 slalom mazes and 512 forks.
4. **Half rooms** replaces the first 256 islands and first 256 slalom mazes in F with G's 512 room mazes. Apply the same permutation. The batch now contains 1,024 rooms, 256 islands, 256 slalom mazes and 512 forks.

Rotate the four conditions by fit position in ascending seed order. Use the first four balanced timing blocks of each fit from session 1. Retain the same load wait, warmup, exact mask, tick and device checks and charge full ordering and dispatch inside each call. The external permutation defines input order, before timing. Keep all observations.

Report the mean and sample SD of per-fit medians, 10% pass counts against the faster CPU control and against Tail8, outright winners and the selected GPU composition. This reuses mazes and fits. Changing the mixture also changes computational difficulty. Treat this as a sensitivity check on these inputs only.
