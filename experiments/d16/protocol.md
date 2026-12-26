# D1.6 protocol before the reported fits

## Development record

On an earlier 4,000-example pilot split, unrestricted independent categorical sampling for 100 updates produced one complete fit in six runs. Checking all link completions for one promising new pair of cell gates per update gave four complete fits in eight runs at 60 updates. Allowing up to eight such pairs gave eight in eight. These pilot runs informed this protocol and are excluded from reported scores.

## Training

Eight independent seeds 91601–91608 each use a new disjoint split generated with seed +100, balanced over 2–8 steps, 4,000 unique-solution 11×11 layouts per split. Filter duplicate layouts modulo rotations/reflections. Compare terminal masks only. Do not use route lengths or intermediate supervision for fitting.

Every walkable cell starts with two zero bits. Every directed port starts with two zero bits. Cell bit zero is the path output. Each of the four gates chooses one local input (start, goal or either cell bit), a second input, an operation (AND, OR or either direction of AND NOT), and whether to OR the old bit into the result. The second input for cells is any neighboring cell bit or incoming link bit, aggregated by OR for each channel. For links it is either adjacent cell bit or either stored link bit in that direction. All updates are synchronous. Walls are zero. Omit retained gates that also use their own old bit directly. This gives 112 choices per gate, 157,351,936 programs. Both link slots have identical privileges.

Use Adam at 0.5 on four sets of 112 choice logits initialized with Gaussian noise of scale 0.1. Sample 8,192 programs per round from 45% current softmax and 55% uniform. Evaluate terminal F1 after 32 updates on 16 random training cases. Use inverse-frequency credit for exact matches, weighted by the square of one plus the number solved. If none match, use normalized F1 to power 16. If a program solves all 16, credit only full-batch fits. Rank by mean exact plus mean F1. Among the top 1,024 try up to eight distinct previously untested cell pairs. Enumerate the 12,544 link pairs conditionally and reject in blocks as soon as a wrong answer is found. Keep the first whole-training fit, breaking ties by enumeration order. Check direct full-batch proposals first, in sampling order. Stop at 128 rounds. Report failures using the final argmax. No restarts or seed selection.

A matched nonadaptive control freezes the initial sampling distribution. Keep the same maximum budget, within-round ranking, link enumeration and data. Report the entire search cost, including repeated draws. This compares two proposal mechanisms. It cannot establish an advantage over all possible search strategies.

## Learning to stop

Given a fitted program, train a separate rule on the same training split. Consider the two cell bits and, for each link channel, whether any outgoing bit is on. No access to tokens, coordinates, problem size, distance, clock, or reference mask at inference. Each feature can be required, forbidden or ignored. Stop on the first update with a matching walkable cell. Choose among the 80 nonempty conditions by most exact predictions at their own stops within 32 updates, then fewest total updates (no event costs the budget and is a miss), fewest literals and deterministic order. Only the final answer supervises a candidate. Include an equally sized residual_only family using changes of the four registers and a random_probe null with independent noise matching the four training marginal activation rates. The latter simulates independent thresholded Gaussian bits via their equivalent Bernoulli law. No Jacobian, JVP or FD evaluations. These are discrete controls, not the paper's continuous JGAR architecture.

## Locked transfer

Generate the test set after all fits. Use DFS and Prim trees (seeds 91901, 91902), 128 per group, random distinct endpoints, no length filtering. Compare first signal against unchanged full state, each at a ceiling of 3 × area + 4. A missing signal is a failure. Report the fixed 404-step score and reset interventions at that same cutoff, shortest-route unions and single-path failures on ties, per-seed timing and mean ± sample standard deviation. The headline criterion in plan.md applies to the learned policy under each of the eight primary runs, with identical test cases shared across fits.

## Implementation details

The first-event controls use seed +200 for training noise and seed +300 or +400 for DFS or Prim noise. Score a missed event as zero accuracy and charge the whole cap. An unchanged state allows copying its mask forward for the fixed and random policies while charging their scheduled tick. Convergence is the first unchanged update across every cell and directed port. Clamp cell one, port zero, port one, or both port channels separately to zero after each update and read at 404. The challenge enumerates all binary 3×3 layouts with all ordered distinct walkable endpoints. Score the signal against the shortest-path union, check for a valid single path on ties, and count false signals on disconnected pairs. Record equality to 3d + 1 as a diagnostic motivated by development runs. The simulator never receives d.
