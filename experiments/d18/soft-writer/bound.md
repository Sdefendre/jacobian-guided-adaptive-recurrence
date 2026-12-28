# Why these particular weights work

This is a post-fit analysis of the eight noise-trained checkpoints in [fits.json](fits.json). It uses no reference paths. The [checker](../../../code/scripts/d18/soft_certificate.py) verifies the inequalities below with rational arithmetic on the saved weights. The argument applies to the mathematical evaluation rule in [the protocol](protocol.md) with the wave run to completion and at least one routing step per floor cell available. It assumes a static, unweighted four-neighbor grid with a wall border and distinct, connected endpoints. The executable tests are separate checks of floating-point behavior.

**Claim.** For these checkpoints, hard decoding selects the reference path regardless of grid size. In the continuous model with noise off, the threshold mask is also the reference path on every such grid with at most 10,000 floor cells. The second statement covers the full interior of a bordered 101×101 grid. The bound on size is sufficient, and no failure beyond it is implied.

## Hard decoding

Let d be a cell's graph distance to the goal. First arrival is in round d. Every predecessor at that round has the same symbol by induction, so averaging cannot change it. Every saved noisy writer has a unique maximum in column (i + 1) mod 3 of row i. Starting with symbol 0, the cell therefore stores d mod 3.

Grid edges switch checkerboard color, so adjacent distances have opposite parity. They differ by at most one, hence by exactly one. At every non-goal cell at least one move decreases d. With S = W − Wᵀ, check each row i using indices modulo three. Even after subtracting the largest possible compass disadvantage, S[i,i−1] − S[i,i+1] − (max b − min b) is above 4.31 in every fit. A closer neighbor always beats a farther one. Between closer neighbors the pair score is identical, and the bias decreases strictly in north, south, west, east order. The resulting shortest route is the lexicographically first one in that order, exactly the route chosen by the repository's [FIFO BFS](../../../code/jgar/maze.py). Goal absorption ends the route.

## Continuous probabilities

The following conservative bounds hold simultaneously across all eight checkpoints.

1. Each row's winning writer logit has a gap of at least 5.7. At temperature 0.18 the unwanted mass in that row is at most 2 exp(−31) < 2 × 10⁻¹³. After at most 10,000 applications, each state has mass at most ε = 2 × 10⁻⁹ outside its hard symbol, by a union bound. Its L1 distance from the corresponding basis vector is at most 2ε.
2. Every entry of S has absolute value below 7. Replacing the two basis vectors in a bilinear score by their probability vectors changes it by at most 4 × 7 × ε, using a telescoping difference and the unit L1 norms. For two competing moves, double that error. The smaller of the hard descent margin and adjacent compass gaps is at least 1.157. The continuous winning move still leads by more than 1.15.
3. At routing temperature 0.1 the total probability assigned to the at most three other moves is below 3 exp(−11.5) < 3/90,000. Even on a route of 10,000 moves, the mass that never deviates from the canonical route therefore exceeds 1 − 10,000 × 3/90,000 = 2/3. The checker bounds the two exponentials from below by their positive Taylor sums through order 60.
4. At its arrival time every canonical cell receives more than half the starting mass. Off-route cells can only receive the remaining fraction, including after the main mass is absorbed at the goal. Thresholding each cell's peak at 0.5 therefore gives the exact mask. No independence assumption is needed.

This explains the behavior of these learned weights. It does not prove that training will find such weights on a new seed, cover weighted or diagonal moves, or establish the correctness of every floating-point implementation.
