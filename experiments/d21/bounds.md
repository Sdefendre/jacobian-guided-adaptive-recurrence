# Why the route survives repeated ties

The [checker](../../code/scripts/d21/certificate.py) verifies sufficient inequalities for these eight frozen sets of weights using rational arithmetic. The [JSON](certificate.json) reports rounded bounds. The path argument and the strip were proposed before fitting. Tightening the mass bound from 0.85 to 0.87 and checking the learned logits are additional analysis after fitting.

## Claim and assumptions

Consider any finite rectangular four-neighbor unit grid with walls, a wall border and two distinct connected endpoints. Use D2.1's synchronous first-arrival symbols and the frozen weights interpreted as exact binary64 values. Use the mathematical update at temperature 0.24 with exact real arithmetic. Then, for each of the eight paired fits,

* both nonlinear rules keep at least 87% of the mass on the current canonical cell and yield exactly the canonical shortest-path mask at tick 2d + 1, for any finite distance d,
* the fixed rule, learned stay gate and learned lookahead stop at that tick for both nonlinear rules, and
* the learned directional JVP gate also stops there with 85% sharpening and a 15% linear component.

These are sufficient conditions on a specific model. They exclude floating-point rounding, implementation size limits, other graph topologies, other parameters and the 0.40 diagnostic. The argument covers the derivative of the mass step only. The discrete wave is held fixed when probing.

## Local probabilities

The wave starts at the goal at tick 1. A cell at distance k is first labeled at tick k + 1. Its label follows from the three-cycle applied k times to the initial symbol. A four-neighbor grid is bipartite, so each open neighbor differs in distance by exactly one. All incoming first arrivals give the same symbol. The canonical route follows the first closer neighbor in north, south, west, east order, matching the reference breadth-first traversal's choice among equal paths.

The start holds unit mass until its label is available. From then on, every closer neighbor of each successive canonical cell is labeled in the old field. The same is true of the next cell when taking a lookahead in that field. Treat a missing or still blank neighbor as absent. Enumerate all three symbols and all patterns of closer, absent and farther neighbors with at least one closer neighbor. Add the patterns with no closer neighbor at the goal. That gives 211 contexts per route, including some that cannot occur. The canonical action at the goal is stay.

For a winning logit gap x > 0, bound exp(−x/T) from above by the reciprocal of the Taylor sum for exp(x/T) through degree 24. Summing these upper bounds gives a lower bound on the winning softmax probability. Every context passes **p = 0.855**. At distances 0, 1 and 2 there is a stronger bound **c = 0.99**. At distance one only the goal is closer. At distance two there is either one closer neighbor or two perpendicular closer neighbors, since both must touch the same goal. This check includes every possible farther-neighbor pattern.

## Mass and the final two moves

Let P be the current column-stochastic transport. Write z = Ph, Q(z) = z²/(zᵀz) and y = (1−b)z + b Q(z), with squares elementwise. For any cell receiving at least v mass in z, its new mass is at least

    L(v) = (1−b)v + b v² / (v² + (1−v)²).

The sum of squared competitors is largest if one competitor holds the rest. L is increasing on [0,1]. Put a = 0.87 and r = ap. For b = 0.85 and b = 1, L(r) ≥ a. Induct from unit mass. Each tick moves the majority to the next canonical cell. No other cell can exceed the marking threshold of 0.5. The d moves start on tick d + 2 and finish at 2d + 1.

The penultimate and final masses are at least H = L(ac) and G = L(Hc). A one-move path starts with mass 1 ≥ H. Write D = H + G − 1. For successive distributions peaking at different cells with masses at least h₀ and y₀, both peak coordinates change by at least h₀ + y₀ − 1 in absolute value. Thus displacement is at least √2(2a−1) during motion and √2 D on arrival. Its upper bound is √2. These bounds also apply to the two-tick maximum on arrival, because it includes the current displacement.

## Stopping inequalities

Before motion, the state norm is one and all other non-bias features vanish. On each moving tick before arrival, the expected probability of moving under y is at least r. On arrival it is at most 1−Gc. This proves the fixed rule with its two 0.5 thresholds. The lookahead ratio is at least 2a−1 before arrival and at most (1−min(G,L(Gc)))/D upon arrival. For the upper bound, two probability vectors sharing m mass on a cell differ in Euclidean norm by at most √2(1−m).

For the JVP write s = ‖y−h‖, v = Py−z, S = zᵀz. During motion s exceeds the normalization floor. The probe equals

    ‖(1−b)v + b DQ(z)v‖ / s
    [DQ(z)v]ᵢ = (2zᵢ / S) (vᵢ − zᵢ (zᵀv) / S).

**Before arrival**, z has mass at least r on the current destination and Py has at least r on its successor. Thus zᵀv ≤ −r(2r−1) + (1−r)² < 0. The successor is two moves from the old canonical cell and can receive at most 1−a directly in z. On that coordinate v is at least r−(1−a), and the derivative of Q has a nonnegative component. The JVP norm is therefore at least (1−b)(r−(1−a))/√2.

**On arrival**, z and Py each have at least 1−e = c min(H,G) at the goal. Thus ‖v‖∞ ≤ e, ‖v‖₂ ≤ √2 e, |zᵀv| ≤ e and S ≥ B = (1−e)². Summing absolute derivative components outside the goal gives at most 2e²(1+e/B)/B. The derivative sums to zero, so including the goal multiplies that bound by at most √2 in Euclidean norm. Dividing by the displacement lower bound gives a JVP upper bound of

    ((1−b)e + 2b e²(1+e/B)/B) / D.

Finally, the checker substitutes these bounds into each fitted affine gate. For nonnegative state, displacement and history coefficients and nonpositive probe weights, it bounds the nonterminal logit above using state feature 0, both motion features √2 and the probe lower bound. It bounds the arrival logit below using state feature G−1, both motion features √2 D and the probe upper bound. It checks strictly negative waiting and moving upper bounds and strictly positive arrival lower bounds. The mixed JVP gates have worst pre-arrival moving upper bound −0.606 and worst arrival lower bound +2.435 (rounded). The full-sharpening JVP gates fall outside these sign conditions and empirically stop late.

## Why linear transport can fail on the strip

On the two-column strip the right column's bottom corner belongs to the required path. To reach it at the first possible tick after movement starts requires 2,048 consecutive south moves. West is also closer at each step. Those two actions share a symbol score. The south–west compass gap divided by 0.24 is at most 7.7 in every route. The checker bounds exp(7.7) below 2,300 by summing 32 degrees and bounding the remaining positive terms geometrically. Therefore the corner mass is at most (2300/2301)²⁰⁴⁸ < 0.411 for linear transport.

There is **one more tick** before the deadline. Reaching that corner at the later tick requires 2,048 south moves and exactly one stay. No horizontal or north detour fits. For each of the 2,049 possible positions of the stay, the checker bounds its probability using the smallest applicable south or west logit against the zero stay logit. The sum is below 0.0002 for every model. Earlier visits are impossible. The running peak never reaches 0.5 by the deadline, regardless of the stopping controller. This counterexample uses temperature 0.24 and says nothing about the frequency of such cases on the random generator.
