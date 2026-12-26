# Locked D1.7 protocol

## Rule family

The only state at a cell is a symbol q in 0…K and the output bit P. Both begin at zero and all updates use old state. Walls remain zero. Two independent choices of endpoint seed symbol 1 and set P respectively on tick one. Either can choose start or goal. Written symbols and marks persist. To write a blank symbol, take the smallest positive adjacent symbol and apply a learned table f with K entries in 0…K. With no positive neighbor the cell remains blank.

A marked cell with a positive symbol can mark adjacent cells with positive symbols. An arbitrary learned K×K Boolean table indexed by sender and recipient determines eligibility. A program either marks all eligible neighbors, or the first eligible one under a learned permutation of north, south, west and east. An already marked neighbor can still win. No direction is saved between ticks. Within a tick the local choice may use compass orientation. The training target is the mask returned by the existing repository BFS. Its ordering is absent from the learner. A separate scorer checks any valid single shortest path without reference to ordering.

For each K in 1, 2, 3 enumerate 4 × (K+1)^K × 2^(K²) × 25 programs. This counts syntactic programs, including equivalent tables. Reject on any incorrect 32-tick terminal mask. First filter on the unique-path half, then the tied half, reporting counts after each. Pick the smallest K with a full fit, then the fewest granted pairs, then a uniform seeded draw among ties. Record failure if no consistent program exists. A negative result at a given K applies to this grammar and terminal criterion only. No gradient, reward for speed during program fitting, distance labels, step targets or teacher traces.

## Splits and first-event selection

Seeds 91701–91708 each get 2,000 unique and 2,000 tied short examples. Use 11×11 randomized depth-first mazes with extra openings, lengths 2–8 balanced within each half, and exclude repeated wall layouts modulo square symmetries across all eight splits. Use training generator seed +100 for unique examples and +1100 for ties. Use seed +200 for noise. Preserve the chosen program and policy before generating large test cases.

Select a stop independently from terminal answers on those same examples. Test 728 nonempty conjunctions of six ternary requirements (ignore, require off, require on) over P, low and high bits of q, and presence of each positive symbol 1, 2, 3 in adjacent cells. Trigger on the first tick with a matching walkable cell. Rank by most exact masks at that event, fewest total ticks, fewest literals, then lexicographic order with ignore first. Missing events count as wrong and cost the cap. Controls use the same family over XOR changes of the features (residual_only) and independent marginal-matched thresholded noise (random_probe). No JVP or finite-difference calls. Full-state convergence is the first unchanged tick. Also report tick 404.

## Evaluation

After freezing, generate 128 DFS trees, 128 Prim trees and 128 braided DFS grids with multiple shortest routes, all 101×101, seeds 93701, 93702 and 93703. Random distinct endpoints without distance filtering. For the last panel condition on a tie only. Exclude repeated layouts. Use a ceiling of three times the area plus four, test noise seeds +300, +400 and +500. Score the first adaptive D1.6 fit unchanged on these same panels. Compare convergence masks after forcing broadcast, reversing the priority, or collapsing all positive symbols to 1. These comparisons isolate routing from the stop condition. Report all eight primary fits on all panels and the [planned challenges](plan.md). The check for minimal K concerns exact training consistency, without a claim about the best approximate program.
