# What the fitted programs do

This analysis concerns the programs in [fits.json](fits.json). It uses distinct endpoints on undirected, unweighted four-neighbor grids with synchronous updates. The roles below were assigned **after** search. The [fitting code](../../code/scripts/d16/search.py) indexes channels by number.

## Decoding

A gate is encoded as [local, second, operation, retain]. Local input order is start, goal, cell 0, cell 1. The second input order is cell 0, cell 1, link 0, link 1. Cell gates aggregate neighboring cells and incoming links. Link gates read the neighbor and the old outgoing link for that direction. Operations 0 through 3 mean AND, OR, left AND NOT right, right AND NOT left. Retain means OR with the previous output. Stop conditions test cell 0, cell 1, any outgoing link 0, any outgoing link 1 in that order. A negative entry ignores a field.

In every fit the roles can be named as follows. Call one endpoint A and the other B. Let V be cell 1, P be cell 0 (the answer), D be one directed bit, and M be the other. The following equations omit wall gating. Parenthesized terms are optional across fits.

* V′(u) = A(u) OR any neighbor V (OR V(u)).
* D′(u,v) = D(u,v) OR (V(v) AND NOT V(u)).
* M′(u,v) = P(u) AND D(u,v).
* P′(u) = B(u) OR any incoming M (OR P(u)).

The learned stopping condition is **there exists a walkable cell with P and V and no outgoing D**. It does not inspect A or B. Both choices of endpoint orientation occur. The directed bits can also exchange roles. All dynamic state starts at zero.

## Why this is a completion signal

1. At tick 1 only A has V. A cell at distance k from A first has V at tick k + 1. It stays reached because the source is constant and every other reached cell has a permanently reached neighbor closer to A. This argument covers either choice of the V retention flag.
2. At the same update when a non-source cell first gets V, it writes D toward exactly its neighbors one move closer. Earlier, no neighbor had V. Later, the cell itself already has V and the stored directions persist. Thus among reached cells, A alone has no outgoing D.
3. P starts at B on tick 1. If the endpoints are distance d apart, B can first transmit on tick d + 2. Each transmission takes one tick to write M and one more to update the recipient's P. A marked cell stays marked, since B is constant, D persists, and a message, once sent, keeps being sent. This also explains why the optional P retention flag is redundant.
4. Each return hop marks exactly the preceding layer of the shortest-path union. All branches travel in parallel and all paths have d hops. The first P at A, hence the first learned signal, occurs at **d + 1 + 2d = 3d + 1**. Every required cell is marked by then and no cell outside that union can receive a message. Without a connection, B never gets V and cannot send a message back. The signal stays silent.

This explains the timing diagnostic and the failure on ties. Returning every shortest route is correct for a union target. A task requiring one selected route needs a way to choose among equal predecessors. The search provides no evidence of that ability.

## Follow-up after the primary evaluation

Check the fitted equations and signals directly against the saved gate encodings. Reconstruct the predicted convergence time from an independent graph traversal. The last outward update is at eccentricity(A) + 1 and the last return update is at 3d + 1. The first unchanged tick must therefore be max(eccentricity(A) + 1, 3d + 1) + 1. Also test removing only the directed retention flag, leaving transmission intact, and removing cell retention alone. Challenge the learned rules on a 4,998-move corridor and a fully open square. These are explanatory checks selected after inspecting transfer results. They do not enter the original criterion.
