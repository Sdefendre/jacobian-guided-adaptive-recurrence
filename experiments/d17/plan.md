# D1.7 · Can a maze solver forget directions and still resolve ties?

D1.6 learned what to store in two directed registers per neighbor. Erasing the retained direction broke all 256 large cases. With several equally short routes, the solver returned their union. This experiment asks whether final answers on short mazes can instead teach a compact cell representation, a single-route choice and a completion signal. The experimenter knows the earlier algorithms and designed the search family with possible solutions in mind.

## Decision before fitting

Require every one of eight fits to exceed 90% **exact whole-mask agreement** separately on each fresh 101×101 panel of 128 DFS trees, 128 Prim trees and 128 braided mazes with tied shortest paths. Require no loss of exact matches and fewer mean updates than waiting for unchanged state on the combined panel. Use a separate independent check for *any* valid single shortest route. A union on a tie fails both tests.

Also report exact transfer on every connected ordered pair on every binary 3×3 grid, silence on disconnected pairs, a winding 4,998-move corridor and open opposite corners. Compare the first frozen D1.6 fit on the same large panels. Keep speed claims in recurrent steps separate from implementation runtime.

## What is allowed

There are **no persistent edge, port, predecessor, message or direction registers**. The only dynamic state at each walkable cell is a blank-initialized categorical symbol and a binary mask bit. No coordinates, size, clock, distance or path labels are available at inference. Test one through three nonblank symbols. Search all symbol update tables, symbol-pair permissions, endpoint roles and choices of broadcasting or selecting one neighbor in a learned fixed priority order. The compass order of the four neighbor inputs is observable. Some source of asymmetry is necessary for choosing one of two mirror-image routes. The architecture still supplies write-once storage, local communication, a finite rule family and global detection of a local stop event.

Only 11×11 terminal answers for paths of 2–8 moves may supervise fitting. Include tied examples. No trajectory targets or D1.6 weights enter the search. Before generating test mazes, publish the fits, including failures. Freeze the detailed protocol and primary implementation before fitting. Report exact search counts by memory size, ablations of memory and tie choices, local change and noise stopping controls, timings and mean ± sample SD. All fits use the same test cases. This is a discrete program search with no Jacobian probe.

## Clarification added after evaluation

The [detailed protocol](protocol.md) committed at `de73273` before fitting specifies the repository BFS as the exact target. On **all** grids, including the 3×3 challenge, compare the complete mask against the first shortest route found from start to goal by a FIFO queue, marking cells seen on insertion and visiting north, south, west, east in that order. Include both endpoints. For instance, going from the upper left to the lower right of an open 2×2 square, south then east scores both exact and valid. East then south scores valid only. The four-cell union scores neither. This note makes the existing implementation explicit and changes no labels, criteria or scores.
