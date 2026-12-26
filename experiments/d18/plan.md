# D1.8 · Can gradient descent recover the D1.7 solver?

D1.7 enumerated 3,291,600 local programs and found 16 that matched every short training mask. Those programs then solved 384/384 unseen 101×101 mazes. No neural network was involved. This experiment asks whether the same answers are enough for **local** methods: random sampling, hill-climbing, a learned sampler, straight-through gradient descent through the D1.7 family, and an unrestricted neural cellular automaton.

The experimenter already knows a working program and designed the family. Development pilots used separate seeds (718xx) and are disclosed below. Official runs use new training seeds and, for discrete programs, the published D1.7 101×101 panels.

## Decision before fitting

A discrete method **passes** only if every one of eight independent fits:

1. Matches every training mask exactly (4,000/4,000) after at most 100,000 program evaluations, and
2. Then exceeds 90% exact whole-mask agreement on each frozen D1.7 101×101 panel (128 DFS, 128 Prim, 128 tied).

A neural cellular automaton **passes** only if every one of eight independent fits exceeds 90% exact agreement on unseen 21×21 and 31×31 mazes **whose shortest path is longer than 8**. Matching short routes on a larger grid is not enough. Those networks never see 101×101 labels. If a network passes the length test, score it on the D1.7 101×101 panels as a follow-up, not as a retry.

Straight-through training is scored by decoding its tables into a D1.7 program after the last update, then applying the discrete criteria. Capacity controls that start from a known solution are reported and cannot count as discovery.

## What is allowed

Training uses only 11×11 terminal answers for paths of 2–8 moves, half unique and half tied, as in D1.7. No distances, traces, Jacobian probes or D1.7 weights enter the learner except in the labelled capacity control.

The discrete arms search **K = 3** only. D1.7 already showed that one- and two-symbol programs in this family cannot fit the training set. The question here is whether local search or gradients can find a program that exhaustive search already proved exists.

Budget 100,000 scored programs per discrete fit, which is about 3% of the 3,276,800 three-symbol candidates. Report the first perfect hit and the number of evaluations. A method that needs the full enumeration has not beaten D1.7.

## Development pilots, not official scores

On Apple MPS, unrestricted neural CAs trained from the same short masks reached high training accuracy on routes of length ≤ 8 and copied that horizon onto larger grids. They scored 0 on routes longer than 8. A straight-through copy of the D1.7 simulator kept a correct program at 100% when initialized there, learned endpoint roles and compass priority when the tables were given, and never learned the write table or the 3×3 permission table from random initialization. Those runs used seeds 718xx and a 256-example subset. They do not replace the eight official fits.
