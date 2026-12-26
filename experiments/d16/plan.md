# D1.6 • Can short maze answers teach both memory and stopping?

## Question

Can an answer-only program learner choose what to store and when to stop without an explicit predecessor register, a special return wire, a preloaded start bit, or a manually selected start-mark stopping test? This extends local exploratory maze work. Earlier solutions and their limitations are known to the experimenter.

## Boundaries

Use blank cell and directed-link registers. The two channels of each type must have the same input choices. No channel is designated as the predecessor, outbound message or exploration frontier. A mask readout is specified by the task. Programs may choose inputs, logical updates and retention. The architecture still supplies four-neighbor connectivity, binary state, wall gating, endpoints and an operator language. This tests the roles learned within that architecture. It does not claim invention of a memory substrate.

Fit on 11×11 grids with unique shortest paths of 2–8 moves. Use only terminal whole-path masks for supervision. Fit a stopping policy with accuracy and computation cost, without distances, step labels, teacher trajectories, earlier weights or access to test data. Include memory interventions, matched nonadaptive search and stopping controls. This is a discrete experiment without a Jacobian probe. Report recurrent steps and wall time, with no claim about Jacobian sensitivity.

## Decision before fitting

Require over 90% exact whole-mask accuracy in each of eight independent runs on fresh 101×101 mazes with random endpoints and no distance filter. Use 128 depth-first and 128 randomized Prim spanning trees. Require the selected stopping policy to finish earlier on average than full-state convergence without reducing exact accuracy. Report results at 404 steps separately. Test ties and the limits of stopping separately. Eight fits on the same panel do not create eight independent panels.

Exploratory development may use separate short mazes. Freeze the detailed protocol, data seeds, controls and implementation before the eight reported fits. Freeze fitted programs and stopping decisions before generating the test panel. Report failed runs, uncertainty, resources and the distinction between proposed and verified behavior.
