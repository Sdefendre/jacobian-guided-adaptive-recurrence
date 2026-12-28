# Follow-up · One-move paths

This is a second experiment motivated by the [locked results](transfer.json) at `95ffed3`. All eight primary gates solved every maze but stopped one tick late on four one-move examples per fit. At first arrival on a one-move route there was no earlier motion. The fitted gate leans on the previous displacement. We hypothesize that the training support (2–8) left this case ambiguous. This cannot retroactively change the original decision.

## Intervention

Keep all prior layouts, split seeds, network weights for transport, optimizer, architecture, batches, step cost and decision threshold. In the first 2,000 training examples (unique routes) of each split, choose 250 indices without replacement with NumPy default_rng(split seed + 2800). At each of those indices, retain the start and draw a new goal uniformly from its walkable cardinal neighbors in north, south, west, east order. The new answer is the pair of endpoints. Retain all remaining examples. Refit all six gates from the original random initialization and freeze them before generating new panels. No tuning or restarts.

## Independent test

Repeat the [main protocol](protocol.md) with seeds 113201–113212, excluding all original D2.0 test layouts up to symmetry. Score **both** sets of frozen gates on the same new 864 cases. Require the exact same three decision criteria on the new fits, plus perfect earliest stops by the new directional JVP on a paired adjacency challenge. On that challenge change each of the 864 new mazes to have adjacent endpoints with the same neighbor sampler (seed 114201 + panel index). Report these separately since layouts are shared. Require the original gates to reproduce the delay on the challenge before attributing a rescue to the intervention.

For the new fits also evaluate all 864 cases at temperature 0.20 to check sensitivity to less concentrated mass. Include residual-only, random, residual JVP, lookahead and stay controls, compute costs and failures. This higher-temperature test is diagnostic. Rotate arm order as before and use a common new Gaussian stream for each comparison (seeds 115201 + 100 × split index + panel index). Log received calls, work and wall time. Summarize off-peak mass so the degree of soft routing is visible.
