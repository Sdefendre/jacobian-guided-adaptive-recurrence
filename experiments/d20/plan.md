# D2.0 · Can a Jacobian tell when a soft maze path is complete?

D1.9 could inspect symbols around a hard moving token. Remove the single-move constraint and all local symbol inputs to the stopping controller. Transport probability mass over the grid and accumulate peak occupancy as the output. Retain the learned D1.9 refit routes, a first-arrival symbol field and synchronous local communication. There is no supplied absorbing goal. The controller sees global quantities only.

Test a detached directional Jacobian–vector product of the actual mass recurrence. Compare matched residual-only and Gaussian random-probe controllers, a residual-operator probe and an explicit one-step lookahead. Use all eight refits and new short splits, with no transfer selection. Check the optimized probe against the repository's PyTorch JVP implementation. Report exact whole paths, earliest correct stops, timeouts, rounds, probe calls and cost.

Three claims are separate. **Transfer** requires perfect, timely solutions on all new panels for every fit of the primary method. **Timing information** requires an improvement over both matched controls on the same routes. **Efficiency** requires a win after charging for probes against strong alternatives. A Jacobian of a linear transport can be equivalent to a lookahead. A timing win alone cannot establish a unique Jacobian advantage. This is a structured maze experiment, separate from the original paper's confirmatory studies.

Publish the protocol and implementation before official fits, then freeze all gates before generating the new test data. Keep failures and label exploratory checks.
