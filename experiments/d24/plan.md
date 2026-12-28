# D2.4 · Can a dispatcher choose the right device before solving?

[D2.3](../d23/README.md) found a large gain from overlapping CPU and Metal. Its fastest configuration changed across sessions. A rule that looks at the winning time after the fact cannot guide a live request.

Build a dispatcher that uses workload size, available CPU capacity and measurements on separate calibration mazes. Charge its calibration, policy selection, dispatch, device work and complete output assembly. Compare with fixed CPU, Metal and hybrid policies on fresh mazes under both ordinary use and bounded CPU contention. Keep an equally optimized fixed CPU control to separate improvements in execution from improvements in selection.

Publish the protocol before collecting calibration timings and freeze the selected policies before generating test cases. Preserve every failure and compare per-fit results. The solver and learned stopping rule remain frozen. This is an execution study.
