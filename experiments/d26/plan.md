# D2.6 · Can a shared batch beat eight CPU workers?

[D2.5](../d25/README.md) found a consistent benefit from overlapping CPU and GPU work with one CPU worker. At eight workers, the half-batch strategy won seven of eight fits in one session and none in the other. The layouts also changed between sessions.

Run two new sessions. In each, replay the same D and E inputs and include a new layout set unique to that session. Compare a coordinated CPU and Metal split with the published CPU8, an equally optimized CPU-only implementation and the previous hybrid controls. Charge all dispatch, input inspection and assembly. Use only the input tokens and frozen model at prediction time.

Publish the protocol and scorer before generating new panels. Report all paired timings and failures. Test the scheduling hypothesis separately from any claim about Jacobian features.
