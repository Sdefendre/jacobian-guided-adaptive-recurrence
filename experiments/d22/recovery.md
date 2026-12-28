# Packed run recovery

The first [packed protocol](packed-protocol.md) failed at fit 110204 with error code 4 on `e0ea0a0`. The incoming list exceeded 256 cells. [Three completed fits](overflow.json) are preserved as an invalid run. The remaining measurements were never completed.

Remeasure all eight paired fits under a new rule. If an incoming list or queue overflows, discard the entire launch. Run that full batch on the already checked single-owner GPU implementation. Charge both commands and the intervening host work, and record the rejected indices and GPU times. Fail on any other error. Compute column counts from the accepted prediction, with all attempts included in latency. Use the same second set, frozen weights and decisions. No clipping or selective reruns. This is a recovery experiment on seen cases.
