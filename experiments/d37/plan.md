# D3.7 · Does a single calibration pair pay for itself?

[D3.6](../d36/README.md) found that a single pair of calibration requests would have made the same allocation choice on all 16 fits as three pairs. The estimated savings assumed that a shorter calibration left the timed calls unchanged.

Test the two-call dispatcher live against the six-call policy, Direct256 and a simple rule that always chooses 256 in the disputed range. Keep the natural 192/192 latency target, the original Flex8 and FixedAxes controls and the full price of each decision. Use fresh layouts, rotate the starting fit and give the two calibration lengths separate warmups.

Publish the protocol and timing code before test generation, then both recordings and a replayable report. Retain every miss and interruption. Require clean timing in both sessions before claiming a breakthrough.
