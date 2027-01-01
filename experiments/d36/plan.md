# D3.6 · Can calibration pick the better GPU allocation?

[D3.5](../d35/README.md) found that sending 256 small mazes to Metal sometimes freed the CPU early but left the caller waiting on the GPU. At the same threshold the outcome changed across fits and sessions. The reversed recording also suffered long interruptions.

Measure the CPU and Metal finish times on an independent calibration request before each frozen fit. Freeze a rule that uses those clocks to choose 128 or 256 in the disputed range. Time both fixed choices, Direct256 and the calibrated dispatcher on identical fresh requests. Include the calibration cost and retain the original 192/192 natural latency goal.

Publish both sessions, every miss and all interruption diagnostics. Keep separate tests for whether the calibration predicts the faster allocation and whether that prediction saves enough time to cover its cost.
