# D3.8 · Does a minimum of 128 help at the rounding boundary?

[D3.7](../d37/README.md) found an exploratory gain on two small batches per session at Q = 127 and L = 640. Direct256 rounded down to 64 mazes there. At Q = 128 it already sent 128. The live calibration policies did not establish a general advantage.

Test a rule that raises the 64-maze quota to 128 in the disputed range with no calibration. Compare 64, 128 and 256 on the same fresh controlled requests on both sides of the boundary. Increase the number of independent small batches and keep the original natural target of 192/192. Separately measure how often two calls with identical assignments differ by more than 10%.

Publish the frozen protocol, code, both recordings and a reproducible audit. Keep all misses and timing interruptions. Require two clean sessions for any confirmed claim.
