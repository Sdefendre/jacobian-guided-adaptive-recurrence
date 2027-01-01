# D3.5 · Can the GPU switch at 640?

[D3.4](../d34/README.md) found that jumping to 256 GPU cases saved time where the old rule sent 192. Its [exploratory estimate](../d34/next.md) suggests switching at 640 qualifying mazes could recover 13 more crossover comparisons. The two reversed S512 batches disagreed even with identical wall counts.

Measure Switch640 live against Direct256 on fresh mazes. Keep the original natural, crossover and transfer sweeps. Add independent batches immediately around 640 at both Q = 127 and Q = 128. Repeat each adaptive rule and both matched controls. Record when the final CPU tile finishes and when the synchronous Metal call returns, including those clocks in the price of dispatch.

The natural target remains a lower mean than both controls in each session and 192/192 pairs within 10% of the faster control. Keep every miss. Freeze the comparisons and code before generating the study layouts.
