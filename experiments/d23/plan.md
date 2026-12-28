# D2.3 · Does the hybrid estimate survive a real call?

[D2.2](../d22/README.md) measured a packed Metal kernel that won on a large batch of smaller mazes and a CPU implementation that won on a smaller batch of larger mazes. Adding those isolated latencies suggested a 19–20% saving. We never measured that combination as one operation.

Time the full call on new layouts. Use both a sequential handoff and simultaneous CPU and GPU execution. Compare against each device alone and against parallel CPU execution. Change batch count independently of maze size. Preserve the learned stopping rule and check every path and tick. A win over a serial solver alone would leave open how much the GPU contributes.

Freeze the comparisons and implementation before generating scored mazes. Report all fits, including slow calls and any failures. This is a test of execution strategy using the frozen full-sharpening stay gate. It makes no new claim about Jacobian guidance.
