# D3.3 · Does the earlier GPU step hold up?

[D3.2](../d32/README.md) found that allocating 192 small mazes to Metal earlier helped at S704. Guard8 also moved Half forks to the CPU and regressed there. Test just the earlier step with the same Axes tie order and the usual StepAxes behavior on Half forks.

Keep the original full natural sweep and every transfer mixture. Use additional independently shuffled batches around S704. At 256 compare both GPU orders on identical members, repeating each order separately. Count batches with and without a changed order.

The natural sweep decides the result. Require a lower mean caller time than both Flex8 and FixedAxes in both sessions and no pair more than 10% slower than the faster matched control. Keep the extra batches and transfer separate. Freeze the protocol and timed implementation before drawing new layouts. No performance retries.
