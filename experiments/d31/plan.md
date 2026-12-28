# D3.1 · Does the GPU choice help once the CPU queue is matched?

[The D3.0 experiment](../d30/README.md#next-test) changed both GPU allocation and CPU queue order relative to its controls. This study gives both controls the same CPU ordering as Order8. It retains the live Switch8 and Order8 policies and repeats both matched controls independently.

Use fresh mixtures concentrated around 768–896 slaloms. Evaluate the original Order8 switch first. Test two prespecified alternatives separately, one that switches earlier and one that adds a 192-case intermediate quota. The 10% overhead limit remains in force. Use new measurements for all comparisons, keep all observations and report the separate transfer group.

Freeze the rules, inputs and analysis plan before generating any test layouts. The solver stays fixed with no training or Jacobian probes.
