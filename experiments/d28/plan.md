# D2.8 · When should the GPU sit out?

[D2.7](../d27/README.md) found that Span8 usually sped up maze batches but lost to CPU in 15 of 16 comparisons when the GPU quota forced it to take slalom mazes. The 512th smallest blocked-line count was above five on both difficult batches. That cutoff came from inspecting the results.

Test the cutoff prospectively. If at least 512 small grids score five or less, give those with the lowest scores to Metal. Otherwise use the CPU queue alone. Time the full decision and solve. Compare against both fixed strategies and a secondary option that reduces the number of GPU cases when fewer qualify.

Publish the detailed protocol and freeze the scorer before generating any test mazes. Use independent sessions, new layouts, cases near the boundary and held-out mixtures. Preserve all calls and test for correct paths and earliest stopping ticks. The experiment concerns scheduling on one M4 Pro with a frozen model.
