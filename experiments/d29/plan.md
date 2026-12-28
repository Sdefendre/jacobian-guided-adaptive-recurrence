# D2.9 · Can the same wall scan tell when the GPU needs more work?

[The D2.8 follow-up](../d28/README.md#next-test) identified two workloads where almost the same number of mazes qualified for the GPU. Fixed256 beat Flex8 in 16/16 slalom-heavy comparisons and 1/16 fork-heavy comparisons. The 512th lowest wall score was seven and thirty respectively.

Test that observation prospectively. Start with Flex8. When fewer than 256 small mazes qualify and the 512th score is at most seven, send the lowest 256 to Metal. Keep the score, model fits, CPU workers and timing boundaries unchanged. Test new layouts at the two extremes, mixtures in between and separate workloads with other compositions. Measure the full cost including inspection and output assembly.

Register the controls, decisions and schedule before generating inputs. Publish both sessions, including every miss, with code for offline replay. This tests scheduling on the M4 Pro. The model uses no Jacobian probes.
