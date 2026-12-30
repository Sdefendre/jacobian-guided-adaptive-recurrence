# D3.4 · Can we skip the 192-case GPU step?

[D3.3](../d33/README.md) found that 256 GPU cases beat 192 on all eight affected batch means in a fresh session. Its [estimate](../d33/next.md) for an adaptive jump reached 184/192 on the natural sweep. That estimate used calls to a fixed policy.

Measure the real dispatcher on fresh mazes. Direct256 uses the D3.3 EarlyAxes rule but sends 256 whenever 0 < Q < 256 and L ≥ 768. Preserve its zero-Q behavior and Axes tie ordering. Charge selection, transfers, waiting and output restoration. Repeat the direct policy independently and test an earlier switch on mixtures with fewer slaloms.

The primary standard stays fixed. Beat both Flex8 and FixedAxes on mean caller time in both natural sessions. Stay within 10% of the faster control on every natural pair. Keep additional mixtures and transfer separate, retain every miss and freeze the protocol and implementation before generating inputs.
