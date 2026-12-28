# Additional scale checks

Selected while the short fits were running, before generating transfer data. These are constructed examples outside the decision in [the protocol](protocol.md). Run all frozen and refit controllers unchanged. Compare D1.8, the learned gate and the supplied stay rule. Use a 1,001×1,001 square with a one-cell wall border in each case.

* A one-cell-wide winding corridor of 500 alternating full interior rows joined at alternate ends, with endpoints at its tips. It tests whether the controller can wait for nearly half a million moves. Expect little opportunity to save rounds because all of the floor matters.
* The same corridor with adjacent endpoints at the entrance. It tests stopping while almost the entire wave remains unfinished.
* A fully open interior with opposite corners as endpoints. Use the canonical south-then-east shortest path. This checks very many ties without relying on the random maze generator.

Derive reference masks directly from geometry, independently of the route engine. These cases probe different extremes and do not add independent samples to the random panels.
