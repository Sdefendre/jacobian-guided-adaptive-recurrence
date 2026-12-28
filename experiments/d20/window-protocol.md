# Final follow-up · Does the lag matter?

The initial experiment missed the four one-move stops. Changing training support alone at `9e7bf3b` still left 250 late answers in each 4,000-example training set. This follow-up was chosen after those observations, while the second transfer run was in progress. It has a third, untouched evaluation set. It cannot change the locked D2.0 result.

In the first fit the directional logit assigns a large positive weight to **previous** motion. On a one-move path, completion coincides with the first motion. The previous residual is still zero. With an exact answer on the next tick the discounted marginal objective can still give that trajectory high reward.

Replace the previous displacement input with the larger of the current and previous displacement norms. Keep the current norm separately. This causal two-tick maximum treats motion onset like sustained motion, and retains one tick of memory after motion ends. This is a manually chosen feature. Everything else stays as in the [original protocol](protocol.md), including all six arms, the **original** 2–8 move training splits (no adjacent examples), seeds, model size, fitting schedule, timing rules and cost tests. Retrain every gate. No further variants will be selected on these panels.

After publishing every fit, generate 864 new cases with seeds 116201–116212, using the same panel order and sizes and excluding both earlier test sets by layout. Apply the [adjacent challenge](adjacent-protocol.md) with seeds 117201–117212 to these layouts and report it separately. Also report the warmer setting on all 864 ordinary cases. Use streams 118201 + 100 × split index + panel index for the Gaussian control. Score the original lagged gates on both the ordinary and the adjacent test as paired references.

Use the original decision rule plus the requirement of perfect timely adjacent stops for the windowed JVP in every fit. Test whether the original lag reproduces the delay. Only use this follow-up to assess whether changing this one feature restores timely transfer and what, if anything, remains specific to Jacobian information.
