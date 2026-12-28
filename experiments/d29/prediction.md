# A follow-up prediction from the first session

This exploratory analysis is separate from the [registered D2.9 tests](protocol.md). We observed the first session, then recorded the prediction while the second process was regenerating earlier exclusions. We have seen no second-session timings. The measured policies and the success criteria remain frozen.

In the first main sweep Fixed256 beat Flex8 in 1/8 pairs at S128, 2/8 at S512 and 8/8 at S960. At S960 the 512th score was eight, so Boost8 kept Flex8's quota. Slope8 already counts how many small grids have a wall score of at most 15. In these three batches that count was 256, 640 and 1,088 respectively. The first transfer batch with half forks and half slaloms had a count of 1,024 and Fixed256 won 8/8 there.

**Prediction for session two.** Choose Fixed256 if fewer than 256 small mazes qualify and at least half of all 2,048 small mazes score at most 15. Otherwise choose Flex8. Use this one threshold for all batches. For each pair take the median time of the indicated control, with no access to either observed time when making the choice. Report whether the proxy beats both control means, its overhead against the faster control, choice agreement and misses. Score main and transfer separately. Show first-session results as development data only.

This reuses a measured control, so it excludes the cost of the new decision and shares timing noise with that control. Agreement automatically implies zero measured overhead. Even if the proxy meets the numerical thresholds, establishing a speedup requires timing a new implementation on new inputs.
