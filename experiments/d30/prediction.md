# Earlier switch · exploratory check

We chose this threshold while the first D3.0 session was running, after inspecting its early results. The second session has not started. The registered cutoff remains 1,024 throughout both live sessions. The following test uses only recorded control calls. It will not change any measured strategy or the [primary criteria](protocol.md).

In the first session the Fixed256 advantage often appeared before S896. S512 still favored the smaller batch, and S576 was near the transition. Test one earlier cutoff on the second session. If fewer than 256 score at most five and at least **768** score at most 15, select Fixed256. Otherwise select Flex8. The proposed threshold is three eighths of the small batch and corresponds to S640 when the bands align with the families.

Use the **independent repeat** of the selected branch for its time and compare to the faster of the two original controls. This avoids crediting a correct choice with zero difference automatically. Compare with the registered cutoff of 1,024 using the same repeats. For each threshold report agreement with the faster original, mean time, savings vs each original, number within 10% and worst slowdown on main and transfer separately. Report how often the decision changes and whether the selected repeat becomes faster in those cases.

Only session two is a prospective check. First-session results are descriptive. These are estimates of a choice between the original control implementations. They do not time a new dispatcher or apply Order8's CPU ordering. A new implementation would need a fresh test.
