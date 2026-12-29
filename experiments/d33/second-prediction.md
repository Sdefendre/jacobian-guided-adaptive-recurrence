# Supplemental prediction for the second session

After reading the [first recording](first.json) and before inspecting any second-session results, we noticed that moving from StepAxes to EarlyAxes helped on the eight extra batches where their quotas differ, yet FixedAxes at 256 was faster still. It saved 3.89% versus EarlyAxes at 192 and won all eight batch means. Its repeated calls saved 3.15% and won seven of eight. This first-session finding is exploratory. The second process is already generating its inputs under the unchanged [protocol](protocol.md).

**Prediction.** On the second session's extra batches where EarlyAxes changes the StepAxes quota, FixedAxes and FixedRepeat will each take less mean caller time than EarlyAxes and each win a strict majority of independent batch means. Require both conditions for both comparisons. Report every batch, fit wins, savings and counts within 10% of EarlyAxes. Also check separately whether the original FixedAxes calls reproduce the first session's perfect 64/64 within 10% of EarlyAxes. Its first repeat was 62/64.

This compares quotas on existing calls with the same tie rule and different selected memberships. The repeated control shares the same EarlyAxes reference. It supplies no new independent batches. This prediction cannot change any D3.3 decision and is not a measured adaptive policy. No reruns or extra trials.
