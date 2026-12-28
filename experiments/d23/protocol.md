# D2.3 · Frozen dispatch and timing protocol

[Question](plan.md) · [Previous measurements](../d22/README.md)

## Cases

Use D2.2’s eight frozen `square_stay` models (110201–110208), including the original routes and learned five-weight gates. Keep temperature 0.24, full normalized squaring, two-tick history, strict mass and logit thresholds and timeout. No fitting. This compares scheduling only. There is no directional probe, added forward pass or change to the gate in any arm. The previous [probe and negative controls](../d22/README.md) address the separate Jacobian question.

Generate two independent sets A and B. At each of sides 33 and 65, sample 128 islands, rooms, slaloms and forks **per family** using the [D2.2 generator](../../code/scripts/d22/data.py). Use seeds 123101–123108 and 123201–123208 respectively, in ascending size then family order. Exclude all 1,920 D2.2 layouts and repeats across the new sets under rotations and reflections, ignoring endpoints. Check the north/south/west/east breadth-first path by descending goal distances. Interleave families in the order listed with no length sorting.

Each set has 1,024 unique mazes. The primary request uses 512 at side 33 and the first 128 at side 65, reproducing the D2.2 workload. Secondary requests use 128/128, 128/512 and 512/512. These subsets overlap within each set. Count unique layouts separately from repeated predictions. All policies and fits share the same cases. No labels, distances, deadlines or precomputed fields reach the solver.

## Policies

Each request receives two already batched input arrays, first 33 then 65, and returns both full mark arrays and halt ticks in input order. Use the existing D2.1 float64 CPU engine and D2.2 packed float32 Metal engine with four and two owners respectively. The same GPU kernel serves every GPU arm. Each device sees its assigned grids exactly once. Fail loudly on capacity exhaustion, never discard an example.

| Policy | Execution |
|---|---|
| CPU | Single CPU worker, first small then large |
| GPU | Single Metal queue per size, calls in sequence |
| Split | Metal for 33, then CPU for 65 |
| Overlap | Metal for 33 and CPU for 65 concurrently |
| CPU pair | One CPU call per size concurrently, matching overlap's partition |
| CPU ×2 | Two equal contiguous chunks of each size on two CPU workers |
| CPU ×8 | Eight equal contiguous chunks of each size on eight CPU workers |
| Overlap ×8 | Metal for 33 and eight CPU chunks for 65 concurrently |

Use persistent executors. For chunked schedules submit the large chunks first and concatenate results before returning. Include submission, input handling, transition tables, GPU staging, completion, output assembly and waiting inside a single caller wall clock. Record GPU command time separately. Never add separate timing medians to estimate concurrent execution. Exclude compilation, persistent allocation, warmup, case generation, grading and file writes.

## Design

Before scoring, warm each policy once per request shape on the first fit. Check warmup answers. Alternate sets within fit and rotate the order of shapes. Each timed round runs every policy once. Use a balanced eight-row Latin square, rotating the starting row by fit, set and shape. A primary block uses all eight rows. Each secondary block uses four consecutive rows. Measure calls in isolation except for the within-call parallelism. Save each wall time, command time, per-fit predictions as digests, numerical drift, sparse columns and charged ticks. Record system load. Keep slow calls. Smoke tests on separate inputs are permitted. Publish the implementation before generating either scored set.

For each fit, set and shape take each policy's median elapsed time. Report the mean ± sample SD of the eight fit medians. Savings are one minus the ratio of these means. Also compare each fit against its paired baselines. Do not count repeated calls or fits as independent layouts.

## Decisions

Require exact canonical masks at the earliest tick (2d + 1 for shortest distance d) and equal CPU and GPU answers for every measured call. Report any disagreement or timeout. Each speed criterion requires **at least 10% less caller time in all eight paired fits on each primary set**. A win on average alone is insufficient.

1. Does sequential Split beat both original single-device policies? Report its saving against CPU alongside D2.2's estimated 19–20%.
2. Does Overlap beat CPU, GPU and Split? Does it also beat both CPU pair and CPU ×2? Report those as separate decisions.
3. For a stronger hardware claim, require Overlap ×8 to beat the fastest CPU-only policy in each fit and GPU. Separately test whether CPU ×8 beats both original policies and the two original hybrid policies, to identify a practical CPU result.
4. Apply the same comparisons separately on each secondary shape. Only claim robustness across counts if a result passes on all shapes in both sets.

These are device- and workload-specific comparisons. Differences in precision, work per column and background load limit interpretation. Any change after seeing scores requires a separately identified experiment.

## Additional ordering control, before implementation or scoring

D2.2 concatenated families. Interleaving gives each contiguous CPU chunk a similar mix, but it also puts short and long cases in the same packed GPU group. Add one separate comparison on each set. Reorder the exact same 512/128 cases into the four D2.2 family blocks, retaining within-family order. Run all eight policies for eight rounds, using the same procedures. This checks the original estimate under the earlier ordering. Treat this as a paired sensitivity check, excluded from the four-shape decisions above. No path lengths are used to arrange the cases.
