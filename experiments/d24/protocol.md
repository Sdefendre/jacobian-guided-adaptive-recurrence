# D2.4 · Frozen calibration and dispatch protocol

[Question](plan.md) · [D2.3](../d23/README.md)

## Inputs and conditions

Keep the eight D2.2 `square_stay` pairs (110201–110208), temperature 0.24, full squaring, five learned gate weights and original stopping rule. No training or extra probe calls. Check the canonical mask and tick 2d + 1 on every call against the independent [reference checks](../../code/scripts/d22/data.py). No labels, maze family, deadlines or reference distances enter dispatch. Hold solver precision, compilation settings and packed Metal kernels fixed as in D2.3.

Generate independent calibration, A and B sets using seeds 124001–124008, 124101–124108 and 124201–124208. Each set contains 2,048 grids at side 33 and 512 at side 65. Use ascending side then islands, rooms, slalom, forks. Interleave equal numbers from each family. Exclude the 3,968 previous D2.2 and D2.3 grids, calibration cases and all earlier layouts up to square symmetries, ignoring endpoints. Generate calibration first. Publish calibration timings, the chosen policies and the scorer before generating either test set.

Each cycle consists of one request of each of three shapes at each of two CPU budgets. Take balanced prefixes of the two arrays. The shapes are **512/128** (D2.3 primary), **128/512** (reverse) and **2,048/128** (burst), with counts at side 33 first. These workloads overlap within each set. The application makes **one or eight CPU solver workers** available per request. This explicit resource limit is separate from system load. Host orchestration is included in elapsed time.

Test each cycle under ordinary use (no added competition) and with **four concurrent background CPU solver jobs** on separate calibration inputs. Run them only during the contention blocks and shut them down before ordinary blocks. Check their progress and bound their lifetime. Leave unrelated processes alone. Alternate condition and set order by fit. Record load without treating an uncontrolled desktop as idle. The router cannot read the condition flag.

## Alternatives

Use one implementation for each policy, whether invoked directly or selected. Return both full mark and tick arrays in original order. Each maze is solved exactly once per request. Charge CPU and GPU submission, table preparation, transfers, slicing, all joins and ordered reassembly. The CPU budget applies to all CPU work for the request. Require the same successful GPU completion checks as D2.3. Keep the cost of slow calls and report errors.

| Fixed policy | Assignment |
|---|---|
| CPU | D2.3 serial or CPU ×8 according to the worker budget |
| Metal | Both batches on the packed GPU kernels in sequence |
| Forward | GPU for side 33, concurrent CPU for side 65 |
| Reverse | GPU for side 65, concurrent CPU for side 33 |
| Half | GPU for the last half of the side 65 batch, CPU for its first half and all of side 33. Return the joined batch in order. |

The adaptive arm chooses among these five at request time. CPU and Forward are the original D2.3 policies at each budget. Use the same CPU engine and eight-way contiguous sharding where applicable. Within the CPU branch of Half submit larger grids first. The comparator with hindsight is the best **one** fixed policy across a cycle, with its CPU tasks respecting the worker budget. Also report the harder reference that can choose a different fixed policy for each worker budget, and the lower bound from picking a winner separately in every cell. Neither sees time on the solver clock as a live decision rule.

## Selection, timing and decisions

Calibrate once on the independent calibration set using the first frozen fit under ordinary use. For each shape and worker budget, measure all five fixed schedules in five cyclic rounds, one appearance in each position. Choose the lowest median caller time, breaking ties in table order. No updates on test inputs. Selection at runtime uses only the counts, the assigned worker budget and this lookup table. Record the wall time to build it, including the calibration warmup, validation, measurements and selection. Also show the cost of generating calibration panels separately. Exclude common compilation, pool construction, persistent buffer allocation and evaluation data generation.

Use one untimed warmup per policy and cell on the calibration inputs before the test run. Within each condition, set, fit and cell, use six timed rounds in a balanced six-row Latin square, rotating the first row and cell order. Each policy appears in every position and follows every other policy once. Time one synchronous request, including lookup in Adaptive, and grade outside the timer. Store every elapsed time and GPU command duration. Verify digests on repetitions and store per-device work, tick counts and numerical drift. Save all blocks, including negative outcomes.

Take each fit's median wall time per policy and cell. Sum the six medians for one cycle. For Adaptive add six times the measured calibration cost divided by **1,152** actual timed Adaptive requests (2 conditions × 2 sets × 8 fits × 6 cells × 6 rounds). Show raw execution, amortized cost, cold cost and break-even volume separately. Report means and sample standard deviations across fits. Compare unrounded paired medians.

1. **Correctness** requires all timed calls to match canonical paths and earliest ticks, including every adaptive choice.
2. **Mixed workload improvement** requires correctness and at least 10% lower charged cycle time than the best single fixed policy for each of the eight fits in each set and condition. Report ordinary and contention results separately.
3. **Value beyond the worker budget** applies the same test against the sum of the best fixed policy per budget. Separately test whether Adaptive beats fixed CPU by 10% on the eight-worker subtotal. No claim of superiority on unrestricted CPU resources follows from the mixed result alone.
4. **D2.3 primary shape** reports CPU, Forward and Adaptive at each worker budget versus the fastest fixed alternative. Disclose selection mistakes and any penalty. The three workload ratios and equal cycle weights define this experiment only.

This is a scheduling experiment. It does not modify the maze recurrence or retest the [Jacobian controls](../d22/README.md). Any subsequent change is exploratory and requires a separate record.
