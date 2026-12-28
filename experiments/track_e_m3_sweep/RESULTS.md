# Track E counterbalanced sweep — 2026-12-28 UTC

Maintainer [review and approval](https://github.com/Sdefendre/jacobian-guided-adaptive-recurrence/pull/24#issuecomment-8134298404). Actual Apple M3 Pro / 36 GiB RAM / macOS 27.3.1 arm64, Python 3.12.10 / torch 2.8.0, 4 CPU intraop / 1 interop thread, fallback disabled. Same pinned three upstream files, same fixed-step model/controls; revised L256 is separate from historical fixed-order pilot. No checkpoints, training or paid compute.

## Mean of three seed median times (ms)

| L | Backend | No probe | FD c1 | JVP c1 | FD c2 | JVP c2 |
|---:|---|---:|---:|---:|---:|---:|
| 256 | cpu | 9.362 | 18.699 | 46.047 | 14.639 | 30.399 |
| 256 | mps | 4.605 | 9.021 | 30.518 | 7.208 | 19.687 |
| 512 | cpu | 17.776 | 33.484 | 76.654 | 27.201 | 53.543 |
| 512 | mps | 8.676 | 16.334 | 46.695 | 13.282 | 31.388 |
| 1024 | cpu | 64.491 | 118.802 | 240.905 | 98.650 | 173.124 |
| 1024 | mps | 21.772 | 41.041 | 110.374 | 33.856 | 75.656 |

At L=1024 on MPS, cadence-2 FD adds **12.083 ms** over the no-probe baseline (from the unrounded mean difference of 12.083388833333334 ms). The manuscript reports the sample SD across the three seed medians from each `summary.csv`.

All 3,240 timings (1,080 per length), 172,032 numerical comparison records (not independent observations), 162 first-round state/probe checks, zero recorded failures. L512/L1024 alone: 2,160 timing rows and 147,456 comparison records. Native MPS exact JVP worked with fallback disabled (not a claim every kernel executed on GPU). All first-round final states equal their own backend baseline exactly and all scheduled probe counts match. Complete per-seed, p95, added overhead and control metrics in each summary CSV. FD latency is lower than exact JVP in these fixed-depth measurements, not a task-quality or adaptive-halting speed claim.

## Native cadence-1 absolute errors

| L | Backend | κ median | κ max | ρ median | ρ max |
|---:|---|---:|---:|---:|---:|
| 256 | cpu | 0.000164267 | 0.000975378 | 0.000160764 | 0.000762347 |
| 256 | mps | 0.000164788 | 0.000942979 | 0.000151358 | 0.000813566 |
| 512 | cpu | 0.000164323 | 0.000975378 | 0.000156383 | 0.000856976 |
| 512 | mps | 0.000166394 | 0.000942977 | 0.000149667 | 0.000836112 |
| 1024 | cpu | 0.000165487 | 0.00103108 | 0.00015643 | 0.00103416 |
| 1024 | mps | 0.000166347 | 0.000970345 | 0.000151611 | 0.000845381 |

No predeclared tolerance; all values finite, and per-token and shared-state reference results are retained.

## Aggregate background conditions (486 snapshots)

| L | Start UTC | End UTC | Min system free % | Max load 1m | Peak RSS MiB | Peak MPS driver MiB |
|---:|---|---|---:|---:|---:|---:|
| 256 | 2026-12-28T00:30:39.126566+00:00 | 2026-12-28T00:31:04.277079+00:00 | 67 | 5.63 | 379.2 | 82.7 |
| 512 | 2026-12-28T00:31:05.583006+00:00 | 2026-12-28T00:31:42.121255+00:00 | 72 | 5.06 | 429.4 | 114.7 |
| 1024 | 2026-12-28T00:31:43.664525+00:00 | 2026-12-28T00:33:34.474262+00:00 | 62 | 6.82 | 614.1 | 1130.7 |

AC power observed before and after entire sweep. Thermal warning query unavailable; temperature and per-process background workload not measured. Aggregate load includes the experiment itself; no exclusive CPU/GPU access. Brief verification and scratch documentation work occurred between/alongside lengths; no attempt to label that as zero interference. System load and timing variation remain limitations. Config order counterbalanced within backend/seed/length, not across backend or length. No resource threshold triggered. Peak RSS is process lifetime peak including data; MPS driver metric is sampled allocation, not total system memory.

Sweep runner SHA256: bd058352060bd34a955982f36cd9c20379f7c9d19794d480135cef34cd1421f3. All captures use this exact script. Source hashes in environment.json; raw CSV/JSON exact and preserved. The strict stdlib verifier independently checked timing and numerical record counts, all expected groups, arithmetic, aggregation, parity and counterbalance/resource logs. Nine focused unit tests passed including counterbalance and guard. Tiny CPU/MPS smoke: 36 timings / 256 comparison rows / 18 parity/count checks / zero failures, not a performance benchmark.

## Clean rerun and AI disclosure

The [clean rerun](CLEAN_RERUN_VERIFICATION.md) completed on 2026-12-28, 01:10:44–01:13:48 UTC at `5c9241d`. All three lengths passed strict verification with zero guard stops. Each `errors.csv` matched the original byte for byte.

AI tools assisted with implementation, execution of both sweeps, verification and manuscript drafting. These checks do not constitute personal verification by Andre Shmelkov.
