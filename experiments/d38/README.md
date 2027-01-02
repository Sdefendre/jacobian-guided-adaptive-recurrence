# D3.8 · When is 128 the better GPU quota?

[Plan](plan.md) · [Registered protocol](protocol.md) · [Offline explorer](results.html) · [Timing ledger](details.md) · [Unrounded results](summary.json) · [Code](../../code/scripts/d38/)

**At the rounding boundary, 128 beat both 64 and 256 on every one of 16 fresh batches.** The result held on matched repeats. Both Floor128 and the existing Direct256 rule met the 192/192 natural target. Only one ordinary batch changed routing across both sessions, so the study did not establish a general advantage over Direct256.

This tests scheduling on an Apple M4 Pro with eight frozen D2.2 fits. The solver and its accuracy requirements stayed fixed. Each request contained 2,048 small 33×33 and 128 large 65×65 mazes.

## What changed

[D3.7](../d37/README.md) saw a possible gain on two controlled batches per session. Here Q counts small mazes with a sampled wall score at most 5 and L counts those at most 15. At Q = 127 and L = 640, Direct256 rounds down to 64 small mazes on Metal. Floor128 sends one extra tile of 64. It applies only at 64 ≤ Q < 128 and 640 ≤ L < 768. There is no calibration charge because there are no calibration calls. The caller clock includes the selection work.

### Natural sweep

The primary test requires a lower mean than both Flex8 and FixedAxes in each process and a time within 10% of the faster control on every pair. Each row averages 96 paired medians in milliseconds. Each median covers twelve complete calls. Repeats compare separately against matched repeats.

| Session | Measurement | Floor128 | Direct256 | Flex8 | FixedAxes | Floor within | Direct within |
|---|---|---:|---:|---:|---:|---:|---:|
| Forward | Original | 8.036 | 8.043 | 8.643 | 8.309 | 96/96 | 96/96 |
| Reversed | Original | 7.792 | 7.835 | 8.239 | 8.061 | 96/96 | 96/96 |
| Forward | Repeat | 7.998 | 8.045 | 8.487 | 8.296 | 95/96 | 96/96 |
| Reversed | Repeat | 7.807 | 7.816 | 8.140 | 8.120 | 96/96 | 96/96 |

Floor128 saved 7.02% and 5.42% against Flex8, and 3.28% and 3.34% against FixedAxes. The observed differences against Direct256 were only 0.08% and 0.55%. Both rules made identical routing decisions on every reversed natural batch.

The one Floor128 repeat miss was forward S704, fit 110201. It took 8.255 ms against 7.284 ms for the faster repeated control. Both used the same ordered device assignments. The original took 7.972 ms against 7.364 ms, inside the ceiling. No Floor128 natural median differed from its own repeat by over 10%. Direct256 had one such spread. The registered primary uses originals, and the repeat result limits any claim of perfect reliability.

### Controlled comparison at Q = 127 and L = 640

Positive numbers are percent time saved by Floor128. The threshold was a lower mean and at least five of eight batch wins per comparison, separately for each session and its repeats. Each batch win averages eight fits on the same inputs.

| Session | Measurement | vs Direct256 (64) | vs Fixed64 | vs FixedAxes (256) | Wins against each |
|---|---|---:|---:|---:|---:|
| Forward | Original | 3.73% | 3.74% | 8.43% | 8/8 |
| Forward | Repeat | 4.06% | 3.99% | 8.36% | 8/8 |
| Reversed | Original | 3.62% | 3.50% | 11.82% | 8/8 |
| Reversed | Repeat | 3.48% | 3.43% | 11.81% | 8/8 |

With 64 mazes on Metal, the last CPU worker finished later than Metal on all 1,536 original Fixed64 calls. Raising the quota to 128 reduced mean CPU finish time from 6.589 to 6.328 ms forward and from 6.297 to 6.059 ms reversed. At 256 the CPU finished last on only 23 of 1,536 calls. Metal returned later on most calls. This supports the proposed explanation that 128 relieves CPU work while leaving time for Metal to finish. These are host timestamps with scheduling and synchronization overhead. Only three quotas were compared at this boundary.

At Q = 128 and L = 640, Direct256 already sends 128. The corresponding original savings were +0.83% and −0.11%, with −0.30% and +0.21% on repeats. Identical routing can still give different times. The [ledger](details.md) includes both neighboring L values, every batch comparison and all misses.

### Ordinary batches and limits

Of 56 unconditioned natural and crossover batches, only forward S512 changed. It had Q = 127 and L = 640. Floor128 saved 3.81% against Direct256 there and 2.64% on repeat. No reversed batch changed, so the registered unconditioned comparison failed its nonempty requirement. The controlled batches were selected for their counts and cannot tell us how often this gain will occur.

Across all cohorts, original Floor128 coverage was 439/448 forward and 442/448 reversed. Direct256 reached 442/448 and 441/448. The controlled batch wins concern means, so they can coexist with individual misses.

| Original Floor128 coverage | Forward | Reversed |
|---|---:|---:|
| Natural | 96/96 | 96/96 |
| Crossover | 120/128 | 128/128 |
| Transfer | 64/64 | 58/64 |
| Controlled | 159/160 | 160/160 |

**Next experiment.** Twelve of the fifteen Floor128 misses came from two batches outside the new rule. Forward S767-16 at Q = 127, L = 895 missed on six fits. Reversed Half forks at Q = 0, L = 1,024 also missed on six. Both sent 256 to Metal. On Half forks, Flex8 sent zero and took 9.629 vs 10.020 ms forward and 8.974 vs 9.980 ms reversed. A useful D3.9 would compare zero, 64, 128 and 256 on multiple fresh batches near Q = 0 and L = 1,024 while retaining the natural test. This is exploratory. The measurements do not justify changing the default across workloads.

## Integrity and replay

The [forward](first.json) and [reversed](second.json) recordings used commits `d7ee517` and `c093421` with the same measured source hash. Both passed the load gate, with no high-load block starts and no timing gaps. All 898 JSON checkpoints and 440 new panels matched. Each session shares its 128 large mazes across 56 independent small batches. The two sessions added 229,632 fresh layouts to the prior exclusion set for 1,653,120 unique layouts under rotations and reflections, ignoring endpoints.

All 129,024 timed requests returned exact masks at the earliest tick 2d + 1 with zero timeouts or extra probes. This represents 280,756,224 repeated maze solves across all methods and repetitions.

Install the [dependencies](../../code/requirements.txt). From the repository root use a fresh output directory to regenerate the inputs from seeds and check each artifact.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d38.report --out "$out/replay"
for f in results.html summary.json details.md; do
  cmp "experiments/d38/$f" "$out/replay/$f"
done
python3 -m scripts.d38.diagnostics
python3 -m pytest -q code/tests/test_d38.py
```

With the study ZIP, add `--cache-root data` to the report command to use saved panels. This skips seed regeneration. The [diagnostics](../../code/scripts/d38/diagnostics.py) reproduce the exploratory checks separately from the [registered scorer](../../code/scripts/d38/metrics.py).

New timings require macOS, Metal and clang++. The second run checks the published first-session manifest while regenerating the exclusions. The original runs supplied the optional `--prior-archive` argument with the D3.7 ZIP pinned in the protocol.

```sh
caffeinate -i python3 -m scripts.d38.run first --cache "$out/d38-first" --out "$out/first.json"
caffeinate -i python3 -m scripts.d38.run second --cache "$out/d38-second" --out "$out/second.json"
```
