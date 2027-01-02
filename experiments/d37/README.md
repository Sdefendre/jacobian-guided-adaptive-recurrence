# D3.7 · Are two calibration calls enough?

[Plan](plan.md) · [Registered test](protocol.md) · [Interactive report](results.html) · [Every batch and miss](details.md) · [Unrounded results](summary.json) · [Code](../../code/scripts/d37/)

**Two calls cut calibration expense by 66%, but took more time overall than six calls on both natural sweeps.** Two calls came within 10% of the faster control on **184/192** pairs. Six calls reached **189/192**. Both processes passed all timing checks. The primary test and all three secondary comparisons missed their registered criteria.

The strongest clue is in the eight misses. Seven used the same ordered device assignments as the faster control. All eight were already outside the ceiling before paying for calibration. Changing the quota alone is unlikely to solve the reliability problem.

## Live comparison

[D3.6](../d36/README.md) estimated that one pair of calibration requests could recover most of the cost of three pairs while preserving 16/16 decisions. D3.7 ran both lengths independently. For each fit, each pass received its own warmup, calibration calls and complete 44-batch sweep. The two passes used the same layouts and timing order, alternating which pass went first. The second session reversed the fit list on fresh layouts. This design measures the effects of the shorter calibration, including possible timing drift between passes.

Each calibration pair sends 128 and 256 small mazes to Metal. Choose 256 if the median CPU finish at 128 is later than the median Metal return at 256, otherwise choose 128. Use this decision only for 0 < Q < 256 and 640 ≤ L < 768. Q and L count sampled wall scores at most five and 15. Elsewhere follow Direct256. Switch640 always sends 256 in the disputed range. FixedAxes sends 256 on every batch.

The first pair inside the six-call pass reproduced its final decision on **15/16** fits. The independently measured two-call pass agreed on **13/16**. All three disagreements occurred in the forward session. Both lengths chose 128 on every reversed fit. Averaged over all fits, the six-call charge was 98.11 µs per request and the two-call charge was 33.35 µs. Each price includes the decision and is spread over 528 requests.

## Natural sweep

Each row averages 96 fit and batch medians in milliseconds. Each median covers twelve complete calls. The ceiling is 110% of the faster of Flex8 and FixedAxes on each pair. Repeats are separate calls with their own matched controls and the same full charge.

| Session | Calls | Raw | Charged | Direct256 | Switch640 | Flex8 | FixedAxes | Within | Repeat within |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward | 2 | 9.7519 | 9.7911 | 9.7587 | 9.7465 | 10.4426 | 9.8926 | 90/96 | 86/96 |
| Forward | 6 | 9.5985 | 9.7151 | 9.7104 | 9.6564 | 10.2636 | 10.0568 | 93/96 | 90/96 |
| Reversed | 2 | 7.9302 | 7.9577 | 8.0153 | 8.0275 | 8.5561 | 8.2181 | 94/96 | 94/96 |
| Reversed | 6 | 7.8640 | 7.9437 | 7.9295 | 7.9212 | 8.4589 | 8.1613 | 96/96 | 96/96 |

Two calls beat both original controls on mean time in both sessions. Relative to six calls, two took **0.78% longer forward and 0.18% longer reversed**. The repeat penalties were 0.48% and 0.28%. Normalizing each policy to the Direct256 mean in its own pass gave a 0.28% loss forward and a 0.90% saving reversed. See the [order breakdown](details.md#natural-sweep-by-order) for both comparisons.

Two calls changed the split from Direct256 on just **3/192** natural pairs, all on the forward S512 batch. In the reversed session both policies used the same assignments everywhere on the sweep. Their 0.72% difference in mean time there cannot be attributed to different allocations.

### All eight short-pass misses

The excess is measured against the faster original control. Repeat excess compares against the faster repeat control. Same means identical ordered GPU and CPU assignments, including ties. Identical work can still have different selection costs and runtime conditions.

| Session | Fit | Batch | Faster control | Charged excess | Repeat excess | Same |
| --- | ---: | --- | --- | ---: | ---: | --- |
| Forward | 110205 | S1792 | FixedAxes | 11.98% | 18.29% | Yes |
| Forward | 110206 | S831 | FixedAxes | 11.60% | 1.02% | Yes |
| Forward | 110208 | S512 | FixedAxes | 19.03% | 10.23% | No |
| Forward | 110202 | S896 | FixedAxes | 11.72% | −6.68% | Yes |
| Forward | 110203 | S960 | FixedAxes | 14.85% | 13.83% | Yes |
| Forward | 110203 | S128 | Flex8 | 11.24% | 0.60% | Yes |
| Reversed | 110206 | S831 | FixedAxes | 10.70% | 4.54% | Yes |
| Reversed | 110205 | S831 | FixedAxes | 11.18% | −0.71% | Yes |

Only three original misses recurred on repeat. As a descriptive check, the slower of the two FixedAxes measurements exceeded the faster by more than 10% on six forward pairs. Flex8 showed the same spread on six forward and five reversed pairs. These checks help interpret timing variability. They do not alter the 192/192 criterion.

## Did the choice beat both simple rules?

Positive percentages indicate lower charged mean time for the two-call policy. Wins count batch means over eight fits. Each comparison required a lower mean and a strict majority of batch wins, for both measurements and sessions.

| Subset | Session | Call | vs Direct256 | Wins | vs Switch640 | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Controlled L = 640 | Forward | Original | +2.70% | 4/4 | +1.11% | 3/4 |
| Controlled L = 640 | Forward | Repeat | +1.67% | 3/4 | −1.83% | 1/4 |
| Controlled L = 640 | Reversed | Original | +2.26% | 4/4 | +10.61% | 4/4 |
| Controlled L = 640 | Reversed | Repeat | +2.71% | 3/4 | +9.93% | 4/4 |
| Crossover | Forward | Original | −0.80% | 1/3 | +0.37% | 1/3 |
| Crossover | Forward | Repeat | +1.65% | 2/3 | −0.06% | 2/3 |
| Crossover | Reversed | Original | −0.13% | 1/3 | +4.36% | 2/3 |
| Crossover | Reversed | Repeat | −0.06% | 1/3 | +4.35% | 2/3 |

The controlled gain over Direct256 held in both sessions. The forward repeat lost to Switch640. The crossover subset failed against Direct256 on both originals. The [ledger](details.md) reports both ordinary S512 batches, all eight boundary batches including L = 639 and 641, transfer, unchanged subsets and every repeat.

## Exploratory lead for D3.8

At Q = 127, Direct256 rounds down to 64 small mazes on Metal. At Q = 128, it sends 128. Splitting the four controlled L = 640 batches by this boundary gives the following two-call savings over Direct256.

| Q | Forward | Forward repeat | Reversed | Reversed repeat |
| ---: | ---: | ---: | ---: | ---: |
| 127 | +4.68% | +4.92% | +3.84% | +4.53% |
| 128 | +0.63% | −1.78% | +0.63% | +0.84% |

Each row has only two independent small batches per session. At Q = 127 the forward calibrations chose a mixture of 128 and 256. The reversed calibrations always chose 128. The split suggests testing a **128-maze minimum** without any calibration when the current quota would be 64 in this range. Compare 64, 128 and 256 live around Q = 127 and 128 with fresh batches, keep the natural ceiling, and include repeats of identical assignments to quantify timing variation. This subgroup is exploratory. It does not establish an optimal quota or prove that calibration caused the improvement.

## Timing and correctness

Both processes ran on battery on a 12-core Apple M4 Pro with macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. During forward input generation the process paused to let an unrelated replay job finish. It resumed before warmup and the load gate. No timed block was paused, retried or removed.

| Session | Load at start | Median load | Blocks over 32 | Longest interval | Flagged intervals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 12.01 | 11.76 | 0/704 | 8.194 s | 0 |
| Reversed | 8.57 | 6.37 | 0/704 | 3.351 s | 0 |

The [forward](first.json) and [reversed](second.json) recordings used commits `13a1bc2` and `385c19a` with identical measured source. All 1,442 JSON checkpoints and 472 new panels matched. The 215,296 fresh layouts brought the exclusion history to 1,423,488 after accounting for rotations and reflections and ignoring endpoints. Each session shares its 128 large test mazes across all 44 small batches. Calibration layouts are independent of test layouts.

All **202,752 test requests and 128 calibration requests** returned exact masks at the earliest tick 2d + 1. That is 441,466,880 repeated maze solves with zero timeouts and no extra probes. This is a scheduling study on eight frozen D2.2 fits. No model was trained. The earlier D3.6 process used a different shared solver revision, so the relevant six-call comparison is the one remeasured here.

## Reproduce

Install the [dependencies](../../code/requirements.txt). From the repository root, regenerate all layouts from seeds and verify the three published outputs. The [explorer](results.html) opens offline after download.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d37.report --out "$out/replay"
for f in results.html summary.json details.md; do
  cmp "experiments/d37/$f" "$out/replay/$f"
done
python3 -m scripts.d37.diagnostics
python3 -m pytest -q code/tests/test_d37.py
```

With the study ZIP, add `--cache-root data` to the report command for faster inspection from retained input panels. This skips seed regeneration. The [diagnostics](../../code/scripts/d37/diagnostics.py) reproduce the exploratory checks. The [registered scorer](../../code/scripts/d37/metrics.py) is independent of them.

New timings require macOS, Metal and clang++ and fresh destinations. The second process checks the first input manifest before drawing new layouts. The original recordings used the optional `--prior-archive` shortcut with the D3.6 ZIP pinned in the protocol.

```sh
caffeinate -i python3 -m scripts.d37.run first --cache "$out/d37-first" --out "$out/first.json"
caffeinate -i python3 -m scripts.d37.run second --cache "$out/d37-second" --out "$out/second.json"
```
