# D3.6 · Can calibration pay for itself?

[Plan](plan.md) · [Registered protocol](protocol.md) · [Interactive report](results.html) · [Every batch and miss](details.md) · [Summary](summary.json) · [Code](../../code/scripts/d36/)

**The clean session passed all 96 natural comparisons. Across both sessions calibration reached 188/192, four short of the target.** It beat Flex8 and FixedAxes on mean time in each session. Direct256 reached 179/192 and remained slightly faster on average after accounting for calibration. The [forward run](first.json) also failed the timing checks. None of the three registered claims passed.

The clearest gain was on three crossover batches. In the [clean reversed run](second.json), calibration cut their mean time by **10.52%** versus Direct256. FixedAxes, which always sends 256 small mazes to Metal, still took 8.369 ms versus 8.440 ms for calibration. The observed gain over Direct256 alone gives little reason to pay for a predictor on this subset.

## What changed

[D3.5](../d35/README.md) showed that moving work to Metal sometimes leaves the caller waiting on the GPU. Here each fit first runs three pairs of requests on its own independent calibration batch. If the median CPU finish at 128 is later than the median Metal return at 256, choose 256. Otherwise choose 128. Freeze that decision before the fit sees any test batches.

Use the choice only when 0 < Q < 256 and 640 ≤ L < 768. Q and L count small mazes with sampled wall scores at most five and 15. Everywhere else keep Direct256. Calibration chose 256 on six of eight forward fits and seven of eight reversed fits. Both measurements paid the full calibration cost over 528 requests, including calls outside the disputed range.

## Natural sweep

Each pair fixes one session, batch and fit. The table averages 96 medians of twelve caller times, in milliseconds. The ceiling is 110% of the faster of Flex8 and FixedAxes **on each pair**. Repeats are separate calls scored against their own matched controls. They share the decision and receive the same charge.

| Session | Flex8 | FixedAxes | Direct256 | Calibrated raw | With cost | Within ceiling | Repeat within |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forward, flagged | 11.4960 | 10.7689 | 10.6338 | 10.5961 | 10.7161 | 92/96 | 87/96 |
| Reversed, clean | 10.8908 | 10.3301 | 10.2754 | 10.1720 | 10.2788 | 96/96 | 96/96 |

Only **15 of 192** natural pairs changed allocation, all on S512. The six calls plus decision cost 120.0 µs per request forward and 106.8 µs reversed. Raw savings of 0.35% and 1.01% over Direct256 became losses of 0.77% and 0.03%. The repeat losses were 1.72% and 0.16%. At the observed raw savings, the originals would need 1,680 and 546 requests per fit to cover the price. This calculation holds the workload and raw times fixed.

### The four misses

All came in the forward session. Two pairs used exactly the same ordered GPU and CPU assignments as the faster control, so a different split cannot explain every miss. Both S512 misses sent 256 to Metal while Flex8 sent 64.

| Fit | Batch | Faster control | Control ms | Charged ms | Excess | Same device order | Repeat excess |
| --- | --- | --- | ---: | ---: | ---: | --- | ---: |
| 110201 | S128 | Flex8 | 9.442 | 11.404 | 20.78% | Yes | 12.23% |
| 110203 | S512 | Flex8 | 6.823 | 7.537 | 10.47% | No | 8.25% |
| 110205 | S512 | Flex8 | 6.795 | 7.661 | 12.74% | No | 14.20% |
| 110206 | S768 | FixedAxes | 7.790 | 9.455 | 21.37% | Yes | 0.04% |

## Did calibration predict the winner and pay for itself?

The first test compares the predicted quota against separately timed Fixed128 and FixedAxes. The prediction must beat **both** constant choices. The second test requires lower charged mean than Direct256 **and** a strict majority of batch wins. Each test must pass on original and repeat calls in both sessions. Savings below are relative to Direct256. The three crossover batches are S512-9, S576-10 and S639-11.

| Subset | Session | Call | Correct | Always 128 | Always 256 | Charged saving | Batches won |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Controlled L = 640 | Forward | Original | 19/32 | 15 | 17 | 2.59% | 2/4 |
| Controlled L = 640 | Forward | Repeat | 20/32 | 14 | 18 | 2.18% | 3/4 |
| Controlled L = 640 | Reversed | Original | 30/32 | 6 | 26 | 8.18% | 4/4 |
| Controlled L = 640 | Reversed | Repeat | 30/32 | 6 | 26 | 7.89% | 4/4 |
| Crossover | Forward | Original | 18/24 | 8 | 16 | 6.44% | 3/3 |
| Crossover | Forward | Repeat | 19/24 | 5 | 19 | 7.25% | 3/3 |
| Crossover | Reversed | Original | 22/24 | 3 | 21 | 10.52% | 3/3 |
| Crossover | Reversed | Repeat | 22/24 | 3 | 21 | 10.51% | 3/3 |

On the controlled batches calibration predicted better than either constant, but two forward wins out of four missed the majority requirement. On the crossover batches it won every batch mean, but its forward repeat tied always predicting 256. In the clean session **one fit**, 110208, accounted for every departure from predicting 256. All four controlled batches favored 128 on that fit, including repeats. The 32 comparisons share eight decisions and four small batches.

### Where the savings came from

Positive percentages indicate less charged time than Direct256. Each cell gives the original and repeat over eight fits. The Q batches hold Q fixed. The two ordinary S512 batches both had Q = 125 forward and Q = 128 reversed.

| Batch | L | Forward | Reversed |
| --- | ---: | ---: | ---: |
| S512 | 640 | +1.44% / +3.40% | +8.67% / +8.50% |
| S512-9 | 640 | +10.43% / +13.69% | +5.69% / +6.07% |
| Q127-511 | 639 | −1.17% / −1.63% | −2.01% / −2.59% |
| Q127-512a | 640 | +4.11% / +2.90% | +10.07% / +9.59% |
| Q127-512b | 640 | +7.24% / +4.77% | +10.28% / +9.40% |
| Q127-513 | 641 | +6.74% / +1.18% | +11.60% / +10.95% |
| Q128-511 | 639 | +2.03% / +0.65% | −1.84% / −2.52% |
| Q128-512a | 640 | −0.19% / +2.32% | +4.95% / +4.65% |
| Q128-512b | 640 | −0.60% / −1.11% | +6.95% / +7.50% |
| Q128-513 | 641 | +4.34% / −3.99% | +8.20% / +8.45% |

The [ledger](details.md) separates all four cohorts, the disputed subsets, unchanged assignments and requests outside the rule. On unchanged natural pairs the original took 0.94% longer forward and 0.74% longer reversed. Transfer never changed assignment. On the clean session's entire crossover sweep the gain fell to 1.35% when including the 13 other batches.

## Timing integrity and scope

| Session | Load gate | Blocks over 32 | Median load | Longest interval | Timing status |
| --- | --- | ---: | ---: | ---: | --- |
| Forward | Expired at 33.30 | 302/352 | 52.30 | 929.609 s | Flagged |
| Reversed | Settled at 9.60 | 8/352 | 10.26 | 4.289 s | Clean |

The first process recorded wall intervals of 575.663 s and 929.609 s ending at Pure slalom on fit 110207 and Half forks on fit 110208. The corresponding monotonic intervals were 24.005 s and 4.597 s. The host sleep log corroborated interruptions. All four natural misses occurred before these gaps. High load affected the forward run more broadly. No blocks were retried or dropped.

The two processes used commits `722ae79` and `e1929d3` with identical measured source. The [compatibility table](../../code/scripts/recordings.py) pins both original files for replay after the shared D2.6 solver changed. For the measured implementation use commit `e1929d3`. The host was a 12-core Apple M4 Pro running macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. All 722 JSON checkpoints and 472 fresh panels matched the recordings. The 215,296 new layouts brought the exclusion history to 1,208,192, ignoring endpoints and accounting for rotations and reflections. Each process shared 128 large test mazes across all 44 small batches and used independent calibration layouts for each fit.

All 101,376 test requests and 96 calibration requests returned exact masks at tick 2d + 1 with zero timeouts and zero extra probes. That is **220,803,072 repeated maze solves**. The eight D2.2 fits stayed frozen. These results concern scheduling on this host and do not establish a learning improvement.

## Exploratory estimate and next test

After scoring the registered experiment, we compared the first calibration pair with the three-pair decision. The first pair gave the same choice in **16/16** cases. Retaining all measured test times and the full decision cost but charging only those first two calls gives the following [sensitivity estimate](../../code/scripts/d36/sensitivity.py).

| Session | Price per request | Estimated saving over Direct256 | Repeat | Natural within |
| --- | ---: | ---: | ---: | ---: |
| Forward | 41.95 µs | −0.04% | −0.99% | 93/96 |
| Reversed | 38.83 µs | +0.63% | +0.50% | 96/96 |

**These are hypothetical prices.** Removing four warmup calls could also change the measured latencies. For D3.7, run the two-call policy live against Direct256, fixed 256 and the six-call policy, with separate warmups, fresh inputs and two clean sessions. Rotate which fit runs first. Keep the 192/192 target and test whether a cheaper predictor adds value beyond sending 256 in the disputed range.

## Reproduce

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The report regenerates inputs in chronological order, checks the pinned fits, calibration, requests and work, and writes new files without timing the GPU. Download [results.html](results.html) and open it locally to inspect the calls.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d36.report --out "$out/replay"
for f in results.html summary.json details.md; do
  cmp "experiments/d36/$f" "$out/replay/$f"
done
python3 -m scripts.d36.sensitivity
python3 -m pytest -q code/tests/test_d36.py
```

For a fast inspection of the study ZIP, add `--cache-root data` to the report command. This verifies the retained panels against the recordings and skips seed regeneration. Collecting new timings requires macOS, Metal and clang++. Use fresh destinations. The reversed process checks the published first input manifest before drawing its panels. The recordings here used the optional `--prior-archive` shortcut pinned in the protocol.

```sh
caffeinate -i python3 -m scripts.d36.run first --cache "$out/d36-first" --out "$out/first.json"
caffeinate -i python3 -m scripts.d36.run second --cache "$out/d36-second" --out "$out/second.json"
```
