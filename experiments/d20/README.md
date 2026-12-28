# D2.0 · When is a soft maze path complete?

**A two-tick motion feature fixed the one-move delay. A cheap control matched the Jacobian.** In the final follow-up all eight directional Jacobian gates stopped at the earliest possible tick on all 864 new mazes, including paths up to 5,546 moves on grids up to 201 × 201. The stay-probability control did the same and ran faster in every fit. Every method found every correct path, so the difference is entirely in **when** the solver stops.

[Download and open the offline comparison](results.html) · [Study questions](plan.md) · [Previous hard-token study](../d19/README.md) · [Source](../../code/scripts/d20/)

## What changed

We froze the eight D1.9 refit routes and replaced the moving token with a probability distribution. A three-symbol wave spreads from the goal. At each tick the old symbols determine softmax probabilities for a move or a stay, using the frozen scores and compass biases. There is no special rule trapping mass at the goal. The answer includes every cell that ever held more than half the mass. The gate sees global summaries only, with no direct symbols, coordinates, endpoint indicators, time, distance or target.

Each training split contains 4,000 short 11 × 11 examples, half with tied routes. We used eight disjoint splits and reused their layouts across interventions. We trained six five-weight gates per split per study from final masks alone, with the same initialization and batches within each comparison. One study changes 250 targets and their goals per split. The other two use only paths of length 2–8. All 144 fits are included.

For a path of length *d*, tick 1 initializes the endpoints. It takes *d* ticks for the wave to reach the start and *d* more for the mass to reach the goal. An **on-time** stop requires the exact reference path at tick **2d + 1**. A correct path one tick late counts as exact and misses the timing test.

## Three successive tests

| Directional JVP gate | On time in training / 4,000 | On time on fresh mazes / 864 | Original gate on same mazes / 864 | On time on adjacent pairs / 864 | Longest fresh path |
|---|---:|---:|---:|---:|---:|
| Original previous motion | 4,000 | 860 | 860 | — | 5,602 |
| Add one-move examples | 3,750 | 863 | 863 | 0 | 7,741 |
| Two-tick maximum | 4,000 | 864 | 861 | 864 | 5,546 |

These counts hold in every fit (sample SD zero). Each row uses a different set of 864 test layouts shared by its eight fits. Each set contains DFS, Prim and tied cases, with 64 per family at each of sizes 21 and 31, 128 at 101 and 32 at 201. We checked the 2,592 layouts for repeats under square symmetries and independently reconstructed their reference paths by descending distances. The adjacent challenges move the goal on those same layouts. They provide paired comparisons and add no independent layouts.

1. **Original study.** All four late stops were one-move paths. Each was exactly one tick late. The locked transfer, timing and efficiency criteria all failed. That result stands. [Protocol](protocol.md) · [Frozen fits](fits.json) · [Scores](transfer.json)
2. **Training support.** We changed 250 unique-route examples per split to have adjacent endpoints. The gate was still late on all 250. On the second test set both the original and retrained gates missed the single one-move deadline. Both stopped one tick late on every adjacent challenge. [Protocol](adjacent-protocol.md) · [Frozen fits](adjacent-fits.json) · [Scores](adjacent-transfer.json)
3. **Motion history.** The original directional gates gave the previous motion a large positive weight (7.17–7.31). On a one-move path the first movement completes the task, so the previous motion is zero. We manually replaced the previous displacement norm with the maximum of the previous and current norms, kept the current norm as a separate input, and refit every arm on the original short splits. On a third set, the original gates again scored 0/864 on the adjacent challenge and the new ones scored 864/864. The transfer and timing criteria passed in every fit. The efficiency criterion failed in every fit. [Protocol](window-protocol.md) · [Frozen fits](window-fits.json) · [Scores](window-transfer.json)

Both follow-ups are exploratory. We chose the last feature after seeing the initial misses and second training results, before scoring it on the third set. Each protocol and all its weights were published before its new test panels were generated.

## What the Jacobian buys

The table reports the final ordinary test at temperature 0.08. Values are per fit on 864 mazes. Counts have zero spread. CPU wall times are mean ± sample SD across eight paired fits.

| Gate | Exact | On time | Total ticks | Extra products or forwards | CPU ms |
|---|---:|---:|---:|---:|---:|
| Directional JVP | 864 | 864 | 470,772 | 469,908 | 226.97 ± 32.81 |
| Residual only | 864 | 0 | 471,636 | 0 | 140.45 ± 16.88 |
| Gaussian probe | 864 | 0 | 471,636 | 0 | 145.53 ± 17.15 |
| Residual JVP | 864 | 864 | 470,772 | 469,908 | 228.50 ± 33.86 |
| One-step lookahead | 864 | 864 | 470,772 | 469,908 | 223.41 ± 32.68 |
| Stay probability | 864 | 864 | 470,772 | 0 | 142.57 ± 16.85 |

The residual-only and Gaussian gates were one tick late on every maze. Saving that tick cuts total ticks by just **0.18%**. A directional Jacobian–vector product (JVP) on every post-initial tick costs **1.59×** the stay control's time by ratio of means. The stay control measures one minus the probability of staying, weighted by the updated mass. It reads already-computed local transition weights. Two comparisons explain why a JVP is unnecessary here.

* **Lookahead gives the same signal analytically.** Let the current symbol field fix a matrix P, let y = Ph, and let s = max(‖y − h‖, 10⁻⁶). The JVP probes the mass step along (y − h)/s. Since Py − y = P(y − h), its norm equals the ordinary lookahead displacement divided by s. The maximum measured training discrepancy was 1.06 × 10⁻¹⁰. This holds with that field fixed. The derivative excludes the discrete wave update.
* **Stay probability gives the same observed timing more cheaply.** It avoids an additional transport. The locked efficiency test required a 10% latency win over every fully timely control in every fit. The JVP lost to stay in all eight. These data give no evidence of a unique Jacobian advantage.

## Scope and cost

At temperature 0.08 the final transport was close to deterministic. Across fits only 0–48 of 864 cases ever had more than 10⁻⁶ mass outside the peak cell. The maximum was 1.41%. Raising the temperature to 0.20 without retraining increased the range to 183–784 cases and the maximum to 28.39%. The directional JVP, lookahead and stay gates retained 864/864 on-time stops. The residual JVP averaged 863.75 ± 0.71. Maximum mass error for the directional gate stayed below 2 × 10⁻¹³ in both settings. The warmer test reuses the same mazes.

Timings are local Apple M4 Pro CPU wall times. Each panel was timed once per fit and arm in rotated order, including online feature computation, transport, probes and decisions. Compilation, data generation, label checks and fitting are outside the latency table. The three fit jobs took 15.87, 9.11 and 6.52 seconds. Evaluation jobs took 24.55, 49.87 and 45.78 seconds with cached prior layouts where applicable. No GPU was used. Times vary by machine and load. The JSON records also include sparse column counts and stop-time digests.

This experiment retains the learned route rule, a hand-built first-arrival wave, and global reductions. It tests stopping on a structured solver. A useful next test would make the **mass update nonlinear in the current mass** and keep the lookahead, stay and cost controls. That would remove the linear identity that makes this particular JVP redundant.

## Reproduce

Use Python 3.11, [dependencies](../../code/requirements.txt) and a C++17 compiler. The recorded runs used Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6, float64 and one Torch thread for fitting. From the repository root, use fresh output paths to preserve published records.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2
out=$(mktemp -d)
python -m pytest code/tests/test_d20.py -q
python -m scripts.d20.evaluate --out "$out/first.json"
python -m scripts.d20.adjacent evaluate --out "$out/adjacent.json"
python -m scripts.d20.adjacent evaluate --window --out "$out/window.json"
python -m scripts.d20.report --out "$out/results.html"
```

The commands score the published weights and regenerate the explorer from the published records. The evaluator checks the motion-history setting. Use the matching evaluator for each fit file. To also refit from the frozen D1.9 routes, run the following in the same shell and supply the corresponding new file via `--fits` to each scoring command.

```sh
python -m scripts.d20.fit --out "$out/fits.json" --cache "$out/train"
python -m scripts.d20.adjacent fit --inputs "$out/train" --out "$out/adjacent-fits.json"
python -m scripts.d20.adjacent fit --window --inputs "$out/train" --out "$out/window-fits.json"
```

The [tests](../../code/tests/test_d20.py) compare the sparse kernel with dense PyTorch autograd, exercise online stops and the two interventions, reject mismatched motion histories and check the published decisions. Timings and byte-level floating-point results can vary across environments.
