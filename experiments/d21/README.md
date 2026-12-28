# D2.1 · Nonlinear maze transport and learned stopping

**The useful change was sharpening the route.** With full sharpening and a learned stay-probability gate, all eight fits solved 864/864 fresh mazes at the earliest possible tick. The CPU retest took **103.48 ± 12.86 ms** per set against **176.26 ± 31.70 ms** for the original D2.0 linear solver with its stay gate. That is 41% less time by ratio of means on this machine. The Jacobian did not earn a unique accuracy or efficiency advantage.

[Offline comparison](results.html) · [Mathematical argument](bounds.md) · [Study plan](plan.md) · [Protocol](protocol.md) · [Implementation](../../code/scripts/d21/)

## What we changed

Keep all eight frozen [D1.9](../d19/README.md) refit routes, the goal-seeded three-symbol wave and [D2.0](../d20/README.md) two-tick history. At each tick form z = Ph using the current symbol field. The new update is

    F(h) = (1 − b) z + b z² / (zᵀz).

Square elementwise. **Mixed** uses b = 0.85, **full** uses 1, and **linear** uses 0. The directional Jacobian–vector product (JVP) differentiates the mass update including its normalization, holding the discrete wave fixed. Each stopping rule sees only global summaries. A cell enters the answer once it has held more than half the mass.

Use the same 32,000 short 11 × 11 training examples across all three updates, with distances 2–8. Six matched five-weight gates per update per split give 144 fits. Training uses only final masks. The [fits](fits.json) include every seed and failure. The fixed two-threshold stay rule is a separate hand-designed control. Its cost is measured. An ungated read at tick 2d + 1 isolates route correctness and never supplies a stopping rule with distance information.

The eight paired fits share **one** new 864-maze test set, with 64 DFS, 64 Prim and 64 tied cases at each of sides 21 and 31, 128 per family at 101 and 32 at 201. The longest path was **7,121 moves**. We checked all layouts against the three previous panels under rotations and reflections, reconstructed each canonical path by descending distances and verified the stop-time digests. The 384 warmer cases reuse the two smaller sizes.

The adjacent-goal panel reuses those 864 layouts. **861 goals changed and 3 stayed the same.** Four original goals were already adjacent. Sampling from all open neighbors selected the original goal at zero-based indices 2 and 42 in `21_dfs` and 55 in `101_prim`. At index 42 the start had only one neighbor. We kept the frozen draws, giving 1,725 distinct inputs across both panels. Every mixed JVP fit stopped on time on all 861 changed cases as well as the three repeats.

## Three separate results

| Test at temperature 0.24 | Mixed | Full | Linear |
|---|---:|---:|---:|
| Correct route at the deadline, fresh / 864 | 864 | 864 | 864 |
| Correct route at the deadline, long strip / 1 | 1 | 1 | 0 |
| On-time directional JVP, training / 4,000 | 4,000 | 0 | 4,000 |
| On-time directional JVP, fresh / 864 | 864 | 0 | 864 |
| On-time directional JVP, adjacent / 864 | 864 | 0 | 864 |
| On-time directional JVP, long strip / 1 | 1 | 0 | 0 |
| On-time learned stay, fresh / 864 | 864 | 864 | 864 |
| On-time learned stay, long strip / 1 | 1 | 1 | 0 |

All entries have zero sample SD across eight paired fits. [All panel scores, calls and timings](transfer.json)

**1. Path stability passed in 8/8 fits.** On a deliberately constructed two-column maze the canonical path goes south 2,048 times then west. West is also a shortest move at every south step. At 0.24 the linear update loses too much mass to mark the bottom-right corner. All eight linear routes failed this stress case. Both nonlinear updates passed it. The random-only difference in deadline accuracy was zero. At the cooler D2.0 temperature of 0.08 the linear stay rule also passed the strip in all eight fits.

The [bound](bounds.md) goes beyond the empirical samples. At 0.24 the eight frozen routes have enough one-step probability on the canonical action for sharpening to preserve **at least 87%** mass on the canonical cell, independently of path length. The [rational checks](certificate.json) also certify exact on-time stops for the mixed JVP, learned stay, lookahead and fixed rule, plus all three non-Jacobian rules just named under full sharpening. This is an exact-arithmetic argument for this specific grid model and these weights. We also tested the certified gates on all 6,792 connected ordered endpoint cases across the 512 possible 3 × 3 interiors.

**2. Primary learned timing passed in 8/8 fits.** The linear identity between directional JVP and lookahead genuinely broke. The largest gap on any training tick was 2.01 × 10⁻¹⁰ for linear, 0.872 for mixed and 1.014 for full. The mixed gate beat residual-only and matched Gaussian gates by 100 points on earliest stops and zero points on ordinary exact accuracy. Full sharpening suppressed the derivative near concentrated mass. Its directional JVP gate was exactly one tick late on every ordinary maze. Retaining 15% linear transport restored timely stopping. At temperature 0.40 the mixed JVP and the two learned non-Jacobian alternatives (lookahead and stay) were on time on all 384 cases. Under full sharpening the JVP timed out on 186 cases in each of splits 110201 and 110205. Across fits it averaged 337.5 ± 86.1 exact and zero on-time cases. Full sharpening with stay or lookahead still scored 384/384 on time.

**3. Distinct Jacobian advantage failed in 8/8 fits.** The mixed JVP saved one tick per maze over residual-only, just 0.16% of the total, for 529,208 extra products. Stay matched its timing and ran faster in every fit. The table reports the original mixed test, with CPU wall time as mean ± sample SD per 864 cases.

| Stopping rule | Exact | On time | Total ticks | Extra calls | CPU ms |
|---|---:|---:|---:|---:|---:|
| Directional JVP | 864 | 864 | 530,072 | 529,208 | 695.26 ± 233.02 |
| Residual only | 864 | 0 | 530,936 | 0 | 387.10 ± 142.57 |
| Matched noise | 864 | 0 | 530,936 | 0 | 400.35 ± 159.86 |
| Residual JVP | 864 | 0 | 530,936 | 530,072 | 702.13 ± 221.23 |
| Ordinary lookahead | 864 | 864 | 530,072 | 529,208 | 663.08 ± 162.23 |
| Learned stay probability | 864 | 864 | 530,072 | 0 | 379.04 ± 90.54 |
| Fixed stay rule | 864 | 864 | 530,072 | 0 | 390.64 ± 114.43 |

## Why the fast result needs a qualification

The [follow-up](repeat-protocol.md) remeasured the same fresh panels against the original specialized D2.0 linear kernel. The generic D2.1 kernel does extra work even at b = 0. We used three passes per fit with rotated ordering. All methods solved every case at the deadline on every pass. Each row is the mean ± sample SD of eight per-fit medians. [Trial records](repeat.json)

| Transport and gate | Temperature | CPU ms per 864 |
|---|---:|---:|
| Full + learned stay | 0.24 | **103.48 ± 12.86** |
| Native D2.0 + original learned stay | 0.08 | 176.26 ± 31.70 |
| Native linear + refitted stay | 0.24 | 378.23 ± 87.60 |
| Mixed + learned stay | 0.24 | 384.31 ± 80.30 |
| Mixed + directional JVP | 0.24 | 665.10 ± 145.69 |

Full sharpening with stay was faster than both linear controls in all eight fits. The same-temperature reduction was 73%. The number of ticks is identical. The sparse implementation skips exact zeros and full sharpening rapidly drives tiny tails to floating-point zero. At 0.24 the original test averaged 2.39 million forward column applications for full versus 41.07 million for linear with the same stay feature. This is a machine- and representation-dependent speedup. It may change with dense kernels, accelerators, other temperatures or precision. The fast combination was identified from the initial results. The retest used the same layouts. Other local work could affect wall times.

## Reproduce

The [code](../../code/scripts/d21/) uses Python 3.11.15, PyTorch 2.16.0, NumPy 2.4.6, float64 and C++17 (Apple Clang 21, -O3) on an Apple M4 Pro CPU. One Torch thread for fitting. No GPU. The initial fit, evaluation and retest took 22.20, 100.44 and 43.83 seconds including setup with cached inputs. Panel timings include online probes, state transitions and decisions and exclude labels, compilation and training. Seeds and Adam settings are in the [protocol](protocol.md).

History on the experiment branch starts with D2.0 at `5c04dc1`, then protocol `5b21abc`, initial implementation through `fce1656`, frozen fits `25d7adb`, transfer `3047b76` and repeat implementation `5c4eb06`. After fitting we verified that each short mask first became correct exactly at the geometric deadline. Training now scores that deadline explicitly. Refitting checks that this scoring change preserves the published results.

From the repository root with [dependencies](../../code/requirements.txt) and a C++17 compiler, use new output paths. The evaluation, certificate and retest below read frozen records. To score regenerated weights use `--fits "$out/fits.json"` on the evaluation command. Wall times and bitwise results may vary.

```sh
export PYTHONPATH=code OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
python -m pytest code/tests/test_d21.py -q
python -m scripts.d21.fit --out "$out/fits.json"
python -m scripts.d21.evaluate --cache "$out/panels" --out "$out/transfer.json"
python -m scripts.d21.certificate --out "$out/certificate.json"
python -m scripts.d21.repeat --inputs "$out/panels" --out "$out/repeat.json"
python -m scripts.d21.report --out "$out/results.html"
```

The [tests](../../code/tests/test_d21.py) compare the sparse probes with independent dense PyTorch autograd, reject invalid settings and mismatched dynamics, check the long strip and small grids and validate the recorded results and offline comparison.
