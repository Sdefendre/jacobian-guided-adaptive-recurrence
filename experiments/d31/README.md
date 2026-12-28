# D3.1 · The 192-maze step helped, but the 10% limit still failed

**Step8 was the only rule to beat both matched control means in both main sessions.** It averaged **8.335 ms** per request on an M4 Pro, saving 3.40% against Flex8 and 4.71% against Fixed256. It exceeded the 10% limit on 11 of 192 main comparisons and 6 of 128 transfer comparisons. None of the rules passed the full test.

The clearest improvement came where Step8 actually changed the GPU quota. It beat the original Order8 rule on **106 of 112** comparisons in that range, saving **5.11%**. It improved the mean for every one of those 14 batches. Outside that range the main mean changed by just 0.05%.

A [separate follow-up](follow-up.md) found that breaking a wall-score tie can speed up the same 256 GPU cases. It saved 13.23% end to end on the two fresh batches whose order changed, **1.00% across all 24**. This is a scheduling result on one device. The model and its solving procedure stayed fixed.

[Interactive results](results.html) · [Registered protocol](protocol.md) · [Tables and every miss](details.md) · [Full summary](summary.json) · [First recording](first.json) · [Second recording](second.json) · [Code](../../code/scripts/d31/) · [Tests](../../code/tests/test_d31.py)

Open the downloaded HTML locally. Try Step8 on S895 and S896 in session two. S counts the slaloms in each batch. Select a fit for the ten individual timings and switch between the original and repeated controls.

## What the controls isolate

[D3.0](../d30/README.md) gave Order8 a different CPU queue from both controls. Here all three ordered rules and both controls run the same queue code. Only Switch8 keeps the old input order. Every request combines 2,048 shuffled 33×33 grids and 128 shuffled 65×65 grids. Eight CPU workers start the large grids while a native scan samples walls on each small grid. Q counts scores of at most five and L counts scores of at most 15. Routing sees only the input tokens. For every GPU quota, Metal takes the lowest scores first with stable ties.

| Policy | Small grids sent to the GPU |
| --- | --- |
| Flex8 | Q rounded down to a multiple of 64, capped at 512 |
| Fixed256 | Always 256 |
| Order8, primary | 256 if Q < 256 and L ≥ 1,024. Otherwise use Flex8. |
| Early8 | Lower the Order8 cutoff to L ≥ 960. |
| Step8 | Use Order8, except send 192 if Q < 256 and 896 ≤ L < 1,024. |
| Switch8 | Same GPU cases as Order8 with the remaining CPU cases in input order. |

In the ordered queue, CPU cases with scores 6–15 go first, then 0–5 and finally 16–50. Each band preserves input order. Even when no cases go to Metal, ordered policies restore the output order inside the clock. FlexRepeat and FixedRepeat run the same code as the two respective controls from scratch. CPU8 and Metal run both sizes on a single device.

## Registered decisions

One pair fixes a session, shuffled batch and fitted model. Use the median of ten calls per policy, including scanning, sorting, allocation, transfers, solving, waiting and reassembly. Every policy appears once per position and follows every other policy once within the ten rounds. The second session reverses the order of fits and timing rounds and uses new inputs.

To pass, the rule must beat both original control means in each session **and** stay within 10% of the faster original control on every pair. Repeats and transfer mixtures are scored separately. Compare integer doubled medians before rounding. Each pair has equal weight. Savings are one minus the ratio of the two means. Worst is the largest slowdown against the faster control.

| Group | Session | Rule | Rule ms | Flex8 | Fixed256 | Within 10% | Worst | Result |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | Order8 | 8.660 | 8.789 | 8.543 | 83/96 | 22.51% | Fail |
| Main | First | Early8 | 8.476 | 8.789 | 8.543 | 91/96 | 18.14% | Fail |
| Main | First | Step8 | 8.415 | 8.789 | 8.543 | 93/96 | 17.74% | Fail |
| Main | First | Switch8 | 8.952 | 8.789 | 8.543 | 56/96 | 22.54% | Fail |
| Main | Second | Order8 | 8.533 | 8.468 | 8.950 | 80/96 | 28.11% | Fail |
| Main | Second | Early8 | 8.608 | 8.468 | 8.950 | 76/96 | 21.44% | Fail |
| Main | Second | Step8 | 8.255 | 8.468 | 8.950 | 88/96 | 18.60% | Fail |
| Main | Second | Switch8 | 8.794 | 8.468 | 8.950 | 79/96 | 31.53% | Fail |
| Transfer | First | Order8 | 10.601 | 10.963 | 11.012 | 62/64 | 16.59% | Fail |
| Transfer | First | Early8 | 10.613 | 10.963 | 11.012 | 62/64 | 18.73% | Fail |
| Transfer | First | Step8 | 10.567 | 10.963 | 11.012 | 62/64 | 17.59% | Fail |
| Transfer | First | Switch8 | 10.894 | 10.963 | 11.012 | 61/64 | 16.17% | Fail |
| Transfer | Second | Order8 | 10.405 | 10.684 | 10.653 | 59/64 | 21.80% | Fail |
| Transfer | Second | Early8 | 10.334 | 10.684 | 10.653 | 59/64 | 19.42% | Fail |
| Transfer | Second | Step8 | 10.334 | 10.684 | 10.653 | 60/64 | 19.31% | Fail |
| Transfer | Second | Switch8 | 10.635 | 10.684 | 10.653 | 50/64 | 19.64% | Fail |

## How much did the middle step help?

Between S768 and S895, Step8 sent 192 cases to Metal. Order8 sent either 64 or 128. Step8 beat Order8 on 52/56 pairs in session one and 54/56 in session two. Its mean was 1.50% slower than Fixed256 in this range in the first session, then 8.11% faster in the second. Across both, it took almost exactly the mean time of picking the faster original control separately for every pair (0.01% slower). It won outright against that reference on 55/112. The eight fits share each batch, so the 112 comparisons cover 14 independent batches of small grids.

| Main cases | Pairs | Step8 ms | Saved vs Order8 | Saved vs Flex8 | Saved vs Fixed256 | Within 10% of faster control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intermediate quota | 112 | 8.253 | 5.11% | 4.80% | 3.48% | 109/112 |
| Same quota as Order8 | 80 | 8.450 | 0.05% | 1.42% | 6.34% | 72/80 |
| All | 192 | 8.335 | 3.04% | 3.40% | 4.71% | 181/192 |

The 11 main Step8 misses were S512 (2), S704 (1), S831 (2), S832 (1) and S896 (5). In eight of those 11 pairs, the same Step8 time also exceeded 110% of the faster repeat. The largest miss, **18.60%**, came at S896 in session two, fit 110205. Here the quota had already risen to 256. Flex8 sent 64.

All six transfer misses occurred on **Half forks**. Flex8 used only the CPU for those small grids, and Step8 sent 256 to Metal. All six also exceeded the limit against the faster repeat. None of the transfer batches triggered the intermediate quota. Order8, Early8 and Step8 all chose identical GPU cases on transfer, so their small differences there give no evidence about the 192-case choice.

## What happened to the original rule?

Ordering CPU cases helped again. Order8 beat Switch8 on 154/192 main comparisons with identical GPU assignments, saving 3.12%. It also won 88/128 on transfer with a 2.43% saving. Giving **both controls** this same CPU ordering exposed a weakness in the quota decision. Order8 lost on mean time to Fixed256 in session one and to Flex8 in session two.

The table prices the control that Order8 chose using the original control's own time. Choice cost is the mean difference in milliseconds between that choice and the faster original. Live gap is the measured Order8 time minus the chosen control time. It includes timing variation. Winner flips count changes in which control won on repeat.

| Group | Session | Chose faster | Best ms | Chosen ms | Order8 ms | Choice cost | Live gap | Winner flips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 35/96 | 8.2707 | 8.6599 | 8.6603 | 0.3892 | 0.0004 | 2/96 |
| Main | Second | 62/96 | 8.2470 | 8.4901 | 8.5328 | 0.2431 | 0.0426 | 4/96 |
| Transfer | First | 56/64 | 10.5586 | 10.6275 | 10.6006 | 0.0689 | -0.0269 | 4/64 |
| Transfer | Second | 49/64 | 10.2362 | 10.3815 | 10.4047 | 0.1453 | 0.0232 | 15/64 |

### The crossover moved

Here positive savings favor Fixed256 over Flex8. The last two columns compare FixedRepeat with FlexRepeat. Holding the number of slaloms constant did not keep the advantage of 256 stable across sessions.

| Session | Slaloms | Fixed wins | Saved | Repeat wins | Saved |
| --- | --- | ---: | ---: | ---: | ---: |
| First | S < 768 | 10/24 | -11.61% | 8/24 | -11.66% |
| First | 768 ≤ S < 832 | 24/24 | +6.27% | 24/24 | +6.26% |
| First | S ≥ 832 | 43/48 | +6.32% | 43/48 | +5.86% |
| Second | S < 768 | 4/24 | -17.46% | 2/24 | -17.60% |
| Second | 768 ≤ S < 832 | 11/24 | -3.34% | 11/24 | -3.69% |
| Second | S ≥ 832 | 19/48 | -2.71% | 19/48 | -2.85% |

Across the two sessions, the main control winner changed on only 6 of 192 pairs when measured again. The [full tables](details.md) show all per-batch means and sample standard deviations. The variation below compares each repeat only with its own original, with absolute differences divided by the original time.

| Group | Session | Control | Mean change | Median absolute | >10% slower | >10% faster | Max absolute |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | Flex8 | -0.13% | 1.61% | 0 | 0 | 9.73% |
| Main | First | Fixed256 | +0.12% | 1.39% | 1 | 1 | 15.37% |
| Main | Second | Flex8 | +0.24% | 1.14% | 2 | 0 | 17.45% |
| Main | Second | Fixed256 | +0.42% | 1.06% | 0 | 0 | 9.50% |
| Transfer | First | Flex8 | +0.32% | 1.78% | 0 | 0 | 8.01% |
| Transfer | First | Fixed256 | +0.10% | 1.41% | 0 | 0 | 7.68% |
| Transfer | Second | Flex8 | -0.78% | 1.60% | 0 | 0 | 9.57% |
| Transfer | Second | Fixed256 | -0.57% | 1.32% | 0 | 2 | 19.62% |

### Earlier threshold estimate

The [exploratory check](prediction.md) revisited the D3.0 proposal to lower the cutoff to 768. We recorded it in `8a67ab2` after the first session, before inspecting second-session measurements. It uses the independent repeat of the selected control to estimate time against the originals. Agreement counts choices that matched the faster original. Better counts improvements in repeat time among decisions changed from the 1,024 cutoff.

| Group | Session | L cutoff | Agreement | Better / changed | Est. ms | vs Flex8 | vs Fixed256 | Within 10% | Worst |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 1024 | 35/96 | — | 8.655 | +1.53% | -1.31% | 82/96 | 20.67% |
| Main | First | 768 | 87/96 | 58/64 | 8.316 | +5.38% | +2.66% | 93/96 | 15.06% |
| Main | Second | 1024 | 62/96 | — | 8.513 | -0.52% | +4.89% | 84/96 | 20.18% |
| Main | Second | 768 | 48/96 | 23/64 | 8.696 | -2.68% | +2.85% | 71/96 | 20.18% |
| Transfer | First | 1024 | 56/64 | — | 10.678 | +2.60% | +3.03% | 62/64 | 18.37% |
| Transfer | First | 768 | 56/64 | — | 10.678 | +2.60% | +3.03% | 62/64 | 18.37% |
| Transfer | Second | 1024 | 49/64 | — | 10.378 | +2.86% | +2.58% | 60/64 | 19.02% |
| Transfer | Second | 768 | 49/64 | — | 10.378 | +2.86% | +2.58% | 60/64 | 19.02% |

The first-session pattern did not hold up. In session two, just 23 of the 64 changed decisions helped and the number within the limit fell from 84 to 71. These estimates exclude the cost of a new decision rule. They have no role in any live verdict.

## Correctness and reproduction

- Both primary processes generated **82,176 new layouts** in 152 panels after excluding 286,592 earlier layouts, including the D2.8 interruption. Rotations and reflections count as the same layout with endpoints ignored. Each session shares its 128 new large grids across batches.
- All **69,632,000 repeated predictions** over **32,000 timed calls** matched the canonical mask at the earliest tick (2d + 1 for distance d). There were no timeouts, extra probe columns or timing retries. Longest reference paths were 1,496 and 1,510 steps. Maximum recorded drift was about 1.19 × 10⁻⁷.
- Hardware was a 12-core Apple M4 Pro running macOS 27.4, Python 3.11.15, NumPy 2.4.6 and PyTorch 2.16.0. Median block-start loads were 8.07 and 7.30. Both runs used frozen D2.2 fits 110201–110208, full squaring, temperature 0.24 and the stay gate. No training or Jacobian probes ran.
- We pushed the protocol at `f3d941e` and measurement code at `cfca13a` before generating test inputs. An app restart stopped the first input build after 50 of 76 panels, before warmup or timed calls. We preserved the partial cache and checked every array against the rebuilt panels. All matched. Session two started at `bdb0d8a` with the identical measurement hash. Both used the checksum-verified D3.0 archive.
- The [device and fresh S896 measurements](follow-up.md) are separate. They add 49,408 unique layouts to the exclusion set. Neither is included in the routing tables or the interactive explorer.

Install the [dependencies](../../code/requirements.txt) and run from the repository root. The offline audit regenerates the input panels from seeds, checks the source hash and fit pins, and validates timing order, quotas, assignments, work, references and decisions without a GPU.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
out="$(mktemp -d)"
python3 -m scripts.d31.report --out "$out/report.html" > "$out/summary.json"
cmp experiments/d31/results.html "$out/report.html"
cmp experiments/d31/summary.json "$out/summary.json"
python3 -m pytest -q code/tests/test_d31.py
```

For new timings, run two processes on a Mac with Metal, clang++ and the macOS SDK. Use separate, fresh destinations. The default command regenerates the exclusions. The optional `--prior-archive` argument accepts only the D3.0 study ZIP pinned in the [protocol](protocol.md).

```sh
python3 -m scripts.d31.run first --out "$out/first.json" --cache "$out/first"
python3 -m scripts.d31.run second --out "$out/second.json" --cache "$out/second"
```

## Next test

For D3.2, test Step8 with and without the Axes tie-breaker on new mixtures around the 192-to-256 transition. Keep an ordered Fixed256 control with the same tie-breaker so the two effects can be separated. Include both Q = 127 and Q = 128, preserve natural-frequency batches for an overall estimate, and count the independent batches that actually change. Keep Half forks as a separate challenge. It showed a cost from using the GPU where the CPU-only option won, which an ordering change alone may leave unresolved.
