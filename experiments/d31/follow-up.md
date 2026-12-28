# Does the order of the same 256 GPU cases matter?

**Yes on the batches that changed, with a small benefit overall.** On fresh S896 inputs, the tie-breaker altered only two of 24 batches. It saved 13.23% of caller time in those two, winning all 16 paired fit comparisons. Over all 24 batches it saved **1.00%**, with 95 wins in 192 pairs. That is a narrow scheduling result on the Apple M4 Pro. Both versions use the Fixed256 GPU quota. This follow-up does not change the [adaptive routing result](README.md).

[Diagnostic plan](packing-plan.md) · [GPU calls](packing.jsonl) · [Fresh test plan](confirmation-plan.md) · [First recording](confirm-first.json) · [Second recording](confirm-second.json)

## Why try a tie-breaker?

Some live main batches with 127 qualifying cases had longer Fixed256 device times than batches with 128, even when the GPU got exactly 64 islands, 64 rooms and 128 slaloms. The original sort ranks the total number of sampled lines that look blocked. That puts cases with the same score next to each other without distinguishing between walls in one direction and walls in two directions.

**Axes** looks only at selected cases scoring six. It puts cases with evidence from both rows and columns first, then those with evidence from one orientation. Both groups keep input order. It changes neither the GPU membership nor the CPU queue. It sees no label, solution length or timing.

## Device experiment on previously seen inputs

We specified [three permutations](packing-plan.md) after inspecting the live recordings, then timed them on the original 24 main batches. Stable preserves the Fixed256 order. Swap starts from Axes and exchanges just positions 128 and 129, counting from one. Those positions lie on opposite sides of a four-case boundary in the [packed Metal kernel](../../code/scripts/d22/metal.py).

Each fit and batch ran all six permutations of the three treatments as timing rounds. Each number below averages the per-block medians of six Metal command durations. GPU-only time excludes the CPU queue, sorting, preparation and restoration. We checked the same cases, path masks, ticks and per-maze work after inverting each permutation.

| Axes order | Batches | Stable ms | Axes ms | Swap ms | Axes wins vs Stable | Saved vs Stable |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Changed | 7 | 7.139 | 5.371 | 7.121 | 56/56 | 24.76% |
| Unchanged | 17 | 5.596 | 5.586 | 7.133 | 67/136 | 0.18% |
| All | 24 | 6.046 | 5.523 | 7.129 | 123/192 | 8.65% |

Axes beat Swap on 185/192 comparisons. Moving two cases across the boundary was enough to substantially change device time. This is consistent with a cost from separating expensive cases across groups. We did not capture a hardware trace and cannot identify the specific cause. The 56 wins share just seven batches.

## New S896 inputs with full caller time

We registered a [separate test](confirmation-plan.md) at `ecf5d42` and froze the implementation at `ba635de` before generating the new inputs. Both processes used the same confirmation code. Each measured twelve independent batches of 64 islands, 64 rooms, 896 slaloms and 1,024 forks, each paired with the session's 128 shared large grids. We retained all 24 batches. The second process reversed the fit and batch orders. The two conditions alternated first position over ten rounds. All comparisons include scanning, tie-breaking, transfers, solving, waiting and output restoration.

| Session | Batches | Stable ms | Axes ms | Saved | Wins | Within 10% | Largest slowdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | All 12 | 8.939 | 8.900 | 0.43% | 42/96 | 96/96 | 6.51% |
| First | Changed (slot 6) | 9.843 | 8.864 | 9.95% | 8/8 | 8/8 | None |
| First | Same 11 | 8.856 | 8.904 | −0.53% | 34/88 | 88/88 | 6.51% |
| Second | All 12 | 8.422 | 8.286 | 1.61% | 53/96 | 96/96 | 4.55% |
| Second | Changed (slot 7) | 9.308 | 7.754 | 16.70% | 8/8 | 8/8 | None |
| Second | Same 11 | 8.342 | 8.335 | 0.08% | 45/88 | 88/88 | 4.55% |

**The follow-up met its own replication criterion.** Mean caller time fell both overall and on changed batches in both sessions. All 192 pairs stayed within 10% of Stable. Pooling the 22 unchanged batches, Axes took 0.23% more time. The gains depend on how often this particular tie occurs. Only one batch changed per session, and the eight fits reuse those layouts.

The device experiment comprised 3,456 calls and 884,736 repeated predictions. The fresh test added 49,408 unique layouts, 3,840 full requests and 8,355,840 repeated predictions. The path and earliest tick checks passed. Neither experiment used model training or Jacobian probes.

## Reproduction

From the repository root with the [dependencies](../../code/requirements.txt) installed, run the tests to regenerate all earlier inputs, validate the saved assignments and check the timing records. The main [results explorer](results.html) covers the original routing test only.

```sh
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 -m pytest -q code/tests/test_d31.py
python3 - <<'PY'
import json
from scripts.d31 import packing, confirm
from scripts.d31.design import ROOT, SESSIONS
records = [json.loads(line) for line in (ROOT / "packing.jsonl").read_text().splitlines()]
print(packing.summary(records))
for session in SESSIONS:
    print(confirm.summarize(json.loads((ROOT / f"confirm-{session}.json").read_bytes())["blocks"]))
PY
```

To collect new timings on a Mac with Metal, use the main recording caches as `first` and `second`. The extracted study archive places them under `data`. The two confirmation runs also require the pinned D3.0 archive for exclusion checks. The second verifies the regenerated first input manifest against this repository.

```sh
out="$(mktemp -d)"
first=data/d31-first
second=data/d31-second
python3 -m scripts.d31.packing --first "$first" --second "$second" --out "$out/packing.jsonl"
for s in first second
do
  python3 -m scripts.d31.confirm "$s" --first "$first" --second "$second" \
    --archive ../JGAR-D30-study.zip --cache "$out/$s" --out "$out/$s.json"
done
```

Future studies should exclude all **418,176** layouts through this follow-up. After rebuilding the main sessions with `scripts.d31.data.generate`, apply `scripts.d31.confirm.generate` to the same exclusion set for first and second, checking both manifests.
