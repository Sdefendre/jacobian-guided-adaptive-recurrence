# D3.5 lead · What would switching at 640 change?

[Findings](README.md) · [Supplemental prediction](second-prediction.md) · [Every mixture](details.md)

The reversed additional batches supported a split at L = 640, but natural S512 went the other way. This **exploratory estimate** uses the recordings after both sessions. It does not time a new dispatcher.

Keep Direct256 except where 0 < Q < 256 and 640 ≤ L < 768. There, use the actual LowJump timing. The choice uses only input wall counts. Keep the faster original control as the reference on every pair. The two source rules occupied different positions in the timing schedule and used different branch logic, so a live test must charge all costs again.

| Group | Session | Substituted pairs | Direct256 inside | Estimate inside | Estimated ms | Saved vs Direct256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Main | First | 8 | 89/96 | 90/96 | 11.953 | +0.35% |
| Main | Second | 8 | 95/96 | 94/96 | 9.885 | −0.15% |
| Extra | First | 24 | 110/128 | 119/128 | 9.510 | +1.39% |
| Extra | Second | 24 | 121/128 | 125/128 | 8.085 | +0.66% |
| Transfer | First | 0 | 57/64 | 57/64 | 15.620 | 0.00% |
| Transfer | Second | 0 | 62/64 | 62/64 | 12.726 | 0.00% |

The estimate recovers 13 additional pairs (231 to **244 of 256**). Natural coverage is unchanged at 184/192. Transfer never switches. In the second session the two fresh S512 batches had identical Q and L. Switching helped one and hurt the other. One batch per setting would be weak evidence for choosing a threshold.

Five of eight original natural misses already used the same ordered assignments as the faster control. The next study could record when the final CPU job completes and when the GPU finishes, keeping the original caller clock and matched repeats. That would help distinguish a poor allocation from variation on identical assignments. Repeat each side of L = 640 on fresh batches and track Q = 127 and 128 separately. Keep the 192/192 target.

## Recalculate

Run from the repository root. The final two columns count ordered matches with the faster original control and original Direct256 misses among those matches.

```python
import json
from pathlib import Path
from statistics import median

for session in ("first", "second"):
    doc = json.loads(Path(f"experiments/d34/{session}.json").read_bytes())
    for group in ("main", "extra", "transfer"):
        count = swaps = original = estimate = outside = same = missed_same = 0
        for b in doc["blocks"]:
            name = b["batch"]
            cohort = "extra" if "-" in name else "main" if name.startswith("S") else "transfer"
            if group != cohort:
                continue
            score, trials = b["scores"], b["trials"]
            t = {k: median(v["wall_ns"]) for k, v in trials.items()}
            best = min(("flex8", "fixedaxes"), key=t.get)
            match = (score["cpu_order"][best] == score["cpu_order"]["direct256"]
                     and trials[best]["gpu_small"] == trials["direct256"]["gpu_small"])
            same += match
            missed_same += match and 10 * t["direct256"] > 11 * t[best]
            switch = 0 < score["eligible"] < 256 and 640 <= score["broad"] < 768
            proxy = t["lowjump"] if switch else t["direct256"]
            count += 1
            swaps += switch
            original += t["direct256"]
            estimate += proxy
            outside += 10 * proxy > 11 * t[best]
        print(session, group, swaps, count - outside, count,
              round(estimate / count / 1e6, 3), round(100 * (1 - estimate / original), 2),
              same, missed_same)
```
