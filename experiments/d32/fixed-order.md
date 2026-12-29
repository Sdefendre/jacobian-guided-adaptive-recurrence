# D3.2 · Checking GPU order at a fixed quota of 256

[Findings](README.md) · [Original plan](protocol.md) · [All recordings by batch](details.md)

Each row uses eight model fits on one shuffled batch. FixedAxes and FixedRepeat both apply Axes to the same GPU members as Fixed256. Each percentage is a saving relative to Fixed256, using the ratio of the mean ten-call medians. Positive values mean a shorter time. Moved counts positions with a different grid. The GPU and caller clocks overlap.

The planned contrast was FixedAxes against Fixed256 by whether the order changed. Counting batch wins and comparing FixedRepeat against Fixed256 are additional checks. On the ten changed batches both comparisons show a shorter caller mean in every row. Of 14 unchanged batches only three had a shorter caller mean with FixedAxes and six with FixedRepeat. The repeated arm shares the reference and reuses the layouts.

| Session | Batch | Moved | Caller, Axes | Caller, repeat | GPU, Axes | GPU, repeat |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| First | S128 | 0 | -0.63% | -1.10% | -0.10% | -0.47% |
| First | S512 | 0 | -6.21% | -0.31% | +0.05% | +0.45% |
| First | S704 | 2 | +4.19% | +2.87% | +23.70% | +22.93% |
| First | S768 | 20 | +2.66% | +4.74% | +24.96% | +25.87% |
| First | S831 | 0 | -4.65% | +0.20% | +0.24% | +1.92% |
| First | S832 | 11 | +6.80% | +6.97% | +27.66% | +27.81% |
| First | S864 | 0 | +0.96% | -1.29% | -0.20% | -0.64% |
| First | S895 | 0 | -0.96% | +1.38% | +0.45% | -0.13% |
| First | S896 | 0 | -1.11% | -0.27% | +2.60% | +2.64% |
| First | S897 | 6 | +1.84% | +2.35% | +28.25% | +28.37% |
| First | S960 | 0 | -0.68% | -0.04% | -0.96% | +0.78% |
| First | S1792 | 0 | -2.88% | -0.15% | +0.70% | +0.90% |
| Second | S128 | 0 | -3.25% | +1.83% | -4.36% | +2.42% |
| Second | S512 | 0 | -1.62% | +1.04% | -3.94% | -0.15% |
| Second | S704 | 0 | -1.42% | -0.75% | -0.57% | -0.16% |
| Second | S768 | 0 | +1.12% | -0.29% | -0.75% | +1.70% |
| Second | S831 | 7 | +5.46% | +9.22% | +21.83% | +24.52% |
| Second | S832 | 0 | -3.29% | +1.80% | -2.52% | -2.21% |
| Second | S864 | 9 | +4.54% | +3.92% | +22.12% | +20.83% |
| Second | S895 | 10 | +6.60% | +6.52% | +20.65% | +24.60% |
| Second | S896 | 14 | +5.57% | +4.12% | +21.16% | +22.00% |
| Second | S897 | 2 | +8.06% | +6.89% | +24.20% | +26.65% |
| Second | S960 | 0 | +0.74% | +0.11% | -3.03% | +0.14% |
| Second | S1792 | 24 | +0.19% | +0.12% | +22.69% | +23.70% |

## Recalculate from the original timings

Run from the repository root with Python 3.11. The [full audit](README.md#reproduce) also verifies the ordered assignments and model work.

```python
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

groups = defaultdict(list)
for session in ("first", "second"):
    path = Path("experiments/d32") / f"{session}.json"
    for block in json.loads(path.read_bytes())["blocks"]:
        if block["batch"].startswith("S"):
            groups[session, block["batch"]].append(block)

def saving(blocks, policy, field):
    def total(k):
        return sum(median(b["trials"][k][field]) for b in blocks)
    return f"{100 * (1 - total(policy) / total('fixed256')):+.2f}%"

for (session, batch), blocks in sorted(groups.items(), key=lambda p: (p[0][0], int(p[0][1][1:]))):
    moved = blocks[0]["scores"]["moved"]["fixedaxes"]
    print(session.title(), batch, moved, *(
        saving(blocks, policy, field)
        for field in ("wall_ns", "device_ns")
        for policy in ("fixedaxes", "fixedrepeat")
    ))
```
