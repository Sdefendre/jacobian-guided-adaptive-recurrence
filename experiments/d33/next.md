# D3.4 lead · What if the rule skips 192 for positive Q?

[Back to D3.3](README.md) · [The 256 vs 192 prediction](second-prediction.md)

This estimate was chosen **after both D3.3 sessions**. We used already recorded timings to estimate the direction and size of a possible benefit. No new dispatcher ran. No timings were retried.

Start with EarlyAxes. For 0 < Q < 256 and 768 ≤ L < 1,024, substitute the recorded FixedRepeat time for the EarlyAxes time. This models a jump straight to 256. Elsewhere use EarlyAxes. The repeated fixed call uses the desired membership and order but does not perform the new adaptive decision. It also occupies a different position in the timing schedule. We kept the original Flex8 and FixedAxes controls for scoring. Every selection in the estimate uses wall counts alone.

| Group | Session | Substitutions | Within 10% | Estimate ms | Saved vs EarlyAxes | Saved vs FixedAxes | Saved vs Flex8 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Main | First | 48 | 90/96 | 10.851 | +2.17% | +1.82% | +6.33% |
| Main | Second | 48 | 94/96 | 8.998 | +1.01% | +1.57% | +6.26% |
| Extra | First | 80 | 86/96 | 10.229 | +3.31% | −1.63% | +6.66% |
| Extra | Second | 80 | 87/96 | 8.402 | +1.36% | −1.05% | +4.40% |
| Transfer | First | 0 | 60/64 | 13.740 | 0.00% | +2.40% | +3.96% |
| Transfer | Second | 0 | 63/64 | 11.501 | 0.00% | +0.98% | +2.47% |

This estimate beats both natural control means in both sessions, yet **eight natural pairs still miss**. It trails FixedAxes in both extra sweeps and leaves transfer unchanged. A direct jump alone may not fix the worst cases. A fresh test should keep low-slalom mixtures and the original per-pair limit.

## Recalculate

Run this Python snippet at the repository root.

```python
import json
from pathlib import Path

root = Path("experiments/d33")
for session in ("first", "second"):
    blocks = json.loads((root / f"{session}.json").read_bytes())["blocks"]
    for group in ("main", "extra", "transfer"):
        def cohort(name):
            if "-" in name:
                return "extra"
            return "main" if name.startswith("S") else "transfer"
        rows = [b for b in blocks if cohort(b["batch"]) == group]
        changed = inside = 0
        proxy = early = fixed = flex = 0
        for b in rows:
            t = b["result"]["twice_ns"]
            q, l_count = b["scores"]["eligible"], b["scores"]["broad"]
            swap = 0 < q < 256 and 768 <= l_count < 1024
            candidate = t["fixedrepeat" if swap else "earlyaxes"]
            changed += int(swap)
            inside += int(10 * candidate <= 11 * min(t["flex8"], t["fixedaxes"]))
            proxy += candidate
            early += t["earlyaxes"]
            fixed += t["fixedaxes"]
            flex += t["flex8"]
        print(session, group, changed, inside, len(rows), round(proxy / len(rows) / 2e6,3),
              *(round(100 * (1 - proxy / other),2) for other in (early, fixed, flex)))
```
