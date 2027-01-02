"""Exploratory checks on the registered short passes. No gate depends on these."""

from collections import Counter
import json

from .design import ROOT, SESSIONS, COHORTS
from .metrics import MODES, inside


def analyze(doc):
    short = [b for b in doc["blocks"] if b["method"] == "short"]
    main = [b for b in short if b["batch"] in COHORTS["main"]]
    misses = Counter(total=0, same=0, raw=0, repeated=0)
    variation = Counter()
    for b in main:
        r = b["result"]
        u = r["units"]
        for arm, rep in zip(MODES["original"], MODES["repeat"], strict=True):
            variation[arm] += 10 * max(u[arm], u[rep]) > 11 * min(u[arm], u[rep])
        if not inside(r, "calibrated", "original"):
            misses["total"] += 1
            best = r["best"]
            cpu = b["scores"]["cpu_order"]
            trials = b["trials"]
            misses["same"] += (
                cpu["calibrated"] == cpu[best]
                and trials["calibrated"]["gpu_small"] == trials[best]["gpu_small"]
            )
            misses["repeated"] += not inside(r, "calrepeat", "repeat")
            misses["raw"] += 10 * r["twice_ns"]["calibrated"] > 11 * r["twice_ns"][best]
    strata = {}
    for q in (127, 128):
        sample = [
            b["result"]["units"]
            for b in short
            if b["batch"] in COHORTS["boundary"]
            and (b["scores"]["eligible"], b["scores"]["broad"]) == (q, 640)
        ]
        if len(sample) != 16:
            raise ValueError("Missing controlled observations")
        strata[str(q)] = {}
        for call, (arm, direct, switch, *_) in MODES.items():
            strata[str(q)][call] = {
                k: 100 * (1 - sum(u[arm] for u in sample) / sum(u[k] for u in sample))
                for k in (direct, switch)
            }
    return dict(
        misses=dict(misses),
        repeat_spread_over_10pct=dict(variation),
        controlled_savings=strata,
    )


if __name__ == "__main__":
    for s in SESSIONS:
        print(
            s,
            json.dumps(
                analyze(json.loads((ROOT / f"{s}.json").read_bytes())), indent=2
            ),
        )
