"""Exploratory repeatability checks. No registered verdict depends on them."""

from collections import Counter
import json
from .design import ROOT, SESSIONS, COHORTS, REPEATS
from .metrics import inside, spread


def analyze(doc):
    main = [b for b in doc["blocks"] if b["batch"] in COHORTS["main"]]

    def same(b, a, k):
        return (
            b["scores"]["cpu_order"][a] == b["scores"]["cpu_order"][k]
            and b["trials"][a]["gpu_small"] == b["trials"][k]["gpu_small"]
        )

    def misses(arm, repeat):
        failed = [b for b in main if not inside(b["result"], arm, "original")]
        return dict(
            n=len(failed),
            matched=sum(same(b, arm, b["result"]["best"]) for b in failed),
            repeated=sum(not inside(b["result"], repeat, "repeat") for b in failed),
            repeat_only=sum(
                inside(b["result"], arm, "original")
                and not inside(b["result"], repeat, "repeat")
                for b in main
            ),
        )

    # Re-measure the winning control itself. It uses the identical allocation
    # and code path as the original, in different positions in the block.
    def control_slip(b):
        r = b["result"]
        k = r["best"]
        rep = {"fixedaxes": "fixedrepeat", "flex8": "flexrepeat"}[k]
        t = r["twice_ns"]
        return 10 * t[rep] > 11 * t[k]

    failures = Counter(
        b["batch"]
        for b in doc["blocks"]
        if not inside(b["result"], "floor128", "original")
    )
    examples = {}
    for name in ("S767-16", "Half forks"):
        group = [b for b in doc["blocks"] if b["batch"] == name]
        first = group[0]
        arms = ("floor128", "flex8")
        examples[name] = dict(
            q=first["scores"]["eligible"],
            broad=first["scores"]["broad"],
            quotas={k: sum(first["trials"][k]["gpu_small"]["families"]) for k in arms},
            mean_ms={
                k: sum(b["result"]["twice_ns"][k] for b in group) / len(group) / 2e6
                for k in arms
            },
        )

    return dict(
        natural_pairs=len(main),
        all_floor_misses=dict(failures),
        examples=examples,
        changed=[
            name
            for name in COHORTS["main"]
            if any(
                b["batch"] == name and not same(b, "floor128", "direct256")
                for b in main
            )
        ],
        floor=misses("floor128", "floorrepeat"),
        direct=misses("direct256", "directrepeat"),
        spread_over_10={
            k: sum(spread(b["result"], k, rep) for b in main)
            for rep, k in REPEATS.items()
        },
        faster_control_repeat_misses=sum(map(control_slip, main)),
    )


if __name__ == "__main__":
    for s in SESSIONS:
        print(
            s,
            json.dumps(
                analyze(json.loads((ROOT / f"{s}.json").read_bytes())), indent=2
            ),
        )
