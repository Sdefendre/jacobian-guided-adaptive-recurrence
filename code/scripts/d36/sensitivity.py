"""Post hoc price sensitivity, holding the original timed calls fixed."""

import json
from statistics import median

from .design import COUNT, COHORTS, ROOT, SEEDS, SESSIONS, calibration_order
from .report import MODES


def first_pair(rec):
    """Use only the first observation of each device. Keep full decision time."""
    calls = rec["calls"][:2]
    by_arm = {r["arm"]: r for r in calls}
    cpu = by_arm["fixed128"]["finish_ns"][0]
    metal = by_arm["fixedaxes"]["finish_ns"][2]
    return (256 if cpu > metal else 128), sum(r["wall_ns"] for r in calls) + rec[
        "decision_ns"
    ]


def estimate(session, doc):
    prices = {}
    changed = []
    for seed in SEEDS:
        rec = doc["calibrations"][str(seed)]
        if [c["arm"] for c in rec["calls"]] != calibration_order(session, seed):
            raise ValueError("Changed calibration sequence")
        choice, prices[seed] = first_pair(rec)
        if choice != rec["decision"]["choice"]:
            changed.append(seed)
    if changed:
        # Repricing is only meaningful when dispatch would be identical.
        return dict(different_fits=changed)
    rows = [r for r in doc["blocks"] if r["batch"] in COHORTS["main"]]
    if len(rows) != len(SEEDS) * len(COHORTS["main"]):
        raise ValueError("Missing natural pairs")
    results = {}
    for mode, (cal, direct, _, fixed, flex) in MODES.items():
        total = base = within = 0
        for r in rows:
            # Twice the uncharged median times 528. No dispatches are replaced.
            a, d, h, f = (
                int(2 * median(r["trials"][k]["wall_ns"])) * COUNT
                for k in (cal, direct, fixed, flex)
            )
            a += 2 * prices[r["seed"]]
            total += a
            base += d
            within += 10 * a <= 11 * min(f, h)
        results[mode] = dict(estimated_pct=100 * (base - total) / base, within=within)
    return dict(
        different_fits=changed,
        estimated_charge_us=sum(prices.values()) / len(prices) / COUNT / 1e3,
        **results,
    )


if __name__ == "__main__":
    for session in SESSIONS:
        print(
            session,
            estimate(session, json.loads((ROOT / f"{session}.json").read_bytes())),
        )
