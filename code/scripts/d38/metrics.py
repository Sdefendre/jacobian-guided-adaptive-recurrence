"""Frozen original and repeat comparisons on exact double medians."""

from .design import COHORTS, BOUNDARY, REPEATS, SESSIONS, CANDIDATES, verdict

MODES = {
    "original": ("floor128", "direct256", "fixed64", "flex8", "fixedaxes"),
    "repeat": (
        "floorrepeat",
        "directrepeat",
        "fixed64repeat",
        "flexrepeat",
        "fixedrepeat",
    ),
}
SCALE = 2e6


def total(rows, key):
    return sum(r["twice_ns"][key] for r in rows)


def compare(rows, arm, baseline):
    """Positive savings favor the first policy. Batch wins use all paired fits."""
    names = sorted({r["batch"] for r in rows})
    a = total(rows, arm)
    b = total(rows, baseline)
    wins = 0
    for name in names:
        part = [r for r in rows if r["batch"] == name]
        wins += total(part, arm) < total(part, baseline)
    return dict(
        saving=100 * (b - a) / b if b else None,
        batches=len(names),
        batch_wins=wins,
        pair_wins=sum(r["twice_ns"][arm] < r["twice_ns"][baseline] for r in rows),
        passed=a < b and 2 * wins > len(names),
    )


def inside(r, k, mode):
    *_, flex, fixed = MODES[mode]
    u = r["twice_ns"]
    return 10 * u[k] <= 11 * min(u[flex], u[fixed])


def spread(row, a, b):
    x, y = (row["twice_ns"][k] for k in (a, b))
    return 10 * max(x, y) > 11 * min(x, y)


def split(rows):
    result = dict(
        n=len(rows),
        changed=sum(r["changed"] for r in rows),
        spreads={a: sum(spread(r, a, b) for r in rows) for b, a in REPEATS.items()},
    )
    if rows:
        result["candidates"] = {k: verdict(rows, k) for k in CANDIDATES}
    for mode, (arm, direct, small, flex, fixed) in MODES.items():
        result[mode] = dict(
            ms={k: total(rows, k) / len(rows) / SCALE for k in MODES[mode]}
            if rows
            else {},
            within={
                k: sum(inside(r, k, mode) for r in rows) for k in (arm, direct, small)
            },
            direct=compare(rows, arm, direct),
            fixed64=compare(rows, arm, small),
            fixed256=compare(rows, arm, fixed),
            flex=compare(rows, arm, flex),
            finish={
                k: dict(
                    cpu_ms=sum(r["finish"][k]["cpu"] for r in rows) / len(rows) / SCALE,
                    metal_ms=sum(r["finish"][k]["metal"] for r in rows)
                    / len(rows)
                    / SCALE,
                    cpu_last=sum(r["finish"][k]["last"] for r in rows),
                    calls=12 * len(rows),
                )
                for k in MODES[mode]
            }
            if rows
            else {},
        )
    return result


def describe(rows):
    natural = (*COHORTS["main"], *COHORTS["extra"])
    parts = {
        g: [r for r in rows if r["batch"] in names] for g, names in COHORTS.items()
    }
    for changed, name in enumerate(("unchanged", "changed")):
        parts[name] = [
            r for r in rows if r["batch"] in natural and r["changed"] == changed
        ]
    for q in (127, 128):
        for s in (511, 512, 513):
            parts[f"q{q}l{s + 128}"] = [
                r for r in rows if BOUNDARY.get(r["batch"]) == (q, s)
            ]
    parts["all"] = rows
    return {k: split(part) for k, part in parts.items()}


def decisions(parts, clean):
    def both(group, *controls):
        return all(
            parts[s][group][m][k]["passed"]
            for s in SESSIONS
            for m in MODES
            for k in controls
        )

    tests = {
        k: all(parts[s]["main"]["candidates"][k]["passed"] for s in SESSIONS)
        for k in CANDIDATES
    }
    tests.update(
        controlled=both("q127l640", "direct", "fixed64"),
        optimum=both("q127l640", "direct", "fixed64", "fixed256"),
        unconditioned=both("changed", "direct"),
    )
    return dict(
        clean=clean,
        arithmetic=tests,
        confirmed={k: v and clean for k, v in tests.items()},
    )
