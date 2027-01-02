"""Predeclared comparisons on exact cost-adjusted median units."""

from .design import COUNT, COHORTS, SESSIONS, PASSES, CANDIDATES, pass_order, verdict

MODES = {
    "original": ("calibrated", "direct256", "switch640", "flex8", "fixedaxes"),
    "repeat": (
        "calrepeat",
        "directrepeat",
        "switchrepeat",
        "flexrepeat",
        "fixedrepeat",
    ),
}
SCALE = 2 * COUNT * 1e6


def total(rows, key):
    return sum(r["units"][key] for r in rows)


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
        pair_wins=sum(r["units"][arm] < r["units"][baseline] for r in rows),
        passed=a < b and 2 * wins > len(names),
    )


def inside(r, k, mode):
    *_, flex, fixed = MODES[mode]
    u = r["units"]
    return 10 * u[k] <= 11 * min(u[flex], u[fixed])


def split(rows):
    result = dict(n=len(rows), changed=sum(r["changed"] for r in rows))
    if rows:
        result["candidates"] = {k: verdict(rows, k) for k in CANDIDATES}
    for mode, (arm, direct, switch, flex, fixed) in MODES.items():
        keys = MODES[mode]
        result[mode] = dict(
            charged_ms={k: total(rows, k) / len(rows) / SCALE for k in keys}
            if rows
            else {},
            raw_ms=sum(r["twice_ns"][arm] for r in rows) / len(rows) / 2e6
            if rows
            else None,
            within={
                k: sum(inside(r, k, mode) for r in rows) for k in (arm, direct, switch)
            },
            direct=compare(rows, arm, direct),
            switch=compare(rows, arm, switch),
        )
    return result


def shorter(rows):
    """Compare the paired passes directly and relative to their own Direct256."""
    short, long = ([r for r in rows if r["method"] == m] for m in PASSES)

    def keys(part):
        return sorted((r["seed"], r["batch"]) for r in part)

    if not short or keys(short) != keys(long):
        raise ValueError("Unpaired passes")
    output = {}
    for mode, (arm, direct, *_) in MODES.items():
        a, b = total(short, arm), total(long, arm)
        x, y = total(short, direct), total(long, direct)
        output[mode] = dict(
            n=len(short),
            vs_long=100 * (b - a) / b,
            vs_direct=100 * (x - a) / x,
            normalized=100 * (b * x - a * y) / (b * x),
            passed=a < b and a < x and a * y < b * x,
        )
    return output


def describe(session, rows):
    result = {}
    for method in PASSES:
        subset = [r for r in rows if r["method"] == method]
        groups = {
            k: [r for r in subset if r["batch"] in names]
            for k, names in COHORTS.items()
        }
        groups["controlled"] = [
            r for r in groups["boundary"] if r["broad"] == 640 and r["disputed"]
        ]
        groups["crossover"] = [r for r in groups["extra"] if r["disputed"]]
        for k in COHORTS:
            groups[k + "_unchanged"] = [r for r in groups[k] if not r["changed"]]
        result[method] = {k: split(group) for k, group in groups.items()}
    natural = [r for r in rows if r["batch"] in COHORTS["main"]]
    result["length"] = shorter(natural)
    result["first"] = {
        m: shorter([r for r in natural if pass_order(session, r["seed"])[0] == m])
        for m in PASSES
    }
    return result


def decisions(parts, clean):
    arithmetic = dict(
        primary=all(
            parts[s]["short"]["main"]["candidates"]["calibrated"]["passed"]
            for s in SESSIONS
        ),
        shorter=all(parts[s]["length"][m]["passed"] for s in SESSIONS for m in MODES),
    )
    for group in ("controlled", "crossover"):
        arithmetic[group] = all(
            parts[s]["short"][group][m][k]["passed"]
            for s in SESSIONS
            for m in MODES
            for k in ("direct", "switch")
        )
    return dict(
        clean=clean,
        arithmetic=arithmetic,
        confirmed={k: v and clean for k, v in arithmetic.items()},
    )
