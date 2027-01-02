"""The complete D3.7 calibration, comparison and latency miss ledger."""

from scripts.d33.tables import table
from .design import COUNT, COHORTS, SESSIONS, PASSES
from .metrics import MODES, SCALE, inside, split


def pct(n):
    return f"{n:+.3f}%" if n is not None else "—"


def tables(study, stats):
    out = [
        "# D3.7 · Calibration and timing ledger",
        "[Findings](README.md) · [Protocol](protocol.md) · [Explorer](results.html) · [Unrounded results](summary.json)",
        "Short runs two calibration calls. Long runs six independent calls. Each pass receives its own warmup and pays the full price over 528 requests. Each original has a separately timed repeat. Positive savings favor the calibrated policy.",
        "## Decisions by fit",
        "First pair reconstructs the choice from the first two calls inside the long pass. Short is a separate live measurement. Price includes the calls and the decision. Rates are microseconds per request.",
    ]
    fits, quality, order, groups = [], [], [], []
    for s in SESSIONS:
        d = stats["sessions"][s]
        for f in d["fits"]:
            fits.append(
                [
                    s,
                    f["seed"],
                    f["first"],
                    f["short"],
                    f["long"],
                    f["initial_long"],
                    *(f"{f[m + '_ns'] / 1e6:.3f}" for m in PASSES),
                    *(f"{f[m + '_ns'] / COUNT / 1e3:.2f}" for m in PASSES),
                ]
            )
        q = d["quality"]
        quality.append(
            [
                s,
                q["settled"],
                q["above"],
                f"{d['load']:.2f}",
                f"{q['max_interval_ns'] / 1e9:.3f}",
                f"{q['max_skew_ns'] / 1e9:.5f}",
                len(q["gaps"]),
                q["clean"],
            ]
        )
        for first, results in [("all", d["length"]), *d["first"].items()]:
            for mode, v in results.items():
                order.append(
                    [
                        s,
                        first,
                        mode,
                        v["n"],
                        pct(v["vs_long"]),
                        pct(v["vs_direct"]),
                        pct(v["normalized"]),
                    ]
                )
        for method in PASSES:
            for name, g in d[method].items():
                for mode, (arm, *_) in MODES.items():
                    m = g[mode]
                    if not g["n"]:
                        continue
                    groups.append(
                        [
                            s,
                            method,
                            name,
                            mode,
                            g["n"],
                            g["changed"],
                            f"{m['raw_ms']:.4f}",
                            f"{m['charged_ms'][arm]:.4f}",
                            m["within"][arm],
                            *[
                                cell
                                for ref in ("direct", "switch")
                                for cell in (
                                    pct(m[ref]["saving"]),
                                    f"{m[ref]['batch_wins']}/{m[ref]['batches']}",
                                )
                            ],
                        ]
                    )
    out.extend(
        [
            table(
                "Session/Fit/First/Short/Long/First pair/Short ms/Long ms/Short µs/Long µs",
                fits,
                3,
            ),
            "## Timing integrity",
            table(
                "Session/Settled/Load > 32/Median load/Longest s/Max skew s/Gaps/Clean",
                quality,
            ),
            "Intervals start before the first pass warmup. The summary records every flagged interval by zero-based block number.",
            "## Natural sweep by order",
            "Short savings over Long, the Short pass’s Direct256 and the ratio of each pass to its own Direct256. The order breakdown is descriptive.",
            table("Session/First/Call/Pairs/vs Long/vs Direct/Normalized", order, 3),
            "## All cohort comparisons",
            "Changed counts allocation differences from Direct256 in the same pass. Controlled scores only L = 640. Crossover scores the disputed subset of extra. Unchanged subsets include any matching allocations inside the disputed range. Inside counts pairs within 10% of the faster matched control. Wins compare batch means. Times are milliseconds.",
            table(
                "Session/Pass/Group/Call/Pairs/Changed/Raw/Charged/Inside/vs Direct/Wins/vs Switch/Wins",
                groups,
                4,
            ),
        ]
    )
    for group, names in COHORTS.items():
        means, misses = [], []
        for s in SESSIONS:
            for name in names:
                for method in PASSES:
                    rows = [
                        r
                        for r in study["sessions"][s]["rows"]
                        if r["method"] == method and r["batch"] == name
                    ]
                    r = rows[0]
                    p = split(rows)
                    u = p["original"]["charged_ms"]
                    means.append(
                        [
                            s,
                            name,
                            method,
                            r["eligible"],
                            r["broad"],
                            p["changed"],
                            *(
                                f"{u[k]:.3f}"
                                for k in (
                                    "flex8",
                                    "fixedaxes",
                                    "direct256",
                                    "switch640",
                                    "calibrated",
                                )
                            ),
                            f"{p['repeat']['charged_ms']['calrepeat']:.3f}",
                            p["original"]["within"]["calibrated"],
                            p["repeat"]["within"]["calrepeat"],
                        ]
                    )
                    for r in rows:
                        u = r["units"]
                        for mode, (arm, direct, switch, flex, fixed) in MODES.items():
                            best = min((flex, fixed), key=u.get)
                            for k in (arm, direct, switch):
                                if not inside(r, k, mode):
                                    misses.append(
                                        [
                                            s,
                                            name,
                                            method,
                                            r["seed"],
                                            k,
                                            r["quota"][k],
                                            best,
                                            f"{u[best] / SCALE:.3f}",
                                            f"{u[k] / SCALE:.3f}",
                                            pct(100 * (u[k] - u[best]) / u[best]),
                                            "yes" if r["matched"][k] else "no",
                                        ]
                                    )
        out.extend(
            [
                f"## {group.title()} batches",
                "Q and L count wall scores at most five and 15. Each entry averages eight fit medians. The last two columns count adaptive pairs inside the ceiling on original and repeat.",
                table(
                    "Session/Batch/Pass/Q/L/Changed/Flex8/FixedAxes/Direct/Switch/Paid/Repeat/Inside/Rep",
                    means,
                    3,
                ),
                f"### {group.title()} misses",
                "Same means the ordered CPU and GPU assignments match the faster control for that measurement. All times are milliseconds.",
                table(
                    "Session/Batch/Pass/Fit/Policy/GPU/Best/Best ms/Time/Excess/Same",
                    misses,
                    5,
                )
                if misses
                else "All pairs within 10%.",
            ]
        )
    return "\n\n".join(out) + "\n"
