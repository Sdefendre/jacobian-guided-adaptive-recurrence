"""Published calibration ledger, all batch means and individual ceiling misses."""

from scripts.d33.tables import table
from .design import COHORTS, SESSIONS, COUNT
from .report import SCALE, MODES


def tables(study, stats):
    out = [
        "# D3.6 · Timing ledger",
        "[Findings](README.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Unrounded results](summary.json)",
        "All times are milliseconds unless marked otherwise. Each fit uses its own six calibration calls. The full price includes the decision and is spread over 528 calls. Recovery is the minimum number of requests per fit to cover the charge at the observed raw mean saving over Direct256 across all 44 batches. A dash indicates no positive saving.",
        "## Independent calibration",
    ]
    fits = []
    comparisons = []
    quality = []
    for s in SESSIONS:
        data = stats["sessions"][s]
        for c in data["fits"]:
            fits.append(
                [
                    s,
                    c["seed"],
                    f"{c['cpu128_ns'] / 1e6:.4f}",
                    f"{c['metal256_ns'] / 1e6:.4f}",
                    c["choice"],
                    f"{c['price_ns'] / 1e6:.4f}",
                    f"{c['price_ns'] / COUNT / 1e3:.2f}",
                    c["recover_requests"] or "—",
                    c["repeat_recover_requests"] or "—",
                ]
            )
        q = data["quality"]
        quality.append(
            [
                s,
                q["settled"],
                q["above"],
                f"{data['load']:.2f}",
                f"{q['max_interval_ns'] / 1e9:.3f}",
                f"{q['max_skew_ns'] / 1e9:.4f}",
                len(q["gaps"]),
                q["clean"],
            ]
        )
        for name, p in data["groups"].items():
            for mode in MODES:
                r = p[mode]
                if not r["n"]:
                    continue
                comparisons.append(
                    [
                        s,
                        name,
                        mode,
                        r["n"],
                        p["changed"],
                        f"{r['raw_pct']:+.2f}%",
                        f"{r['charged_pct']:+.2f}%",
                        f"{r['wins']}/{r['batches']}",
                        r["recover_requests"] or "—",
                    ]
                )
    out.extend(
        [
            table(
                "Run/Fit/CPU 128/Metal 256/Pick/Price/Charge µs/Recovery/Repeat", fits
            ),
            "## Recording quality",
            table(
                "Run/Settled/Load > 32/Median load/Longest interval s/Max skew s/Gaps/Clean",
                quality,
            ),
            "Intervals include work between completed blocks, starting immediately before the first calibration. See the JSON summary for every flagged interval and its zero-based block index.",
            "## Savings over Direct256",
            "Positive percentages favor calibration. Changed counts pairs where the device split differed. Unchanged includes choices that agreed with Direct256 in the disputed range. Outside excludes the entire disputed range. Controlled scores only L = 640. Crossover includes only the disputed range. Rows can overlap. Wins count lower charged batch means. Repeats compare CalRepeat with DirectRepeat.",
            table(
                "Run/Group/Call/Pairs/Changed/Raw/Charged/Wins/Recovery", comparisons, 3
            ),
        ]
    )
    for group, names in COHORTS.items():
        means, misses = [], []
        for s in SESSIONS:
            for name in names:
                rows = [r for r in study["sessions"][s]["rows"] if r["batch"] == name]
                p = stats["sessions"][s]["batches"][name]
                first = rows[0]
                means.append(
                    [
                        s,
                        name,
                        first["eligible"],
                        first["broad"],
                        p["changed"],
                        *(
                            f"{p['charged_ms'][k]:.3f}"
                            for k in (
                                "flex8",
                                "fixed128",
                                "fixedaxes",
                                "direct256",
                                "calibrated",
                                "directrepeat",
                                "calrepeat",
                            )
                        ),
                        *(p[m]["within"] for m in MODES),
                    ]
                )
                for r in rows:
                    line = []
                    for mode, (arm, direct, _, fixed, flex) in MODES.items():
                        u = r["units"]
                        best = min((flex, fixed), key=u.get)
                        for k in (arm, direct):
                            if 10 * u[k] > 11 * u[best]:
                                line.append(
                                    [
                                        s,
                                        name,
                                        r["seed"],
                                        k,
                                        r["quota"][k],
                                        best,
                                        f"{u[best] / SCALE:.3f}",
                                        f"{u[k] / SCALE:.3f}",
                                        f"{100 * (u[k] / u[best] - 1):.2f}%",
                                    ]
                                )
                    misses.extend(line)
        out.extend(
            [
                f"## {group.title()} batches",
                "Each entry averages eight fit medians. Q and L count scores at most five and 15. The last two columns count calibrated pairs within 10% of the faster matched control, out of eight. Repeats use the repeat controls.",
                table(
                    "Run/Batch/Q/L/Changed/Flex8/128/256/Direct/Cal/Direct rep/Cal rep/Inside/Rep",
                    means,
                ),
                f"### {group.title()} misses",
                table("Run/Batch/Fit/Arm/GPU/Control/Best/Time/Excess", misses, 4)
                if misses
                else "All pairs within 10%.",
            ]
        )
    return "\n\n".join(out) + "\n"
