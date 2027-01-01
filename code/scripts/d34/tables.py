"""Per-batch D3.4 timings and complete candidate miss tables."""

from .design import CANDIDATES, COHORTS, SESSIONS
from .report import assess, contrast, prediction
from scripts.d33.tables import table

NAMES = {
    "direct256": "Direct256",
    "lowjump": "LowJump",
    "earlyaxes": "EarlyAxes",
    "flex8": "Flex8",
    "fixedaxes": "FixedAxes",
}


def tables(data):
    out = [
        "# D3.4 · All batches and latency misses",
        "[Findings](README.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Summary JSON](summary.json)",
        "Each row averages eight fit medians of ten calls each. Times are milliseconds for the full request. Q and L count small mazes scoring at most five and at most 15. The extra sweep suffix is the slot within that group. The fits share the same layouts in a batch.",
    ]
    bands = []
    for session in SESSIONS:
        result = prediction(data["sessions"][session]["rows"])
        for name, label in (
            ("below", "Extra L < 640"),
            ("above", "Extra L ≥ 640"),
            ("natural", "Natural S512"),
        ):
            for ref, v in result["bands"][name]["comparisons"].items():
                row = [
                    session.title(),
                    label,
                    "Direct256" if ref == "direct256" else "DirectRepeat",
                ]
                if v:
                    row.extend(
                        [
                            f"{v['time']:.3f}",
                            f"{v['ref']:.3f}",
                            f"{v['saving']:+.2f}%",
                            f"{v['batch_wins']}/{v['batches']}",
                            f"{v['batch_losses']}/{v['batches']}",
                            "Yes" if v["supported"] else "No",
                        ]
                    )
                else:
                    row.extend(["—"] * 5 + ["No"])
                bands.append(row)
    out.extend(
        [
            "## Supplemental prediction",
            "The [prediction](second-prediction.md) came from the first session. Only the second tests it. For additional batches where the quotas differ, expect LowJump to lose below 640 and win at or above it on mean time and a strict majority of batch means. Expect it to win natural S512 separately. Wins and losses count batch means from LowJump’s perspective.",
            table(
                "Session/Band/Reference/LowJump ms/Ref ms/Saved/Wins/Losses/As predicted",
                bands,
                3,
            ),
        ]
    )
    for cohort, names in COHORTS.items():
        out.append("## " + cohort.title())
        timings, savings, misses = [], [], []
        for session in SESSIONS:
            label = session.title()
            rows = [r for r in data["sessions"][session]["rows"] if r["batch"] in names]
            for name in names:
                group = [r for r in rows if r["batch"] == name]
                first = group[0]
                order = ["earlyaxes", "direct256", "lowjump"]
                quotas = " / ".join(str(first["quota"][k]) for k in order)
                inside = " / ".join(
                    str(sum(r["within"][k] for r in group)) for k in order
                )

                def time(k):
                    return (
                        f"{sum(r['twice_ns'][k] for r in group) / len(group) / 2e6:.3f}"
                    )

                timings.append(
                    [
                        label,
                        name,
                        first["eligible"],
                        first["broad"],
                        quotas,
                        *map(
                            time,
                            (
                                "flex8",
                                "fixedaxes",
                                "earlyaxes",
                                "direct256",
                                "directrepeat",
                                "lowjump",
                            ),
                        ),
                        inside,
                    ]
                )
                comparisons = [
                    contrast(group, k, c)
                    for k, c in (
                        ("direct256", "earlyaxes"),
                        ("directrepeat", "earlyaxes"),
                        ("lowjump", "direct256"),
                        ("lowjump", "directrepeat"),
                    )
                ]
                savings.append(
                    [
                        label,
                        name,
                        *(f"{v['saving']:+.2f}% ({v['wins']}/8)" for v in comparisons),
                        *(f"{v['within']}/8" for v in comparisons[:2]),
                        *(
                            f"{sum(r['device'][k] for r in group) / len(group):.3f}"
                            for k in order
                        ),
                    ]
                )
            for k in CANDIDATES:
                for m in assess(rows, k)["misses"]:
                    misses.append(
                        [
                            label,
                            m["batch"],
                            m["seed"],
                            NAMES[k],
                            NAMES[m["best"]],
                            f"{m['arm_gpu']} / {m['control_gpu']}",
                            f"{m['arm_ms']:.3f}",
                            f"{m['best_ms']:.3f}",
                            f"{m['overhead']:+.2f}%",
                            "Yes" if m["also_repeat"] else "No",
                            ("Yes" if m["direct_repeat_over"] else "No")
                            if k == "direct256"
                            else "—",
                        ]
                    )
        out += [
            "### Caller means",
            "GPU quotas and inside counts list EarlyAxes, Direct256 and LowJump in that order. Inside uses the 10% limit against the faster of the two original matched controls. DirectRepeat has the same quota as Direct256.",
            table(
                "Session/Batch/Q/L/GPU quotas/Flex8/FixedAxes/EarlyAxes/Direct256/DirectRepeat/LowJump/Inside",
                timings,
            ),
            "### Matched comparisons",
            "Positive savings mean less caller time with the first rule. Parentheses count strict wins. The inside columns use EarlyAxes as reference. Final columns show mean GPU duration in milliseconds, which overlaps CPU work.",
            table(
                "Session/Batch/Direct vs Early/Repeat vs Early/Low vs Direct/Low vs repeat/Direct inside/Repeat inside/Early GPU/Direct GPU/Low GPU",
                savings,
            ),
            "### Every miss",
            "GPU counts and times list the candidate first. The penultimate column checks the same candidate against the faster repeated control. The last checks DirectRepeat against the faster original control on each Direct256 miss.",
            table(
                "Session/Batch/Fit/Rule/Control/GPU counts/Rule ms/Control ms/Overhead/Also vs repeats/DirectRepeat missed",
                misses,
                5,
            )
            if misses
            else "No misses.",
        ]
    return "\n\n".join(out) + "\n"
