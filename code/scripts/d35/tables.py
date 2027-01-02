"""D3.5 per-batch timings, matched repeats and per-miss completion clocks."""

from .design import CANDIDATES, COHORTS, SESSIONS
from .report import assess, compare, within
from scripts.d33.tables import table

LABEL = dict(
    switch640="Switch640", direct256="Direct256", flex8="Flex8", fixedaxes="FixedAxes"
)
ORDER = ("direct256", "switch640", "directrepeat", "switchrepeat")


def tables(study):
    output = [
        "# D3.5 · Batches and latency misses",
        "[Findings](README.md) · [Protocol](protocol.md) · [Explorer](results.html) · [Unrounded summary](summary.json)",
        "Caller times in milliseconds average eight fit medians of ten calls each. Q and L count small mazes with wall scores at most five and 15. GPU counts list Direct256 then Switch640. The final column counts pairs within 10% of the faster original control, in Direct256, Switch640, DirectRepeat, SwitchRepeat order.",
    ]
    for group, names in COHORTS.items():
        means, comparisons, misses, clocks = [], [], [], []
        for s in SESSIONS:
            rows = [r for r in study["sessions"][s]["rows"] if r["batch"] in names]
            for name in names:
                part = [r for r in rows if r["batch"] == name]
                r = part[0]

                def ms(key):
                    return (
                        f"{sum(v['twice_ns'][key] for v in part) / len(part) / 2e6:.3f}"
                    )

                means.append(
                    [
                        s.title(),
                        name,
                        r["eligible"],
                        r["broad"],
                        " / ".join(str(r["quota"][k]) for k in ORDER[:2]),
                        *(ms(k) for k in ("flex8", "fixedaxes", *ORDER)),
                        " / ".join(str(sum(within(v, k) for v in part)) for k in ORDER),
                    ]
                )
                changes = compare(part)
                comparisons.append(
                    [
                        s.title(),
                        name,
                        *(
                            f"{p['saving']:+.2f}% ({p['wins']}/8)"
                            for p in changes.values()
                        ),
                        *(
                            f"{sum(v['device'][k] for v in part) / len(part):.3f}"
                            for k in ORDER
                        ),
                    ]
                )
            for arm in CANDIDATES:
                for m in assess(rows, arm)["misses"]:
                    key = [
                        s.title(),
                        m["batch"],
                        m["seed"],
                        LABEL[arm],
                        LABEL[m["best"]],
                    ]
                    misses.append(
                        [
                            *key,
                            f"{m['arm_gpu']} / {m['control_gpu']}",
                            f"{m['arm_ms']:.3f}",
                            f"{m['best_ms']:.3f}",
                            f"{m['overhead']:+.2f}%",
                            *(
                                "Yes" if m[k] else "No"
                                for k in (
                                    "matched",
                                    "also_repeat",
                                    "repeat_missed",
                                    "both_miss_both",
                                )
                            ),
                        ]
                    )

                    def both(k):
                        return " / ".join(
                            f"{m[which][k]:.3f}"
                            for which in ("candidate_finish", "control_finish")
                        )

                    def last(k):
                        return f"{m[k]['cpu_last']} / {m[k]['metal_last']}"

                    clocks.append(
                        [
                            *key,
                            last("candidate_finish"),
                            last("control_finish"),
                            *(both(k) for k in ("cpu_ms", "metal_ms", "post_ms")),
                        ]
                    )
        output.extend(
            [
                "## " + group.title(),
                "### Caller means",
                table(
                    "Session/Batch/Q/L/GPU counts/Flex8/FixedAxes/Direct256/Switch640/DirectRepeat/SwitchRepeat/Inside",
                    means,
                ),
                "### Earlier switch against the corresponding direct call",
                "Savings are relative to Direct256 or DirectRepeat. Parentheses count strictly faster pairs. The final four columns report mean device time in milliseconds, which overlaps CPU work.",
                table(
                    "Session/Batch/Switch vs Direct/Repeat vs repeat/Direct GPU/Switch GPU/DirectRepeat GPU/SwitchRepeat GPU",
                    comparisons,
                ),
                "### Every miss",
                "Same order compares both CPU and GPU assignments. The next columns mark misses of the original against the faster repeated control, of the repeated candidate against the faster original control, and of both candidates against both sets of controls.",
                table(
                    "Session/Batch/Fit/Rule/Control/GPU counts/Rule ms/Control ms/Excess/Same order/Vs repeats/Repeat missed/All four",
                    misses,
                    5,
                )
                if misses
                else "No misses.",
                "### Completion times for the misses",
                "Each last column counts rounds with CPU last then Metal last, out of ten. Exact ties count toward neither. CPU and Metal finish are median offsets in ms from caller start. Post is the median time from the later completion to return. Each timing cell lists the rule first, then its faster original control. A zero Metal finish means no GPU cases.",
                table(
                    "Session/Batch/Fit/Rule/Control/Rule last/Control last/CPU finish/Metal finish/Post",
                    clocks,
                    5,
                )
                if clocks
                else "No misses.",
            ]
        )
    return "\n\n".join(output) + "\n"
