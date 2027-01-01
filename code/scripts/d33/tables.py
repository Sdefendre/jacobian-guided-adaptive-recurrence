"""Readable batch-level results derived from validated timing rows."""

from statistics import mean

from .design import CANDIDATES, COHORTS, SESSIONS
from .report import allocation, assess, order_test

NAMES = dict(
    earlyaxes="EarlyAxes", stepaxes="StepAxes", fixedaxes="FixedAxes", flex8="Flex8"
)


def table(headings, body, left=2):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    labels = headings.split("/")
    return "\n".join(
        [
            row(labels),
            row(["---"] * left + ["---:"] * (len(labels) - left)),
            *(row(v) for v in body),
        ]
    )


def tables(data):
    out = [
        "# D3.3 · Batch measurements and latency misses",
        "[Findings](README.md) · [Protocol](protocol.md) · [Interactive report](results.html) · [Summary JSON](summary.json)",
        "Values are milliseconds per request. Each batch mean covers eight fitted models using the same grids. Every fitted model contributes the median of ten full calls. Positive savings mean lower time. Extra batch names end in the slot number within that group.",
    ]
    for cohort, names in COHORTS.items():
        out.append("## " + cohort.title())
        allocations, orders, misses = [], [], []
        for session in SESSIONS:
            rows = data["sessions"][session]["rows"]
            label = session.title()
            for name in names:
                group = [r for r in rows if r["batch"] == name]
                a = allocation(group)
                first = group[0]
                q = first["quota"]
                controls = [
                    mean(r["twice_ns"][k] for r in group) / 2e6
                    for k in ("flex8", "fixedaxes")
                ]
                allocations.append(
                    [
                        label,
                        name,
                        first["eligible"],
                        first["broad"],
                        f"{q['flex8']} / {q['stepaxes']} / {q['earlyaxes']}",
                        *(f"{t:.3f}" for t in (*controls, a["ref"], a["time"])),
                        f"{a['saving']:+.2f}%",
                        a["wins"],
                        f"{a['stepaxes_within']} / {a['earlyaxes_within']}",
                    ]
                )
                item = order_test(group)
                orders.append(
                    [
                        label,
                        name,
                        first["moved"]["fixedaxes"],
                        *(
                            f"{item[which][clock]['saving']:+.2f}%"
                            for clock in ("wall", "gpu")
                            for which in ("original", "repeat")
                        ),
                        *(
                            f"{v:.3f}"
                            for clock in ("wall", "gpu")
                            for which in ("original", "repeat")
                            for v in (
                                item[which][clock]["ref"],
                                item[which][clock]["time"],
                            )
                        ),
                    ]
                )
            for k in CANDIDATES:
                res = assess([r for r in rows if r["batch"] in names], k)
                for m in res["misses"]:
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
                        ]
                    )
        out.extend(
            [
                "### Effect of allocating 192 earlier",
                "Q and L count small grids scoring at most five and 15 respectively. GPU quotas are Flex8, StepAxes and EarlyAxes. Savings and wins compare EarlyAxes with StepAxes. Inside counts StepAxes and EarlyAxes pairs within 10% of the faster control, out of eight each.",
                table(
                    "Session/Batch/Q/L/GPU quotas/Flex8/FixedAxes/StepAxes/EarlyAxes/Saved/Wins/Inside",
                    allocations,
                ),
                "### Effect of GPU ordering at 256",
                "Moved counts positions where the order changes. Each comparison fixes the members, the CPU order and solver work. Savings compare Axes with stable order separately for the original and repeated calls. GPU command duration overlaps CPU work.",
                table(
                    "Session/Batch/Moved/Caller saved/Repeat saved/GPU saved/GPU repeat saved/Stable/Axes/Stable repeat/Axes repeat/GPU stable/GPU Axes/GPU stable repeat/GPU Axes repeat",
                    orders,
                ),
                "### Every miss",
                "GPU counts and caller times list the candidate first and the faster matched control second. The last column checks whether the candidate also exceeded the faster repeat by more than 10%.",
                table(
                    "Session/Batch/Fit/Rule/Control/GPU counts/Rule ms/Control ms/Overhead/Also vs repeat",
                    misses,
                    5,
                )
                if misses
                else "No misses.",
            ]
        )
    return "\n\n".join(out) + "\n"
