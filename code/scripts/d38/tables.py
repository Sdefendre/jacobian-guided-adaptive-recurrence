"""Write the timing ledger from audited rows, with no manual substitutions."""

from .design import COHORTS, SESSIONS, REPEATS
from .metrics import MODES, SCALE, compare, inside, spread, total

LABELS = dict(
    main="Natural",
    extra="Crossover",
    transfer="Transfer",
    boundary="Boundary",
    changed="Changed, unconditioned",
    unchanged="Same, unconditioned",
    **{
        f"q{q}l{l_count}": f"Q {q}, L {l_count}"
        for q in (127, 128)
        for l_count in (639, 640, 641)
    },
)


def yes(v):
    return "yes" if v else "no"


def delta(test):
    if not test["batches"]:
        return "—"
    return f"{test['saving']:+.2f}% ({test['batch_wins']}/{test['batches']})"


def tables(study, stats):
    lines = [
        "# D3.8 · Timing ledger",
        "",
        "[Findings](README.md) · [Rules](protocol.md) · [Summary](summary.json)",
        "",
        "One pair is a batch and a fit within one session. Mean times use the median of twelve calls per pair. Positive savings favor Floor128. Parentheses give batch wins over all eight fits. The two recordings have distinct layouts. Matched repeats use fresh calls in different positions.",
        "",
        "## Decisions",
        "",
        "| Test | Arithmetic | Confirmed |",
        "|---|---|---|",
    ]
    dec = stats["decisions"]
    for k, name in dict(
        floor128="Natural target",
        direct256="Direct256 target",
        controlled="Q 127 at L 640 vs both 64 rules",
        optimum="Also beats 256",
        unconditioned="Unconditioned change vs Direct256",
    ).items():
        lines.append(
            f"| {name} | {yes(dec['arithmetic'][k])} | {yes(dec['confirmed'][k])} |"
        )
    for s in SESSIONS:
        part = stats["sessions"][s]
        rows = study["sessions"][s]["rows"]
        quality = part["quality"]
        lines.extend(
            [
                "",
                f"## {s.title()} session",
                "",
                f"Load gate passed {yes(quality['settled'])}. Median load {part['load']:.2f}. Above 32 on {quality['above']}/{len(rows)} starts. Longest interval {quality['max_interval_ns'] / 1e9:.3f} s. Largest clock difference {quality['max_skew_ns'] / 1e9:.6f} s. Clean session {yes(quality['clean'])}.",
                "",
            ]
        )
        for gap in quality["gaps"]:
            r = rows[gap["index"]]
            lines.append(
                f"- Block {gap['index'] + 1} · {r['seed']} / {r['batch']} · wall {gap['wall_ns'] / 1e9:.2f} s · monotonic {gap['monotonic_ns'] / 1e9:.2f} s"
            )
        for mode, (a, d, sm, flex, fixed) in MODES.items():
            lines.extend(
                [
                    "",
                    f"### {mode.title()} calls",
                    "",
                    "Coverage counts pairs within 10% of the faster Flex8 or FixedAxes call in this measurement. Both candidate columns use the same reference.",
                    "",
                    "| Group | Pairs | Changed | Floor ms | Direct ms | Flex ms | Axes ms | Floor coverage | Direct coverage | vs Direct | vs 64 | vs 256 |",
                    "|---|" + "---:|" * 11,
                ]
            )
            for group, label in LABELS.items():
                g = part[group]
                if not g["n"]:
                    lines.append(f"| {label} | 0 |" + " — |" * 10)
                    continue
                v = g[mode]
                times = " | ".join(f"{v['ms'][k]:.3f}" for k in (a, d, flex, fixed))
                tests = " | ".join(
                    delta(v[k]) for k in ("direct", "fixed64", "fixed256")
                )
                lines.append(
                    f"| {label} | {g['n']} | {g['changed']} | {times} | {v['within'][a]} | {v['within'][d]} | {tests} |"
                )
        lines.extend(
            [
                "",
                "### Controlled batches",
                "",
                "Each row averages eight fits. Fixed64 and FixedAxes send 64 and 256 mazes. Floor128 sends 128 at L = 640. The two savings columns use Direct256 as the reference.",
                "",
                "| Batch | Direct quota | Floor quota | 64 ms | Floor ms | 256 ms | vs Direct | Repeat vs Direct |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name in COHORTS["boundary"]:
            sub = [r for r in rows if r["batch"] == name]
            q = sub[0]["quota"]
            times = " | ".join(
                f"{total(sub, k) / len(sub) / SCALE:.3f}"
                for k in ("fixed64", "floor128", "fixedaxes")
            )
            changes = " | ".join(
                f"{compare(sub, a, d)['saving']:+.2f}%" for a, d, *_ in MODES.values()
            )
            lines.append(
                f"| {name} | {q['direct256']} | {q['floor128']} | {times} | {changes} |"
            )
        lines.extend(
            [
                "",
                "### Host completion at L = 640",
                "",
                "Mean of pair medians in ms, from the caller start. CPU last counts individual calls. Host return includes overhead and synchronization.",
                "",
                "| Q | Measurement | Rule | CPU | Metal | Return | CPU last |",
                "|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for q in (127, 128):
            for mode, keys in MODES.items():
                v = part[f"q{q}l640"][mode]
                for k in keys:
                    f = v["finish"][k]
                    lines.append(
                        f"| {q} | {mode} | {k} | {f['cpu_ms']:.3f} | {f['metal_ms']:.3f} | {v['ms'][k]:.3f} | {f['cpu_last']}/{f['calls']} |"
                    )
        lines.extend(
            [
                "",
                "### Repeat spreads above 10%",
                "",
                "Count a spread when the larger median exceeds 1.1 times the smaller. Both calls use identical routing.",
                "",
                "| Group | Pairs | " + " | ".join(REPEATS.values()) + " |",
                "|---|---:|" + "---:|" * len(REPEATS),
            ]
        )
        for g in (*COHORTS, "q127l640", "q128l640", "all"):
            counts = " | ".join(str(part[g]["spreads"][k]) for k in REPEATS.values())
            lines.append(f"| {LABELS.get(g, 'All')} | {part[g]['n']} | {counts} |")
        lines.extend(
            [
                "",
                "### Misses",
                "",
                "All pairs where either candidate misses on original or matched repeat. An asterisk marks a miss. Same means both ordered lists match the faster control in that measurement. Spread compares candidate medians.",
                "",
                "| Batch | Fit | Rule | Original ms | Faster control ms | Same | Repeat ms | Faster repeat ms | Same | Spread >10% |",
                "|---|---:|---|---:|---|---|---:|---|---|---|",
            ]
        )
        for r in sorted(rows, key=lambda x: (x["batch"], x["seed"])):
            t = r["twice_ns"]
            for repeat, arm in (
                ("floorrepeat", "floor128"),
                ("directrepeat", "direct256"),
            ):
                if inside(r, arm, "original") and inside(r, repeat, "repeat"):
                    continue
                cells = []
                for m, k in (("original", arm), ("repeat", repeat)):
                    best = min(MODES[m][-2:], key=t.get)
                    mark = "" if inside(r, k, m) else " *"
                    cells.extend(
                        [
                            f"{t[k] / SCALE:.3f}{mark}",
                            f"{best} {t[best] / SCALE:.3f}",
                            yes(r["matched"][k]),
                        ]
                    )
                lines.append(
                    f"| {r['batch']} | {r['seed']} | {arm} | "
                    + " | ".join(cells)
                    + f" | {yes(spread(r, arm, repeat))} |"
                )
    return "\n".join(lines) + "\n"
