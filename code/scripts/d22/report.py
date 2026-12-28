"""Rebuild the reference panels and audit the published outcomes before display."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from scripts.d16.data import digest
from scripts.d19.evaluate import metrics
from .data import FAMILIES, SIZES, samples
from .evaluate import BACKENDS, STAY, decisions, totals
from .models import METHODS, ROOT, PINS, models
from .packed import best_cool

# Archive, panel index, variants in the file, methods in each variant.
STUDIES = (
    ("transfer", 0, (None,), tuple(METHODS)),
    ("local", 0, (None,), STAY),
    ("packed", 1, ("single", "packed"), STAY),
    ("small", 2, ("packed", "small"), STAY[:2]),
)


def check_scores(result, batches, methods):
    """Verify these particular observations, including one-tick-late controls."""
    sizes = result["sizes"]
    summary = totals(sizes, methods)
    if summary != result["totals"] or decisions(summary) != result["decision"]:
        raise ValueError("Stale totals or decisions")
    times = {}
    for n, (_, y, d) in batches.items():
        part = SIZES[n]
        rows = sizes[str(n)]
        if set(rows) != set(methods):
            raise ValueError("Missing or unexpected comparison")
        times[n] = {}
        for name, row in rows.items():
            late = name in ("skip_residual", "skip_noise")
            ticks = (2 * d + 1 + int(late)).astype("<i4")
            extra = name in ("skip_jgar", "skip_lookahead")
            if row["disagree"] != {"mask": 0, "ticks": 0}:
                raise ValueError("CPU / GPU disagreement")
            for backend in BACKENDS:
                v = row[backend]
                if (
                    digest(y) != v["mask_digest"]
                    or digest(ticks) != v["tick_digest"]
                    or v["extra_calls"] != (v["rounds"] - len(y) if extra else 0)
                    or any(
                        not math.isfinite(t) or t <= 0 for t in v["wall"] + v["device"]
                    )
                ):
                    raise ValueError("Check predictions, probe charges and timing")
                for i, kind in enumerate(FAMILIES):
                    sl = slice(i * part, (i + 1) * part)
                    if v["families"][kind] != metrics(y[sl], d[sl], y[sl], ticks[sl]):
                        raise ValueError("Incorrect family score")
            g = row["metal"]
            times[n][name] = dict(
                gpu=median(g["wall"]) * 1000,
                cpu=median(row["cpu"]["wall"]) * 1000,
                device=median(g["device"]) * 1000,
                timely=g["earliest"],
                cases=g["n"],
                ticks=g["rounds"],
                probes=g["extra_calls"],
            )
    return times


def longest(batches, info):
    """Encode the longest member of each panel, breaking ties by generation order."""
    examples = {}
    for n, (x, y, d) in batches.items():
        for j, kind in enumerate(FAMILIES):
            begin = j * SIZES[n]
            index = begin + int(d[begin : begin + SIZES[n]].argmax())
            name = f"{n}_{kind}"
            cells = x[index].copy()
            cells[(cells == 1) & (y[index] == 1)] = 4
            examples[name] = dict(
                cells="".join(map(str, cells.flat)),
                distance=int(d[index]),
                ties=info[name]["branching_steps"][index - begin],
                number=index - begin + 1,
            )
    return examples


def audit():
    seeds = [seed for seed, _, _ in models()]
    seen, panels, studies, examples = {}, [], [], []
    for base in (122201, 122301, 122401):
        info, batches = samples(seed_base=base, previous=seen)
        seen.update({(base, n): batch for n, batch in batches.items()})
        panels.append((info, batches))
        examples.append(longest(batches, info))
    for tag, index, labels, methods in STUDIES:
        doc = json.loads((ROOT / (tag + ".json")).read_bytes())
        info, batches = panels[index]
        runs = doc["runs"]
        if (
            doc["panels"] != info
            or doc["pins"] != PINS
            or [row["seed"] for row in runs] != seeds
            or any(tag != "transfer" and not r["identical"] for r in runs)
        ):
            raise ValueError(f"{tag} inputs or pairings changed")
        if tag == "small" and any(r.get("best_cool") != best_cool(r) for r in runs):
            raise ValueError("Incorrect paired cool comparison")
        for label in labels:
            data = [
                check_scores(r[label] if label else r, batches, methods) for r in runs
            ]
            retries = [
                sum(e.get("kernel", "packed") == label for e in r.get("fallbacks", []))
                for r in runs
            ]
            studies.append(
                dict(panel=index, label=label or tag, fits=data, retries=retries)
            )
    return dict(seeds=seeds, studies=studies, examples=examples)


def render():
    template = Path(__file__).with_name("results.template.html").read_text()
    payload = json.dumps(audit(), allow_nan=False, separators=(",", ":"))
    return template.replace("/* RECORDS */", payload)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    html = render()
    with args.out.open("x") as dest:
        dest.write(html)


if __name__ == "__main__":
    main()
