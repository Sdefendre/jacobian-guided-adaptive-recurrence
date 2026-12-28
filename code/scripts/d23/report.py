"""Check the original study against regenerated mazes and rebuild its offline view."""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from scripts.d22.models import PINS, models
from .data import ROOT, SHAPES, SETS, generate, request, targets
from .dispatch import POLICIES
from .evaluate import schedule
from .repeat import verify_repeat
from .validation import verify_block


def audit():
    doc = json.loads((ROOT / "results.json").read_bytes())
    if doc["metadata"]["pins"] != PINS:
        raise ValueError("Changed model fingerprint")
    seeds = [s for s, _, _ in models()]
    panels, batches = generate()
    if doc["panels"] != panels:
        raise ValueError("Reference layouts changed")
    output = {
        name: {
            s: dict(refs=targets(request(batches[name], s)), fits=[]) for s in SHAPES
        }
        for name in SETS
    }
    for block, (i, name, shape) in zip(doc["results"], schedule(), strict=True):
        case = output[name][shape]
        case["fits"].append(verify_block(block, seeds[i], i, name, shape, case["refs"]))
    repeat = json.loads((ROOT / "repeat.json").read_bytes())
    paired = verify_repeat(repeat, doc)
    for name in SETS:
        output[name]["retest"] = dict(
            refs=output[name]["primary"]["refs"], fits=paired[name][::-1]
        )
    return output


def render(data):
    template = Path(__file__).with_name("results.template.html").read_text()
    return template.replace(
        "/* RECORDS */", json.dumps(data, allow_nan=False, separators=(",", ":"))
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output")
    data = audit()
    for name, shapes in data.items():
        for shape, case in shapes.items():
            fits = case["fits"]
            print(
                name,
                shape,
                {k: sum(f["decision"][k] for f in fits) for k in fits[0]["decision"]},
            )
            for k in POLICIES:
                ms = [f["ms"][k] for f in fits]
                print(f"  {k:10} {mean(ms):.2f} ± {stdev(ms):.2f} ms")
    html = render(data)
    with args.out.open("x") as dest:
        dest.write(html)


if __name__ == "__main__":
    main()
