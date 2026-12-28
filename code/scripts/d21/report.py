"""Validate published records and build a portable D2.1 comparison."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from .certificate import certificate
from .engine import MIX, METHODS
from .evaluate import GROUPS, EXPECTED, verify, decision, totals
from .fit import PREVIOUS, ROOT
from .repeat import NAMES


def records():
    raw = (ROOT / "fits.json").read_bytes()
    fits = verify(raw)
    scores = json.loads((ROOT / "transfer.json").read_bytes())
    repeat = json.loads((ROOT / "repeat.json").read_bytes())
    previous = hashlib.sha256((PREVIOUS / "window-fits.json").read_bytes()).hexdigest()
    if repeat["previous_sha256"] != previous or any(
        log["fits_sha256"] != hashlib.sha256(raw).hexdigest()
        for log in (scores, repeat)
    ):
        raise ValueError("Frozen weights changed")
    if certificate(raw) != json.loads((ROOT / "certificate.json").read_bytes()):
        raise ValueError("Certificate changed")
    if scores["panels"].keys() != EXPECTED.keys():
        raise ValueError("Missing panels")
    for k, n in EXPECTED.items():
        p = scores["panels"][k]
        if len(p["lengths"]) != n or min(p["lengths"]) < 1:
            raise ValueError("Bad distances")
    data = []
    for f, r, retest in zip(fits, scores["runs"], repeat["runs"], strict=True):
        if f["seed"] != r["seed"] or r["seed"] != retest["seed"]:
            raise ValueError("Unpaired seeds")
        if decision(f, r["totals"]) != r["decision"]:
            raise ValueError("Decision mismatch")
        row = dict(seed=f["seed"])
        for name in MIX:
            row[name] = {}
            for group in GROUPS:
                values = totals(group, r["scores"][name][group])
                if values != r["totals"][name][group]:
                    raise ValueError("Bad panel totals")
                row[name][group] = [
                    [
                        v["n"],
                        v["exact"],
                        v["earliest"],
                        v["timeouts"],
                        v["seconds"] * 1000,
                        v["extra_calls"],
                    ]
                    for v in (values[a] for a in METHODS)
                ]
        trials = retest["trials"]
        if len(trials) != 3 or any(
            t[n]["earliest"] != sum(EXPECTED.values()) for t in trials for n in NAMES
        ):
            raise ValueError("Incomplete or late timing trial")
        medians = {n: median(t[n]["seconds"] for t in trials) for n in NAMES}
        if medians != retest["median_seconds"] or retest["cool_strip"]["earliest"] != 1:
            raise ValueError("Repeat results changed")
        row["ms"] = {n: t * 1000 for n, t in medians.items()}
        data.append(row)
    return data


def render():
    source = Path(__file__).with_name("results.template.html").read_text()
    return source.replace(
        "/* RECORDS */", json.dumps(records(), allow_nan=False, separators=(",", ":"))
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    page = render()
    with args.out.open("x") as out:
        out.write(page)


if __name__ == "__main__":
    main()
