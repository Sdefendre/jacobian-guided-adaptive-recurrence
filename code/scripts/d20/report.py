"""Build a portable results explorer from the published raw scores."""

import argparse
import hashlib
import json
from pathlib import Path

from .engine import ARMS
from .evaluate import decision, totals, verify
from .fit import ROOT

STUDIES = ("", "adjacent-", "window-")


def study(prefix):
    raw = (ROOT / f"{prefix}fits.json").read_bytes()
    fits = verify(raw, window=prefix == "window-")
    record = json.loads((ROOT / f"{prefix}transfer.json").read_text())
    if record["fits_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Wrong gates for this evaluation")
    rows = []
    for fit, r in zip(fits, record["runs"], strict=True):
        if r["seed"] != fit["seed"]:
            raise ValueError("Unpaired run")
        modes = ["main", "warm"]
        if prefix:
            modes.extend(["original", "original_adjacent", "adjacent"])
        row = {"seed": r["seed"]}
        for mode in modes:
            size = "warm" if not prefix and mode == "warm" else "main"
            sums = totals(r[mode], size)
            if sums != r[mode + "_totals"]:
                raise ValueError("Panel aggregates changed")
            row[mode] = [
                [
                    a["n"],
                    a["exact"],
                    a["earliest"],
                    a["rounds"],
                    a["seconds"] * 1000,
                    a["extra_calls"],
                ]
                for a in (sums[k] for k in ARMS)
            ]
        expected = decision(fit, r["main_totals"])
        if prefix:
            check = r["adjacent_totals"]["jgar"]
            expected = {
                k: v and check["earliest"] == check["n"] for k, v in expected.items()
            }
        if expected != r["decision"]:
            raise ValueError("Saved decision disagrees with scores")
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "results.html")
    args = p.parse_args()
    template = Path(__file__).with_name("results.template.html").read_text()
    data = json.dumps(
        [study(prefix) for prefix in STUDIES], allow_nan=False, separators=(",", ":")
    )
    with args.out.open("x") as f:
        f.write(template.replace("/* RECORDS */", data))


if __name__ == "__main__":
    main()
