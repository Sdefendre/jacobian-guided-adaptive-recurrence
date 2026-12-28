"""Build a portable results explorer from the published raw scores."""

import argparse
import hashlib
import json
import re
import warnings
from pathlib import Path

from .adjacent import delay_reproduced
from .engine import ARMS
from .evaluate import EXPECTED, decision, totals, verify
from .fit import ROOT

STUDIES = ("", "adjacent-", "window-")


def validate_panels(panels, *, paired):
    if not isinstance(panels, dict) or panels.keys() != EXPECTED.keys():
        raise ValueError("Missing or unexpected panel metadata")
    digests = ("digest", "adjacent_digest") if paired else ("digest",)
    for name, size in EXPECTED.items():
        panel = panels[name]
        if not isinstance(panel, dict):
            raise ValueError(f"Invalid metadata for {name}")
        for field in digests:
            value = panel.get(field)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"Invalid {field} for {name}")
        lengths = panel.get("lengths")
        side = int(name.split("_")[0])
        if (
            not isinstance(lengths, list)
            or len(lengths) != size
            or any(type(d) is not int or not 1 <= d < (side - 2) ** 2 for d in lengths)
        ):
            raise ValueError(f"Invalid path lengths for {name}")


def study(prefix):
    raw = (ROOT / f"{prefix}fits.json").read_bytes()
    fits = verify(raw, window=prefix == "window-")
    record = json.loads((ROOT / f"{prefix}transfer.json").read_text())
    if record["fits_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("Wrong gates for this evaluation")
    if prefix:
        baseline = hashlib.sha256((ROOT / "fits.json").read_bytes()).hexdigest()
        if any(
            data.get("original_sha256") != baseline
            for data in (json.loads(raw), record)
        ):
            raise ValueError("Follow-up uses a different original fit file")
    validate_panels(record.get("panels"), paired=bool(prefix))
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
            reproduced = delay_reproduced(r["original_adjacent"])
            if r.get("delay_reproduced") is not reproduced:
                raise ValueError(
                    "Saved delay flag disagrees with original adjacent scores"
                )
            if not reproduced:
                warnings.warn(
                    f"{prefix}seed {r['seed']} did not reproduce the original delay",
                    stacklevel=2,
                )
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
