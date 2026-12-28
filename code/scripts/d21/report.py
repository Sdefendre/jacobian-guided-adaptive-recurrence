"""Validate published records and build a portable D2.1 comparison."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

import numpy as np

from scripts.d16.data import digest
from scripts.d20.evaluate import PROBES
from .certificate import certificate
from .engine import MIX, METHODS
from .evaluate import GROUPS, EXPECTED, ORDINARY, verify, decision, totals, strip
from .fit import PREVIOUS, ROOT
from .repeat import NAMES

# SHA-256 of panel metadata and the 12 nonuniform stop records replayed at b3c913d.
# Their individual timeout positions cannot be inferred from aggregate counts.
FROZEN_EVIDENCE = "b50c9a37f2d6207e21df202cc37048cb954e0cb7bab622ec1a0092b08f89583c"


def panel_deadlines(panels):
    if not isinstance(panels, dict) or panels.keys() != EXPECTED.keys():
        raise ValueError("Missing or unexpected panels")
    deadlines = {}
    for k, n in EXPECTED.items():
        side = int(k.split("_")[0])
        info = panels[k]
        if not isinstance(info, dict) or any(
            not isinstance(info.get(field), str)
            or not re.fullmatch(r"[0-9a-f]{64}", info[field])
            for field in ("digest", "adjacent_digest")
        ):
            raise ValueError(f"Bad panel digest for {k}")
        lengths = info.get("lengths")
        if (
            not isinstance(lengths, list)
            or len(lengths) != n
            or any(type(d) is not int or not 1 <= d < (side - 2) ** 2 for d in lengths)
        ):
            raise ValueError(f"Bad distances for {k}")
        deadlines[k] = 2 * np.asarray(lengths, dtype=np.int64) + 1
    return deadlines


def valid_time(seconds):
    return type(seconds) in (float, int) and math.isfinite(seconds) and seconds > 0


def validate_score(v, arm, deadlines, limit):
    """Check the mask, stop and cost accounting. Return False for mixed stops."""
    n = len(deadlines)
    counts = (
        "n",
        "mask",
        "exact",
        "earliest",
        "early",
        "late",
        "timeouts",
        "rounds",
        "extra_calls",
        "forward_columns",
        "extra_columns",
    )
    if any(type(v.get(k)) is not int or v[k] < 0 for k in counts):
        raise ValueError("Invalid score counts")
    early, late, timeouts = v["early"], v["late"], v["timeouts"]
    halted = n - timeouts
    if not (
        v["n"] == n
        and v["earliest"] <= v["exact"] <= v["mask"] <= n
        and v["mask"] - v["exact"] <= timeouts
        and v["earliest"] <= halted - early - late
        and v["exact"] - v["earliest"] <= early + late
    ):
        raise ValueError("Inconsistent mask or stop counts")
    steps = v["rounds"] - n
    if (
        not valid_time(v.get("seconds"))
        or not 2 * halted + limit * timeouts <= v["rounds"] <= n * limit
        or v["extra_calls"] != (steps if arm in PROBES else 0)
        or v["forward_columns"] < steps
        or (arm not in PROBES and v["extra_columns"] != 0)
    ):
        raise ValueError("Invalid timing or probe accounting")
    if not (early or late or timeouts):
        ticks = deadlines
    elif arm == "deadline":
        raise ValueError("Ungated diagnostic missed its deadline")
    elif late == n and v["rounds"] == int(deadlines.sum()) + n:
        # Every case is at least one tick late, so each is exactly one late.
        ticks = deadlines + 1
    elif timeouts == n:
        ticks = np.zeros_like(deadlines)
    else:
        return False
    rounds = int(ticks.sum()) + timeouts * limit
    if v["rounds"] != rounds or v.get("tick_digest") != digest(ticks.astype("<i4")):
        raise ValueError("Stop ticks disagree with scores")
    return True


def checked_totals(run, name, group, deadlines, mixed):
    panels = run["scores"][name][group]
    for k, methods in sorted(panels.items()):
        if k not in deadlines:
            raise ValueError(f"Unknown panel {k}")
        ticks, limit = deadlines[k]
        if group == "adjacent":
            ticks = np.full_like(ticks, 3)
        for arm, v in methods.items():
            if not validate_score(v, arm, ticks, limit):
                key = [run["seed"], name, group, k, arm]
                mixed.append(key + [v.get("tick_digest"), v["timeouts"], v["rounds"]])
    values = totals(group, panels)
    if values != run["totals"][name][group]:
        raise ValueError("Bad panel totals")
    return values


def validate_trials(retest, rounds, strip_ticks, strip_limit):
    trials = retest["trials"]
    if len(trials) != 3 or any(t.keys() != set(NAMES) for t in trials):
        raise ValueError("Incomplete timing trial")
    expected = {"earliest": ORDINARY, "exact": ORDINARY, "rounds": rounds}
    for trial in trials:
        for name, v in trial.items():
            if not valid_time(v.get("seconds")) or any(
                type(v.get(k)) is not int or v[k] != count
                for k, count in expected.items()
            ):
                raise ValueError(f"Inconsistent timing trial for {name}")
    medians = {n: median(t[n]["seconds"] for t in trials) for n in NAMES}
    cool = retest["cool_strip"]
    validate_score(cool, "stay", strip_ticks, strip_limit)
    if medians != retest["median_seconds"] or cool["earliest"] != 1:
        raise ValueError("Repeat results changed")
    return {n: t * 1000 for n, t in medians.items()}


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
    return checked_rows(fits, scores, repeat)


def checked_rows(fits, scores, repeat):
    ordinary = panel_deadlines(scores.get("panels"))
    rounds = sum(int(t.sum()) for t in ordinary.values())
    deadlines = {k: (t, 2 * int(k.split("_")[0]) ** 2 + 1) for k, t in ordinary.items()}
    strip_x, _, strip_d = strip()
    deadlines["strip"] = 2 * strip_d + 1, 2 * strip_x[0].size + 1
    data, mixed = [], []
    for f, r, retest in zip(fits, scores["runs"], repeat["runs"], strict=True):
        if f["seed"] != r["seed"] or r["seed"] != retest["seed"]:
            raise ValueError("Unpaired seeds")
        row = dict(seed=f["seed"])
        for name in MIX:
            row[name] = {}
            for group in GROUPS:
                values = checked_totals(r, name, group, deadlines, mixed)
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
        if decision(f, r["totals"]) != r["decision"]:
            raise ValueError("Decision mismatch")
        row["ms"] = validate_trials(retest, rounds, *deadlines["strip"])
        data.append(row)
    evidence = json.dumps(
        [scores["panels"], mixed], sort_keys=True, separators=(",", ":")
    )
    if hashlib.sha256(evidence.encode()).hexdigest() != FROZEN_EVIDENCE:
        raise ValueError("Frozen panel metadata or mixed stop records changed")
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
