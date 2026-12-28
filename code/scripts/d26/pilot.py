"""Exploratory device costs on the four D2.4 calibration families only."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns
from statistics import median

import numpy as np

from scripts.d16.data import digest
from scripts.d22.data import FAMILIES
from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d23.dispatch import Answer
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.data import ROOT as OLD
from scripts.d24.measure import environment
from scripts.d24.router import runtime

ROOT = OLD.parent / "d26"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path, help="D2.4 calibration NPZ directory")
    parser.add_argument("--out", type=Path, default=ROOT / "pilot.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    panels = json.loads((OLD / "calibration.json").read_bytes())["panels"]
    seed, route, models0 = models()[0]
    opts = models0["square_stay"]
    data = {}
    for kind in FAMILIES:
        label = "calibration_33_" + kind
        with np.load(args.cache / (label + ".npz")) as a:
            x, y, d = a["x"], a["y"], a["d"]
        if (
            digest(np.stack((x, y), 1)) != panels[label]["digest"]
            or d.tolist() != panels[label]["lengths"]
        ):
            raise ValueError("Calibration mismatch")
        data[kind] = (x, y, d)
    data["mixed"] = tuple(
        np.stack(cols, axis=1).reshape(-1, *cols[0].shape[1:])[:512]
        for cols in zip(*data.values(), strict=True)
    )
    rows = {}
    with runtime({}) as router:
        meta = environment(router)
        meta["seed"] = seed
        for k, (x, y, d) in data.items():
            counts = np.count_nonzero(x, axis=(1, 2))
            row = dict(
                open_cells=[
                    int(counts.min()),
                    float(median(counts)),
                    int(counts.max()),
                ],
                cpu=[],
                metal=[],
                device=[],
            )
            for r in range(6):
                for arm in ("cpu", "metal")[:: 1 if r % 2 == 0 else -1]:
                    start = perf_counter_ns()
                    if arm == "cpu":
                        m, t, s, _ = router.base.cpu(x, route, **opts)
                        answer = Answer(m, t, s)
                    else:
                        m, t, raw, dt, _ = router.base.gpu[33](x, route, **opts)
                        s = np.stack(
                            [raw[f] for f in ("columns", "extra", "spread", "drift")],
                            axis=1,
                        )
                        answer = Answer(m, t, s, dt)
                    elapsed = perf_counter_ns() - start
                    if not correct(grade((answer,), [(x, y, d)]), targets([(x, y, d)])):
                        raise ValueError("Pilot output changed")
                    if r:
                        row[arm].append(elapsed)
                        if arm == "metal":
                            row["device"].append(round(dt * 1e9))
            rows[k] = row
            print(
                k,
                row["open_cells"],
                [
                    round(median(row[tag]) / 1e6, 3)
                    for tag in ("cpu", "metal", "device")
                ],
                flush=True,
            )
    save(args.out, dict(metadata=meta, rows=rows))


if __name__ == "__main__":
    main()
