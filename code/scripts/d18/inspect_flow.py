"""Post-hoc checks on the frozen networks. No learning or checkpoint selection."""

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.d16.data import digest

from .flow import ROOT, restore
from .flow_eval import counts, fresh


def margins(r):
    """Test every combination of blocked, closer and farther neighbors.

    On a square grid, walkable neighbors always differ in distance by one.
    At the goal all open neighbors are farther. At other reachable cells at
    least one is closer. Include layouts even if globally unrealizable.
    """
    w, scores, bias = r["write"], r["scores"], r["bearing"]
    if r["source"] != 3 or w not in ([1, 2, 0], [2, 0, 1]):
        return None
    gap = []
    for i in range(3):
        # -1 is closer, 0 is blocked, +1 is farther. Symbols start at zero.
        for offsets in itertools.product((-1, 0, 1), repeat=4):
            if -1 not in offsets and i != 0:
                continue
            want = offsets.index(-1) if -1 in offsets else 4
            actions = {4: 0.0}
            for d, step in enumerate(offsets):
                if step:
                    j = w[i] if step == 1 else w[w[i]]
                    actions[d] = scores[i][j] + bias[d]
            if len(actions) > 1:
                chosen = actions.pop(want)
                gap.append(chosen - max(actions.values()))
    return dict(tests=len(gap), min_gap=min(gap), strict=sum(g > 0 for g in gap))


def inspect(model, panels):
    result = {}
    for k, (x, y, ds) in panels.items():
        n = x.shape[1]
        if n == 101:
            continue
        tokens = torch.from_numpy(x.reshape(len(x), -1))
        over = ds > 4 * n
        # Rescore precisely the previously unreachable subset at the old cap.
        old = model.soft(tokens[over], 4 * n) if over.any() else None
        new = model.soft(tokens, 8 * n)
        if not torch.isfinite(new).all() or (
            old is not None and not torch.isfinite(old).all()
        ):
            raise ValueError("Nonfinite mask")
        result[k] = dict(
            beyond_4n=int(over.sum()),
            exact_beyond_at_4n=(
                counts((old.numpy() > 0.5).reshape(y[over].shape), y[over], ds[over])[
                    "exact"
                ]
                if old is not None
                else 0
            ),
            at_8n=counts((new.numpy() > 0.5).reshape(y.shape), y, ds),
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=ROOT / "flow.json")
    parser.add_argument("--transfer", type=Path, default=ROOT / "flow-transfer.json")
    parser.add_argument("--out", type=Path, default=ROOT / "flow-diagnostics.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh output")
    torch.set_num_threads(1)
    start = time.perf_counter()
    raw = args.fits.read_bytes()
    transfer = json.loads(args.transfer.read_bytes())
    if hashlib.sha256(raw).hexdigest() != transfer["fits_sha256"]:
        raise ValueError("Fits changed since evaluation")
    panels = fresh()
    for k, (x, y, ds) in panels.items():
        info = transfer["panels"][k]
        if (
            digest(np.stack([x, y], axis=1)) != info["digest"]
            or ds.tolist() != info["lengths"]
        ):
            raise ValueError(f"Panel drift on {k}")
    results = []
    for r in json.loads(raw)["runs"]:
        model = restore(r)
        readout = model.readout()
        for k, expected in r["readout"].items():
            np.testing.assert_allclose(readout[k], expected, atol=1e-5)
        row = dict(
            seed=r["seed"],
            arm=r["arm"],
            margins=margins(r["readout"]),
            soft=inspect(model, panels),
        )
        results.append(row)
        print(
            row["seed"],
            row["arm"],
            row["margins"],
            sum(v["at_8n"]["exact"] for v in row["soft"].values()),
            flush=True,
        )
    with args.out.open("x") as f:
        json.dump(
            dict(
                fits_sha256=transfer["fits_sha256"],
                runs=results,
                seconds=round(time.perf_counter() - start, 4),
            ),
            f,
            indent=2,
            allow_nan=False,
        )
        f.write("\n")


if __name__ == "__main__":
    main()
