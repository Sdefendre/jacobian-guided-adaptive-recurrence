"""Build a self-contained replay of the longest DFS case from the reference trace."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from .data import BASE, dataset, digest
from .stop import trace


def build():
    results = json.loads((BASE / "transfer.json").read_bytes())
    run = json.loads((BASE / "fits.json").read_bytes())["runs"][0]
    panel = results["panels"]["dfs"]
    rows = dataset(91901, set(), "dfs", 128)
    if digest(rows) != panel["sha256"]:
        raise ValueError("Changed panel")
    i = int(np.argmax(panel["distances"]))
    x, y = rows[i].reshape(2, 101, 101)
    end = results["runs"][0]["dfs"]["state_ticks"][i]
    first = np.zeros((2, 101, 101), dtype="<u2")
    previous = np.zeros_like(first, bool)
    for t, (mask, state, _) in enumerate(trace(x[None], run["rule"], end), 1):
        current = np.stack((state[1][0], mask[0]))
        if (previous & ~current).any():
            raise ValueError("Replay requires monotone state")
        first[current & ~previous] = t
        previous = current
        event = x != 0
        for v, bits in zip(run["stop"]["state"]["condition"], state):
            if v != -1:
                event &= bits[0] == v
        if event.any() != (t == end):
            raise ValueError("Wrong stop time")
    np.testing.assert_array_equal(previous[1], y)
    arm = [r for r in results["runs"] if r["arm"] == "adaptive"]
    scores = {}
    for label in ("state", "convergence", "fixed404"):
        metrics = [r[k]["metrics"][label] for r in arm for k in ("dfs", "prim")]
        scores[label] = [
            sum(m[key] for m in metrics) / len(arm) / 256 for key in ("hits", "steps")
        ]
    return dict(
        index=i,
        seed=run["seed"],
        distance=panel["distances"][i],
        end=end,
        data=base64.b64encode(first.tobytes()).decode(),
        scores=scores,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "replay.html")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh --out.")
    page = Path(__file__).with_name("replay.template.html").read_text()
    result = page.replace("__REPLAY__", json.dumps(build(), separators=(",", ":")))
    with args.out.open("x") as f:
        f.write(result)
