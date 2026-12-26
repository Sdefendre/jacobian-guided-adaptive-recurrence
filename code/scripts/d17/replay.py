"""Record both independent NumPy traces on the same tied 101×101 maze."""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

from scripts.d16.data import BASE as OLD
from scripts.d16.data import digest, distances
from scripts.d16.stop import trace as prior_trace

from .data import BASE, sample
from .rules import trace


def record(x, run, end, old):
    # Store first arrival of each monotone feature, checked against every frame.
    first = np.zeros((2, *x.shape), dtype="<u2")
    prev = np.zeros_like(first, bool)
    code = run["rule"] if old else run["code"]
    replay = prior_trace if old else trace
    for t, (mask, fields, _) in enumerate(replay(x[None], code, end), 1):
        event = x != 0
        for field, want in zip(fields, run["stop"]["state"]["condition"]):
            if want != -1:
                event &= field[0] == want
        if event.any() != (t == end):
            raise ValueError("Unexpected event time")
        reached = fields[1] if old else fields[1] | fields[2]
        current = np.stack([reached[0], mask[0]])
        if (prev & ~current).any():
            raise ValueError("State is not monotone")
        first[current & ~prev] = t
        prev = current
    return dict(
        end=end,
        cells=int(prev[1].sum()),
        data=base64.b64encode(first.tobytes()).decode(),
    ), prev[1]


def build(rows):
    scores = json.loads((BASE / "transfer.json").read_bytes())
    if digest(rows) != scores["panels"]["tied"]["sha256"]:
        raise ValueError("Unexpected test data")

    # Illustrative case selected after evaluation by largest union excess.
    def excess(pair):
        x, y = pair
        a, b = (
            distances(x.tolist(), tuple(map(int, np.argwhere(x == v)[0])))
            for v in (2, 3)
        )
        d = int(y.sum()) - 1
        return sum(a[u] + b[u] == d for u in a) - d - 1

    grids = rows.reshape(-1, 2, 101, 101)
    i = max(range(len(grids)), key=lambda j: excess(grids[j]))
    x, y = grids[i]
    result = dict(
        index=i, distance=int(y.sum()) - 1, tokens="".join(map(str, x.ravel()))
    )
    for j, root in enumerate((OLD, BASE)):
        r = json.loads((root / "fits.json").read_bytes())["runs"][0]
        ticks = scores["runs"][j]["tied"]["state_and_stable"][i]
        entry, mask = record(x, r, ticks[0], j == 0)
        if j == 0:
            if not (
                mask[y == 1].all() and entry["cells"] == excess(grids[i]) + int(y.sum())
            ):
                raise ValueError("Incorrect union size")
        else:
            np.testing.assert_array_equal(mask, y)
        result["old" if j == 0 else "current"] = entry
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=BASE / "replay.html")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh --out.")
    rows = (
        np.load(args.cache / "tied.npy")
        if args.cache
        else sample(93703, set(), "tied", 128)
    )
    report = build(rows)
    template = Path(__file__).with_name("replay.template.html").read_text()
    with args.out.open("x") as f:
        f.write(template.replace("__DATA__", json.dumps(report, separators=(",", ":"))))
