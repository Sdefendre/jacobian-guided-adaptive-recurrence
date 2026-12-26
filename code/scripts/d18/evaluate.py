"""Score frozen D1.8 fits. Discrete codes use the published D1.7 101x101 panels."""

import argparse
import hashlib
import json
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.d17.data import BASE as D17
from scripts.d17.data import valid
from scripts.d17.engine import Engine as MazeEngine
from scripts.d17.rules import decode

from .data import BASE, KINDS, SEEDS, d17_panels, neural_panels

try:
    import torch
except ImportError:
    torch = None
else:
    from .neural import LatticeCA
    from .neural import score as neural_score


@lru_cache(maxsize=1)
def _d17_index():
    # Each D1.7 run lists all 16 survivors, but the stop belongs to the
    # chosen write-cycle (writer 30 vs 39). Copy that stop onto siblings
    # with the same writer, not onto the first listing run's opposite cycle.
    codes = set()
    chosen_stop = {}
    writer_stop = {}
    for run in json.loads((D17 / "fits.json").read_bytes())["runs"]:
        stop = run["stop"]["state"]["condition"]
        chosen = tuple(run["code"])
        codes.add(chosen)
        chosen_stop[chosen] = stop
        writer_stop[chosen[3]] = stop
        for row in run["survivors"]:
            codes.add(tuple(row))
    stops = dict(chosen_stop)
    for code in codes:
        if code in stops:
            continue
        stop = writer_stop.get(code[3])
        if stop is not None:
            stops[code] = stop
    return codes, stops


def survivors():
    return _d17_index()[0]


def known_stop(code):
    return _d17_index()[1].get(tuple(int(v) for v in code))


def transfer(engine, rows, code):
    x, y = rows.reshape(-1, 2, 101, 101).transpose(1, 0, 2, 3)
    dummy = np.zeros(6, np.int8)
    tests = np.stack([dummy, dummy])
    stop = known_stop(code)
    if stop is not None:
        tests = np.stack([np.array(stop, np.int8), dummy])
    exact = single = missing = steps = 0
    log = []
    for grid, label in zip(x, y):
        d = int(label.sum()) - 1
        cap = 3 * 101**2 + 4
        ticks, masks = engine(grid, code, tests, 0, cap, min(404, cap))
        t = int(ticks[0] if stop is not None and ticks[0] else ticks[3])
        mask = masks[0] if stop is not None and ticks[0] else masks[3]
        steps += t or cap
        if not t:
            missing += 1
            log.append([0, int(ticks[3])])
            continue
        exact += int(np.array_equal(label, mask))
        single += int(np.array_equal(label, mask) or valid(grid, mask, d))
        log.append([t, int(ticks[3])])
    n = len(x)
    return dict(
        exact=exact,
        single=single,
        missing=missing,
        steps=steps,
        n=n,
        passed=exact > 0.9 * n,
        state_and_stable=log,
    )


def discrete_row(engine, panels, run, arm):
    item = run["discrete"][arm]
    row = dict(seed=run["seed"], arm=arm, perfect=item["perfect"], evaluations=item["evaluations"])
    if not item["perfect"]:
        row["passed"] = False
        return row
    decode(item["code"])
    row["code"] = item["code"]
    row["d17_survivor"] = tuple(item["code"]) in survivors()
    passed = True
    for kind in KINDS:
        row[kind] = transfer(engine, panels[kind], item["code"])
        passed = passed and row[kind]["passed"]
        print(run["seed"], arm, kind, row[kind]["exact"], "/", row[kind]["n"], flush=True)
    row["passed"] = passed
    return row


def neural_row(run, panels, device):
    model = LatticeCA()
    blob = torch.load(run["neural"]["weights"], map_location=device, weights_only=True)
    model.load_state_dict(blob)
    model.to(device)
    out = dict(seed=run["seed"], arm="neural")
    passed = True
    for name, (xs, ys, ds) in panels.items():
        steps = 4 * xs.shape[-1]
        out[name] = neural_score(model, xs, ys, ds, steps, device)
        bucket = out[name]["gt16"]
        ok = bucket is not None and bucket[0] > 0.9 * bucket[1]
        out[name]["passed"] = bool(ok)
        passed = passed and ok
        print(run["seed"], "neural", name, out[name], flush=True)
    out["passed"] = passed
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits", type=Path, default=BASE / "fits.json")
    parser.add_argument("--out", type=Path, default=BASE / "transfer.json")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output path")
    raw = args.fits.read_bytes()
    study = json.loads(raw)
    if tuple(r["seed"] for r in study["runs"]) != SEEDS:
        parser.error("Require all eight D1.8 seeds")
    start = time.perf_counter()
    results = dict(fits_sha256=hashlib.sha256(raw).hexdigest(), runs=[])
    with tempfile.TemporaryDirectory() as d:
        engine = MazeEngine(d)
        if any("discrete" in r or "ste" in r for r in study["runs"]):
            panels, summary = d17_panels()
            results["d17_panels"] = summary
            for run in study["runs"]:
                for arm in run.get("discrete", {}):
                    results["runs"].append(discrete_row(engine, panels, run, arm))
                if run.get("ste", {}).get("perfect"):
                    wrapped = dict(
                        seed=run["seed"],
                        discrete={"ste": dict(**run["ste"], evaluations=run["ste"].get("seconds"))},
                    )
                    results["runs"].append(discrete_row(engine, panels, wrapped, "ste"))
                elif "ste" in run:
                    results["runs"].append(
                        dict(seed=run["seed"], arm="ste", passed=False, hits=run["ste"]["hits"])
                    )
    if any("neural" in r for r in study["runs"]):
        if torch is None:
            parser.error("Neural scores need PyTorch")
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        panels = neural_panels()
        results["neural_panels"] = {
            name: dict(n=len(ds), dmax=int(ds.max()), dmean=float(ds.mean()))
            for name, (xs, ys, ds) in panels.items()
        }
        for run in study["runs"]:
            if "neural" in run:
                results["runs"].append(neural_row(run, panels, dev))
    results["seconds"] = round(time.perf_counter() - start, 4)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
