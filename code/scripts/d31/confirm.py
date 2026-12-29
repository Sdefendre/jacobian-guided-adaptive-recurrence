"""Secondary S896 live test. Keep the original D3.1 sessions frozen."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np
from scripts.d16.data import digest, key
from scripts.d22.evaluate import save
from scripts.d22.models import models, PINS
from scripts.d23.data import targets
from scripts.d23.evaluate import correct, grade
from scripts.d24.measure import environment
from scripts.d25.design import request
from scripts.d25.run import revision, settle, write_record
from scripts.d26.dispatch import allocate, metal_small, tile_solver
from scripts.d27.data import shuffled
from scripts.d28.data import verify
from .data import from_archive
from .design import ROOT, SEEDS, SESSIONS, MIXES, twice_median
from .dispatch import runtime, select
from .measure import assignments
from .packing import orders
from scripts.recordings import matches_source
from .run import source_hash

ARMS = ("stable", "axes")
SLOTS = tuple(range(1, 13))


def version():
    h = sha256(source_hash().encode())
    for name in ("packing.py", "confirm.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def generate(session, seen, cache=None):
    index = SESSIONS.index(session)
    base = (162000, 163000)[index]
    size = len(seen)
    if size != 368768 + index * 24704:
        raise ValueError("Missing earlier exclusions")
    panels, large, _ = shuffled(65, (32,) * 4, base, seen, cache)
    batches, inputs = {}, {"large": digest(large[0])}
    for slot in SLOTS:
        info, small, _ = shuffled(33, MIXES["S896"], base + slot * 10, seen, cache)
        panels.update(info)
        inputs[str(slot)] = digest(small[0])
        batches[slot] = (small, large)
    if len(seen) != size + 24704:
        raise ValueError("Layout overlap")
    return panels, inputs, batches


def earlier(archive, folders):
    calibration, seen = from_archive(archive)
    for session, folder in zip(SESSIONS, folders, strict=True):
        doc = json.loads((ROOT / f"{session}.json").read_bytes())
        for name, rec in doc["panels"].items():
            with np.load(folder / (name + ".npz")) as f:
                x = f["x"]
                if digest(np.stack((x, f["y"]), 1)) != rec["digest"]:
                    raise ValueError("Changed earlier panel")
                seen.update(key(grid) for grid in x)
    return calibration, seen


def rank(x, scores, chosen):
    """Refine just the six-score tie using both orientations inside caller time."""
    idx = np.flatnonzero(scores[chosen] == 6)
    if len(idx) > 1:
        tied = chosen[idx]
        grids = x[tied]
        offsets = [4, 12, 20, 28]
        row = (~grids[:, 4:29, offsets].any(2)).any(1)
        col = (~grids[:, offsets, 4:29].any(1)).any(1)
        chosen[idx] = tied[np.argsort(~(row & col), kind="stable")]


def call(context, arm, xs, fit):
    """Both arms follow the ordered Fixed256 path, including restoration."""
    router, scan = context
    _, route, opts = fit
    base = router.base
    model = opts["square_stay"]
    solve = tile_solver(base.cpu, route, model)
    pool = base.pools[8]
    a, b = xs
    large = allocate(b)
    pending = [pool.submit(solve, b, large, i, i + 16) for i in range(0, len(b), 16)]
    try:
        scores = scan(a)
        keep, chosen = select(scores, "fixed256")
        if arm == "axes":
            rank(a, scores, chosen)
        local = a[keep]
        prefix = allocate(local)
        for i in range(0, len(local), 64):
            pending.append(pool.submit(solve, local, prefix, i, i + 64))
        gpu = metal_small(base, a[chosen], route, model)
    finally:
        for future in pending:
            future.result()
    whole = allocate(a)
    for i in range(3):
        whole[i][keep] = prefix[i]
        whole[i][chosen] = gpu[i]
    return (whole._replace(device=gpu.device), large), keep, chosen


def schedule(session):
    direction = 1 if session == "first" else -1
    for j, seed in enumerate(SEEDS[::direction]):
        for slot in SLOTS[::direction]:
            first = (slot + j) % 2
            yield (
                seed,
                slot,
                [k for i in range(10) for k in ARMS[:: 1 if (i + first) % 2 else -1]],
            )


def reference(batch):
    x = batch[0][0]
    groups, _, info, cpu = assignments(x)
    idx = groups["fixed256"]
    gpu = {k: idx[v] for k, v in orders(x[idx]).items() if k in ARMS}
    return (
        dict(
            refs=targets(batch),
            eligible=info["eligible"],
            orders={k: digest(v.astype("<i8")) for k, v in gpu.items()},
            cpu=info["cpu_order"]["fixed256"],
        ),
        cpu["fixed256"],
        gpu,
    )


def measure(context, batch, fit, slot, sequence):
    ref, cpu, gpu = reference(batch)
    xs = tuple(side[0] for side in batch)
    rows = {k: dict(wall_ns=[], device_ns=[]) for k in ARMS}
    record = dict(
        seed=fit[0],
        batch=slot,
        sequence=sequence,
        ref=ref,
        trials=rows,
        load=os.getloadavg()[0],
    )
    for arm in sequence:
        start = perf_counter_ns()
        out, keep, chosen = call(context, arm, xs, fit)
        elapsed = perf_counter_ns() - start
        row = rows[arm]
        row["wall_ns"].append(elapsed)
        row["device_ns"].append(round(out[0].device * 1e9))
        if not np.array_equal(cpu, keep) or not np.array_equal(gpu[arm], chosen):
            raise ArithmeticError("Wrong CPU or GPU order")
        checked = grade(out, batch)
        for side, answer in zip(checked, out, strict=True):
            side["column_digest"] = digest(answer.stats[:, 0].astype("<i8"))
        if (
            not correct(checked, ref["refs"])
            or record.setdefault("sides", checked) != checked
        ):
            raise ArithmeticError("Changed output, timing tick or work")
    return record


def validate(doc, session, generated):
    panels, inputs, batches = generated
    meta = doc["metadata"]
    if (
        doc["panels"],
        doc["inputs"],
        meta["session"],
        meta["pins"],
        matches_source(ROOT / f"confirm-{session}.json", doc, version()),
    ) != (panels, inputs, session, PINS, True):
        raise ValueError("Changed panel, fits or source")
    refs = {k: reference(v)[0] for k, v in batches.items()}
    for block, (seed, slot, order) in zip(
        doc["blocks"], schedule(session), strict=True
    ):
        if (block["seed"], block["batch"], block["sequence"], block["ref"]) != (
            seed,
            slot,
            order,
            refs[slot],
        ):
            raise ValueError("Changed assignment or schedule")
        if not correct(block["sides"], refs[slot]["refs"]) or [
            s["metal"] for s in block["sides"]
        ] != [True, False]:
            raise ValueError("Wrong solves")
        if set(block["trials"]) != set(ARMS):
            raise ValueError("Missing policy")
        for row in block["trials"].values():
            twice_median(row["wall_ns"])
            twice_median(row["device_ns"])


def summarize(blocks):
    def changed(b):
        return b["ref"]["orders"]["stable"] != b["ref"]["orders"]["axes"]

    result = {}
    for name, rows in (
        ("all", blocks),
        ("changed", [b for b in blocks if changed(b)]),
        ("same", [b for b in blocks if not changed(b)]),
    ):
        if not rows:
            continue

        def times(k, field):
            return [twice_median(b["trials"][k][field]) for b in rows]

        a, b = (times(k, "wall_ns") for k in ARMS)
        result[name] = dict(
            n=len(a),
            stable=mean(a) / 2e6,
            axes=mean(b) / 2e6,
            device={k: mean(times(k, "device_ns")) / 2e6 for k in ARMS},
            saving=100 * (1 - sum(b) / sum(a)),
            wins=sum(y < x for x, y in zip(a, b, strict=True)),
            within=sum(10 * y <= 11 * x for x, y in zip(a, b, strict=True)),
            worst=100 * max(y / x - 1 for x, y in zip(a, b, strict=True)),
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", choices=SESSIONS)
    for flag in ("first", "second", "archive", "cache", "out"):
        p.add_argument("--" + flag, required=True, type=Path)
    args = p.parse_args()
    session = args.session
    if args.out.exists():
        p.error("Use a new destination")
    args.cache.mkdir()
    print("Checking earlier layouts", flush=True)
    calibration, seen = earlier(args.archive, (args.first, args.second))
    if session == "second":
        verify(ROOT / "confirm-first.json", generate("first", seen))
    generated = generate(session, seen, args.cache)
    panels, inputs, batches = generated
    fits = {f[0]: f for f in models()}
    records = []
    with runtime() as context:
        meta = environment(context[0])
        meta.update(source=version(), session=session, revision=revision())
        base = request(calibration, 2048)
        slalom = tuple(col[2::4].repeat(4, axis=0) for col in calibration[0])
        for batch in (base, (slalom, base[1])):
            measure(context, batch, fits[SEEDS[0]], 0, ARMS)
        print("Warmed", meta["device"], flush=True)
        meta["samples"] = settle()
        save(args.cache / "session.json", meta)
        for seed, slot, sequence in schedule(session):
            block = measure(context, batches[slot], fits[seed], slot, sequence)
            save(args.cache / f"{seed}_{slot}.json", block)
            records.append(block)
    meta["median_load"] = median(b["load"] for b in records)
    doc = dict(metadata=meta, panels=panels, inputs=inputs, blocks=records)
    validate(doc, session, generated)
    write_record(args.out, doc)
    print(json.dumps(summarize(records), indent=2))


if __name__ == "__main__":
    main()
