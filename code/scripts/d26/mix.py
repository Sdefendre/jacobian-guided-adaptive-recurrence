"""Post-study sensitivity check. Keep the primary records immutable."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic
import os
import numpy as np

from scripts.d16.data import digest
from scripts.d22.data import FAMILIES
from scripts.d22.evaluate import save
from scripts.d22.models import models
from scripts.d24.measure import checkpoints, environment
from scripts.d25.run import revision, settle, write_record
from .design import ROOT, SEEDS, rebuild, schedule
from .dispatch import runtime
from .measure import assignment, measure
from .run import source_hash, warm

NAMES = ("ordered", "shuffled", "none", "half")


def sequence():
    previous = list(schedule("first"))
    for i, seed in enumerate(SEEDS):
        j = i % 4
        for pos, label in enumerate(NAMES[j:] + NAMES[:j]):
            yield seed, label, previous[6 * i + pos][2]


def mixtures(batches):
    """Use a common permutation and replace only the indicated entries in F."""
    f, g = batches["F"], batches["G"]
    if FAMILIES != ("islands", "rooms", "slalom", "forks"):
        raise ValueError("Family order changed")
    arrays = tuple(np.concatenate(pair) for pair in zip(f[0], g[0], strict=True))
    original = np.arange(2048)
    shuffled = np.random.default_rng(126901).permutation(original)
    none = original.copy()
    none[1::4] = 2048 + np.arange(0, 1024, 2)
    half = original.copy()
    half[:1024:2] = 2048 + np.arange(1, 2048, 4)
    batches_out = {}
    manifest = {}
    for label, indices in zip(
        NAMES, (original, shuffled, none[shuffled], half[shuffled]), strict=True
    ):
        if len(np.unique(indices)) != 2048:
            raise ValueError("Repeated small maze")
        small = tuple(x[indices] for x in arrays)
        data = (small, f[1])
        mask = assignment((small[0], f[1][0]))["dense8"][0]

        def counts(idx):
            return dict(
                zip(FAMILIES, np.bincount(idx % 4, minlength=4).tolist(), strict=True)
            )

        manifest[label] = dict(
            order=digest(indices.astype("<i8")),
            inputs=digest(small[0]),
            families=counts(indices),
            selected=counts(indices[mask]),
        )
        batches_out[label] = data
    return manifest, batches_out


def mix_hash():
    return sha256(Path(__file__).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "mix.json")
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh destination")
    folder = checkpoints(args.out, args.cache)
    start = monotonic()
    version, commit = source_hash(), revision()
    calibration, panels, batches = rebuild("first")
    conditions, data = mixtures(batches)
    fits = {s: (s, r, o) for s, r, o in models()}
    if tuple(fits) != SEEDS:
        raise ValueError("Wrong models")
    blocks = []
    print("Verified F and G", conditions["none"]["selected"], flush=True)
    with runtime() as router:
        meta = environment(router)
        meta.update(
            session="mix",
            revision=commit,
            source=version,
            mix_source=mix_hash(),
            created=datetime.now(timezone.utc).isoformat(),
        )
        warm(router, calibration, fits[SEEDS[0]])
        meta["samples"] = settle()
        save(folder / "session.json", meta)
        print("Start", meta["samples"][-1], flush=True)
        tick = monotonic()
        for seed, name, order in sequence():
            blocks.append(
                measure(
                    router,
                    data[name],
                    fits[seed],
                    name,
                    order,
                    folder / f"{seed}_{name}.json",
                )
            )
            if len(blocks) % 4 == 0:
                print(
                    seed,
                    round(monotonic() - tick, 2),
                    [(b["batch"], b["result"]["winner"]) for b in blocks[-4:]],
                    flush=True,
                )
        meta.update(recording_seconds=monotonic() - tick, load_end=os.getloadavg())
    meta.update(
        total_seconds=monotonic() - start, median_load=median(b["load"] for b in blocks)
    )
    write_record(
        args.out,
        dict(
            metadata=meta,
            panels={n: panels[n] for n in ("F", "G")},
            conditions=conditions,
            blocks=blocks,
        ),
    )
    print("Saved", args.out, meta["median_load"], meta["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
