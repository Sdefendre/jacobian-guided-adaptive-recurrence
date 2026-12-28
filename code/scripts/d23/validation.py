"""Check per-fit trials, identical work and canonical output digests."""

from .dispatch import POLICIES
from .evaluate import orders, summarize


def verify_block(block, seed, i, name, shape, refs):
    if (block["seed"], block["panel"], block["shape"]) != (seed, name, shape):
        raise ValueError("Missing or unpaired measurement")
    if block["refs"] != refs or block["order"] != orders(i, name, shape):
        raise ValueError("Wrong cases or order")
    ms, decision = summarize(block["trials"], refs, block["order"])
    if ms != block["ms"] or decision != block["decision"]:
        raise ValueError("Stale timings or decisions")
    if not decision["exact"]:
        raise ValueError("Study contains a wrong answer or halt tick")
    for j in range(2):
        work = {}
        for k in POLICIES:
            side = block["trials"][k]["sides"][j]
            if work.setdefault(side["metal"], side) != side:
                raise ValueError("Inconsistent same-device results")
    return dict(
        seed=seed,
        ms=ms,
        decision=decision,
        wall={k: v["wall_ns"] for k, v in block["trials"].items()},
        device={k: v["device_ns"] for k, v in block["trials"].items()},
        load=block["load"],
    )
