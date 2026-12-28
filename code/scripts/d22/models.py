"""Pinned D2.0 and D2.1 gates. No fitting or selection."""

import hashlib
from scripts.d20 import evaluate as d20
from scripts.d20.fit import parents
from scripts.d21 import evaluate as d21
from scripts.d21.fit import ROOT as PARENT, PREVIOUS

ROOT = PARENT.parent / "d22"
PINS = {
    "cool": "28ec20e385d968038aeaf65fbb0b813048fc8d8f6903ef3ec5ec2616c65738a1",
    "d21": "69765968411b698e58627238dddefd287cf44a152ee4637e4c0f3876084ffa43",
}
METHODS = {
    "square_stay": ("square", "stay"),
    "cool_stay": ("cool", "stay"),
    "linear_stay": ("linear", "stay"),
    "skip_jgar": ("skip", "jgar"),
    "skip_stay": ("skip", "stay"),
    "skip_lookahead": ("skip", "lookahead"),
    "skip_residual": ("skip", "residual_only"),
    "skip_noise": ("skip", "random_probe"),
}


def models():
    cold = (PREVIOUS / "window-fits.json").read_bytes()
    current = (PARENT / "fits.json").read_bytes()
    if (
        hashlib.sha256(cold).hexdigest() != PINS["cool"]
        or hashlib.sha256(current).hexdigest() != PINS["d21"]
    ):
        raise ValueError("Weight file changed")
    pairs = []
    for old, new, r in zip(
        d20.verify(cold, window=True), d21.verify(current), parents(), strict=True
    ):
        if old["seed"] != new["seed"] or old["parent_seed"] != r["seed"]:
            raise ValueError("Unpaired models")
        opts = {}
        for name, (dynamics, arm) in METHODS.items():
            f = old if dynamics == "cool" else new["models"][dynamics]
            opts[name] = dict(
                arm=arm,
                weights=f["arms"][arm]["weights"],
                noise=f["noise"],
                temp=0.08 if dynamics == "cool" else 0.24,
                mix=f.get("mix", 0.0),
            )
        pairs.append((new["seed"], r["route"], opts))
    return pairs
