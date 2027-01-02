"""Export only synthetic weights, states and numerical reference values."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from jgar import lm, model, probes
from jgar.lm import JGARLanguageModel, JGARLMConfig
from jgar.probes import residual_jacobian_jvp

# Pin the three modules we import, even in a checkout with later commits.
SOURCES = {
    lm: "426e67c088e2b623101e09e89d67d5adaee465d7b8c51f3722d9b8b87aa74dc8",
    model: "facffc53c43058f566ed1a09c917291d47a04061c46248207788202be75d8bdd",
    probes: "45dce7c1f21ec095d7c2cc98c0174aba3b2d156b6c680967cd39e27127d05cc6",
}


@torch.no_grad()
def export(seed: int, output: Path) -> dict[str, str]:
    torch.manual_seed(seed)
    cfg = JGARLMConfig(
        vocab_size=256,
        d_model=256,
        n_heads=8,
        d_ff=1024,
        max_seq_len=1024,
        n_prelude_layers=0,
        n_recurrent_layers=1,
        max_steps=6,
        mode="fixed",
        dropout=0.0,
    )
    model = JGARLanguageModel(cfg).eval().requires_grad_(False)
    tokens = torch.randint(
        0, 256, (1, 1024), generator=torch.Generator().manual_seed(seed + 10000)
    )
    a = model.prelude_norm(
        model.token_emb(tokens[:, :256]) + model.pos_emb(torch.arange(256).unsqueeze(0))
    )
    ref = {key: v.numpy() for key, v in model.core.state_dict().items()}
    ref["anchor"] = a.numpy()
    h = a.clone()
    for step in range(6):
        g = model.core.residual_update(h, a)
        ref[f"h{step}"] = h.numpy()
        ref[f"g{step}"] = g.numpy()
        if step < 5:
            u = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            _, w = torch.func.jvp(lambda s: model.core(s, a), (h,), (u,))
            w = w - u
            k, r = residual_jacobian_jvp(
                lambda s: model.core(s, a), h, g, per_token=True
            )
            torch.testing.assert_close(k, w.norm(dim=-1))
            torch.testing.assert_close(r, (u * w).sum(dim=-1))
            for label, tensor in [("u", u), ("w", w), ("k", k), ("r", r)]:
                ref[f"{label}{step}"] = tensor.numpy()
        h = h + g
    ref["h6"] = h.numpy()
    np.savez(output / f"s{seed}.npz", **ref)
    return {
        k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        for k, v in ref.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for CPU references")
    output = parser.parse_args().output
    for module, expected in SOURCES.items():
        if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
            raise ValueError(
                f"{module.__name__} differs from the pilot revision 9c5c6ef"
            )
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    info = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "arrays": {seed: export(seed, output) for seed in (1, 2, 3)},
    }
    (output / "reference.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
