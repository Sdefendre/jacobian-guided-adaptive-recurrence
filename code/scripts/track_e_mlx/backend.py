"""Frozen FP32 Track A residual and trajectory diagnostics on MLX."""

import hashlib
import json
import math
from pathlib import Path

import mlx.core as mx
import numpy as np

PATHS = ("math", "sdpa")
SETTINGS = [("none", 0)] + [
    (m, c) for m in ("jvp", "fd", "residual_only", "random_probe") for c in (1, 2)
]
ETA = 5e-4


def load(folder: Path, seed: int) -> dict[str, mx.array]:
    """Materialize and check the CPU reference before constructing the timed graph."""
    expected = json.loads((folder / "reference.json").read_text())["arrays"][str(seed)]
    store = {}
    with np.load(folder / f"s{seed}.npz", allow_pickle=False) as saved:
        if set(saved.files) != set(expected):
            raise ValueError(f"unexpected keys for seed {seed}")
        for k, v in saved.items():
            digest = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            if (
                digest != expected[k]
                or v.dtype != np.float32
                or not np.isfinite(v).all()
            ):
                raise ValueError(f"invalid reference array {seed}/{k}")
            store[k] = mx.array(v)
    mx.eval(*store.values())
    return store


def layer_norm(x: mx.array) -> mx.array:
    centered = x - mx.mean(x, axis=-1, keepdims=True)
    return centered * mx.rsqrt(
        mx.mean(mx.square(centered), axis=-1, keepdims=True) + 1e-5
    )


class Core:
    """Match code/jgar/lm.py with 0 prelude blocks and 1 recurrent block."""

    def __init__(self, weights: dict[str, mx.array], path: str) -> None:
        if path not in PATHS or mx.default_device() != mx.gpu:
            raise ValueError("Expected an MLX GPU and an explicit math or sdpa path")
        self.path = path
        self.w = weights
        n = weights["anchor"].shape[1]
        self.future = mx.arange(n)[None, :] > mx.arange(n)[:, None]
        mx.eval(self.future)

    def linear(self, x: mx.array, stem: str) -> mx.array:
        return x @ self.w[stem + ".weight"].T + self.w[stem + ".bias"]

    def norm(self, x: mx.array, idx: int) -> mx.array:
        prefix = f"layers.0.norm{idx}"
        return layer_norm(x) * self.w[prefix + ".weight"] + self.w[prefix + ".bias"]

    def pieces(self, h: mx.array, a: mx.array) -> tuple[mx.array, ...]:
        delta = self.linear(a, "anchor_proj")
        x = h + delta
        n = x.shape[1]
        qkv = self.linear(self.norm(x, 1), "layers.0.qkv").reshape(1, n, 3, 8, 32)
        q, k, v = [qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
        if self.path == "sdpa":
            attn = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1 / math.sqrt(32), mask="causal"
            )
        else:
            scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(32)
            weights = mx.softmax(mx.where(self.future, -1e9, scores), axis=-1)
            attn = weights @ v
        attn_update = self.linear(
            attn.transpose(0, 2, 1, 3).reshape(1, n, 256), "layers.0.out_proj"
        )
        after = x + attn_update
        z = self.linear(self.norm(after, 2), "layers.0.ffn.0")
        gelu = 0.5 * z * (1 + mx.erf(z / math.sqrt(2)))
        return delta, attn_update, after, self.linear(gelu, "layers.0.ffn.2")

    def residual(self, h: mx.array, a: mx.array) -> mx.array:
        """Direct G uses the upstream summation order to avoid subtracting h."""
        inj, attn, _, ff = self.pieces(h, a)
        return inj + (attn + ff)

    def forward(self, h: mx.array, a: mx.array) -> mx.array:
        _, _, after, ff = self.pieces(h, a)
        return after + ff


def unit(g: mx.array) -> mx.array:
    return g / mx.maximum(mx.linalg.norm(g, axis=-1, keepdims=True), 1e-6)


def tangent(core: Core, a: mx.array, h: mx.array, u: mx.array) -> mx.array:
    """Differentiate only h. The anchor stays fixed even when h starts at a."""
    _, result = mx.jvp(lambda z: core.forward(z, a), [h], [u])
    return result[0] - u


def stats(u: mx.array, w: mx.array) -> tuple[mx.array, mx.array]:
    return mx.linalg.norm(w, axis=-1), mx.sum(u * w, axis=-1)


def probe(
    method: str, core: Core, a: mx.array, h: mx.array, g: mx.array
) -> tuple[mx.array, ...]:
    if method == "residual_only":
        return (mx.linalg.norm(g, axis=-1) / (mx.linalg.norm(h, axis=-1) + 1e-6),)
    if method == "random_probe":
        n = h.shape[:2]
        return (
            mx.exp(0.25 * mx.random.normal(n)),
            0.25 * mx.random.normal(n),
            mx.exp(0.25 * mx.random.normal(n)),
        )
    u = unit(g)
    if method == "jvp":
        w = tangent(core, a, h, u)
    elif method == "fd":
        w = (core.residual(h + ETA * u, a) - g) / ETA
    else:
        raise ValueError(method)
    return stats(u, w)


def trial(core: Core, method: str, cadence: int) -> list[mx.array]:
    """Return every diagnostic so lazy execution cannot discard any probe."""
    if (method, cadence) not in SETTINGS:
        raise ValueError((method, cadence))
    a = core.w["anchor"]
    h = a
    outputs = []
    for step in range(6):
        g = core.residual(h, a)
        if cadence and step < 5 and step % cadence == 0:
            outputs.extend(probe(method, core, a, h, g))
        h = h + g
    return [h, *outputs]
