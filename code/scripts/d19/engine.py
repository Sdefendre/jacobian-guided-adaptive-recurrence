"""Batched hard rollout. The policy has no access to labels or distances."""

import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np


class Engine:
    def __init__(self, folder):
        lib = Path(folder) / "step.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("step.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.run = ct.CDLL(str(lib)).run
        p, i = ct.c_void_p, ct.c_int
        self.run.argtypes = [p, i, i, i, p, p, p, i, i, p, p, p, p]
        self.run.restype = i

    def __call__(self, x, r, *, gate=None, stop_at=0, trace=False):
        if (
            x.dtype != np.uint8
            or x.ndim != 3
            or not 2 <= x.shape[1] == x.shape[2] <= 1024
        ):
            raise ValueError("Expected square grids of uint8 tokens")
        x = np.ascontiguousarray(x)
        source = r["source"]
        w = np.asarray(r["write"])
        s = np.ascontiguousarray(r["scores"], dtype=np.float64)
        b = np.ascontiguousarray(r["bearing"], dtype=np.float64)
        if (
            source not in (2, 3)
            or w.shape != (3,)
            or not np.isin(w, [0, 1, 2]).all()
            or s.shape != (3, 3)
            or b.shape != (4,)
            or not np.isfinite(s).all()
            or not np.isfinite(b).all()
        ):
            raise ValueError("Invalid route readout")
        w = np.ascontiguousarray(w, dtype=np.int32)
        limit = 20 if trace else 2 * x.shape[1] ** 2 + 1
        if not -1 <= stop_at <= limit or (trace and (gate is not None or stop_at)):
            raise ValueError("Invalid rollout mode")
        if gate is not None:
            gate = np.ascontiguousarray(gate, dtype=np.uint8)
            if gate.shape != (32,) or stop_at:
                raise ValueError("Expected one local gate")
        masks = np.zeros_like(x)
        ticks = np.zeros(len(x), np.int32)
        log = np.empty((len(x), limit, 2), np.int32) if trace else None
        if self.run(
            x.ctypes.data,
            x.shape[1],
            len(x),
            int(source),
            w.ctypes.data,
            s.ctypes.data,
            b.ctypes.data,
            limit,
            int(stop_at),
            None if gate is None else gate.ctypes.data,
            masks.ctypes.data,
            ticks.ctypes.data,
            None if log is None else log.ctypes.data,
        ):
            raise ValueError("Invalid maze tokens or endpoints")
        return log if trace else (masks, ticks)
