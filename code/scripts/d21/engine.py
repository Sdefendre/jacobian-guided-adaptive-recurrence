"""Sparse float64 mass step. Only the ungated diagnostic accepts a deadline."""

import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np

from scripts.d20.engine import ARMS, TRAIN_LIMIT, vector

MIX = {"skip": 0.85, "square": 1.0, "linear": 0.0}
TEMP = 0.24
METHODS = (*ARMS, "fixed", "deadline")


class Engine:
    def __init__(self, folder):
        lib = Path(folder) / "d21.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("nonlinear.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.run = ct.CDLL(str(lib)).simulate
        p, i, d = ct.c_void_p, ct.c_int, ct.c_double
        self.run.argtypes = [
            p,
            i,
            i,
            i,
            p,
            p,
            p,
            d,
            d,
            i,
            i,
            p,
            p,
            p,
            ct.c_uint64,
            p,
            p,
            p,
            p,
        ]
        self.run.restype = i

    def __call__(
        self,
        x,
        route,
        mix,
        *,
        arm=None,
        weights=None,
        noise=(0, 0),
        seed=0,
        temp=TEMP,
        deadlines=None,
    ):
        if (
            x.ndim != 3
            or x.dtype != np.uint8
            or min(x.shape[1:]) < 3
            or x.shape[1] * x.shape[2] > 2**22
            or not 0.01 <= temp <= 1
            or not 0 <= mix <= 1
        ):
            raise ValueError("Bad input shape, dtype, temperature or mixture")
        x = np.ascontiguousarray(x)
        w = vector(route["write"], (3,))
        if not np.isin(w, [0, 1, 2]).all() or route["source"] != 3:
            raise ValueError("Expected a goal-seeded route")
        w = w.astype(np.int32)
        scores = vector(route["scores"], (3, 3))
        bearing = vector(route["bearing"], (4,))
        if (abs(scores).max() + abs(bearing).max()) / temp > 700:
            raise ValueError("Stay could underflow")
        gaussian = vector(noise, (2,))
        rows, cols = x.shape[1:]
        limit = TRAIN_LIMIT if arm is None else 2 * rows * cols + 1
        if arm == "deadline":
            t = vector(deadlines, (len(x),))
            if (t < 2).any() or (t > limit).any() or (t != np.floor(t)).any():
                raise ValueError("Invalid diagnostic deadline")
            deadlines = t.astype(np.int32)
        elif deadlines is not None:
            raise ValueError("Online gates cannot read deadlines")
        mode = {None: 0, "fixed": -1, "deadline": -2}.get(arm)
        if mode is None:
            mode = 1 + ARMS.index(arm)
        gate = vector(weights, (5,)) if mode > 0 else None
        trace = np.empty((len(x), limit - 1, 7)) if arm is None else None
        ticks = np.zeros(len(x), np.int32)
        marks = np.zeros_like(x, dtype=np.int32)
        stats = np.zeros((len(x), 4))
        error = self.run(
            x.ctypes.data,
            rows,
            cols,
            len(x),
            w.ctypes.data,
            scores.ctypes.data,
            bearing.ctypes.data,
            temp,
            mix,
            mode,
            limit,
            None if deadlines is None else deadlines.ctypes.data,
            None if gate is None else gate.ctypes.data,
            gaussian.ctypes.data,
            seed,
            marks.ctypes.data,
            ticks.ctypes.data,
            stats.ctypes.data,
            None if trace is None else trace.ctypes.data,
        )
        if error == 1:
            raise ValueError("Require a wall border, unique endpoints and valid tokens")
        if error:
            raise ArithmeticError("Mass conservation failed")
        return marks, ticks, stats, trace
