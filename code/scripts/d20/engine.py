"""Float64 rollout. The compiled implementation never receives targets or distances."""

import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np

ARMS = ("jgar", "residual_only", "random_probe", "residual_jvp", "lookahead", "stay")
TEMP = 0.08
TRAIN_LIMIT = 20


def vector(values, shape):
    a = np.ascontiguousarray(values, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError("Bad parameter shape or value")
    return a


class Engine:
    def __init__(self, folder):
        lib = Path(folder) / "d20.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("transport.cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.run = ct.CDLL(str(lib)).simulate
        p, i = ct.c_void_p, ct.c_int
        self.run.argtypes = [
            p,
            i,
            i,
            p,
            p,
            p,
            ct.c_double,
            i,
            i,
            i,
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
        *,
        arm=None,
        weights=None,
        noise=(0, 0),
        seed=0,
        temp=TEMP,
        window=False,
    ):
        if (
            x.ndim != 3
            or x.dtype != np.uint8
            or not 3 <= x.shape[1] == x.shape[2] <= 1024
            or not 0.01 <= temp <= 1
        ):
            raise ValueError("Expected square uint8 grids and temperature in [0.01,1]")
        x = np.ascontiguousarray(x)
        w = vector(route["write"], (3,))
        if not np.isin(w, [0, 1, 2]).all() or route["source"] != 3:
            raise ValueError("Expected a goal-seeded route")
        w = w.astype(np.int32)
        scores = vector(route["scores"], (3, 3))
        compass = vector(route["bearing"], (4,))
        # The tangent implementation uses positive diagonal support.
        if (abs(scores).max() + abs(compass).max()) / temp > 700:
            raise ValueError("Stay probability could underflow")
        gaussian = vector(noise, (2,))
        limit = TRAIN_LIMIT if arm is None else 2 * x.shape[1] ** 2 + 1
        mode = 0 if arm is None else 1 + ARMS.index(arm)
        gate = None if arm is None else vector(weights, (5,))
        trace = np.empty((len(x), limit - 1, 7)) if arm is None else None
        ticks = np.zeros(len(x), np.int32)
        marks = np.zeros_like(x, dtype=np.int32)
        stats = np.zeros((len(x), 4))
        error = self.run(
            x.ctypes.data,
            x.shape[1],
            len(x),
            w.ctypes.data,
            scores.ctypes.data,
            compass.ctypes.data,
            temp,
            mode,
            limit,
            int(window),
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
