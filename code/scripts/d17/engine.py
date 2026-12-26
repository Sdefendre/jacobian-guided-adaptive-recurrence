"""Validate buffers and call the packed search or row-wise rollout."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np

from .rules import CAP, RULE_COUNT, decode


class Engine:
    def __init__(self, d):
        lib = Path(d) / "d17.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.lib = ct.CDLL(str(lib))
        ptr, i = ct.c_void_p, ct.c_int
        self.lib.search.argtypes = [ptr, i, i, ptr, i, ptr]
        self.lib.search.restype = i
        self.lib.simulate.argtypes = [ptr, i, ptr, ptr, i, i, i, ptr, ptr]
        self.lib.simulate.restype = None

    def search(self, rows, maxk=3):
        rows = np.ascontiguousarray(rows, np.uint8)
        if (
            rows.ndim != 3
            or rows.shape[1:] != (2, 121)
            or not len(rows)
            or len(rows) % 2
            or maxk not in (1, 2, 3)
        ):
            raise ValueError("Expected paired 11x11 splits")
        x = rows[:, 0].reshape(-1, 11, 11)
        if (
            x[:, [0, -1]].any()
            or x[:, :, [0, -1]].any()
            or (x > 3).any()
            or (rows[:, 1] > 1).any()
        ):
            raise ValueError("Bad training tokens, border or masks")
        capacity = RULE_COUNT if maxk == 3 else 14800
        out = np.empty((capacity, 6), np.int32)
        stats = np.zeros((maxk, 4), np.int64)
        n = self.lib.search(
            rows.ctypes.data,
            len(rows) // 2,
            maxk,
            out.ctypes.data,
            len(out),
            stats.ctypes.data,
        )
        if n < 0:
            raise ValueError("Candidate buffer exhausted")
        return out[:n].copy(), stats

    def __call__(self, x, code, tests, draw=0, cap=CAP, fixed=404):
        x = np.ascontiguousarray(x, np.uint8)
        n = len(x)
        code = np.ascontiguousarray(code, np.int32)
        tests = np.ascontiguousarray(tests, np.int8)
        if (
            x.shape != (n, n)
            or not 1 <= n <= 128
            or (x > 3).any()
            or tests.shape != (2, 6)
            or code.shape != (6,)
            or not 1 <= fixed <= cap <= 1000000
        ):
            raise ValueError("Invalid input or budget")
        decode(code)
        times = np.zeros(5, np.int32)
        masks = np.zeros((5, n, n), np.uint8)
        self.lib.simulate(
            x.ctypes.data,
            n,
            code.ctypes.data,
            tests.ctypes.data,
            int(draw),
            cap,
            fixed,
            times.ctypes.data,
            masks.ctypes.data,
        )
        return times, masks
