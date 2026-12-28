"""Compile the packed scorer and score D1.7 codes on 11x11 training rows."""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np

from scripts.d17.rules import decode


class Engine:
    def __init__(self, d):
        lib = Path(d) / "d18.so"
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
        self.lib.score.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p]
        self.lib.score.restype = None

    def score(self, rows, codes):
        rows = np.ascontiguousarray(rows, np.uint8)
        codes = np.ascontiguousarray(codes, np.int32)
        if rows.ndim != 3 or rows.shape[1:] != (2, 121) or not len(rows):
            raise ValueError("Expected packed 11x11 (x, y) rows")
        if codes.ndim == 1:
            codes = codes.reshape(1, 6)
        if codes.shape[1] != 6:
            raise ValueError("Expected D1.7 codes of length 6")
        for code in codes:
            decode(code)
        out = np.zeros(len(codes), np.int32)
        self.lib.score(
            rows.ctypes.data,
            len(rows),
            codes.ctypes.data,
            len(codes),
            out.ctypes.data,
        )
        return out
