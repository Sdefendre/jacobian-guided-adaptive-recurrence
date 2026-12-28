"""Host interface for the sparse Metal kernel. No GPU fallback."""

import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np
from scripts.d20.engine import vector

HERE = Path(__file__).resolve().parent
MODES = ("stay", "jgar", "lookahead", "residual_only", "random_probe")
RESULT = np.dtype(
    [(k, "u4") for k in ("tick", "columns", "extra", "error")]
    + [("drift", "f4"), ("spread", "f4")]
)


class CapacityError(ArithmeticError):
    """The bounded kernel rejected a batch before returning any predictions."""

    def __init__(self, codes, seconds):
        self.failures = [(int(i), int(codes[i])) for i in np.flatnonzero(codes)]
        self.seconds = seconds
        super().__init__(f"Local scratch exhausted at {self.failures}")


class Metal:
    def __init__(
        self, folder, cells, count, *, compact=False, packed_side=None, small=False
    ):
        if not 1 <= count <= 65536 or not count <= cells <= 2**24:
            raise ValueError("Invalid allocation")
        if packed_side is not None and packed_side not in (33, 65):
            raise ValueError("Packed grids require side 33 or 65")
        self.side = packed_side
        if small and not packed_side:
            raise ValueError("Byte fields require packed dispatch")
        widths = {33: 12, 65: 5} if small else {33: 4, 65: 2}
        self.owners = widths.get(packed_side, int(bool(compact)))
        dest = Path(folder) / f"solver-{self.owners}.dylib"
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-fobjc-arc",
                "-O3",
                "-dynamiclib",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                str(HERE / "metal.mm"),
                "-o",
                str(dest),
            ],
            check=True,
        )
        lib = ct.CDLL(str(dest))
        p, u = ct.c_void_p, ct.c_uint32
        lib.makeContext.argtypes = [ct.c_char_p, u, u, u, p]
        lib.makeContext.restype = p
        lib.releaseContext.argtypes = [p]
        lib.releaseContext.restype = None
        lib.launch.argtypes = [p, p, u, p, p, p, ct.c_double, p, p, p, p, p]
        lib.launch.restype = ct.c_int
        self.lib = lib
        self.msg = ct.create_string_buffer(1024)
        source = (HERE / "route.metal").read_bytes()
        if self.side:
            source += f"\n#define PACK_WIDTH {self.owners}\n#define PACK_SIDE {self.side}\n".encode()
        if small:
            source += b"\n#define BYTE_FIELD 1\n"
        if self.owners:
            source += b"\n" + (HERE / "local.metal").read_bytes()
        self.ctx = lib.makeContext(source, cells, count, self.owners, self.msg)
        if not self.ctx:
            raise RuntimeError(self.msg.value.decode())
        self.name = self.msg.value.decode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        if self.ctx:
            self.lib.releaseContext(self.ctx)
            self.ctx = None

    def __call__(
        self,
        x,
        route,
        mix,
        *,
        arm,
        weights,
        noise=(0, 0),
        seed=0,
        temp=0.24,
        trace=False,
    ):
        if (
            x.dtype != np.uint8
            or x.ndim != 3
            or x.shape[1] != x.shape[2]
            or not 3 <= x.shape[1] <= 1024
            or not 0 <= mix <= 1
            or not 0.01 <= temp <= 1
        ):
            raise ValueError("Invalid grid or transport")
        x = np.ascontiguousarray(x)
        if self.side and x.shape[1] != self.side:
            raise ValueError("Input and packed kernel side mismatch")
        if self.owners and (x.shape[1] > 65 or trace or arm != "stay"):
            raise ValueError("Local kernel requires live stay gates and side <= 65")
        write = vector(route["write"], (3,))
        if not np.isin(write, [0, 1, 2]).all() or route["source"] != 3:
            raise ValueError("Invalid route")
        scores = vector(route["scores"], (3, 3))
        bearing = vector(route["bearing"], (4,))
        # Mirror Params. No padding between the seven uint32 and eight floats.
        params = np.array(
            [x.shape[1], MODES.index(arm), seed, int(trace), *write] + [0] * 8,
            np.uint32,
        )
        params.view(np.float32)[7:] = [
            mix,
            *vector(weights, (5,)),
            *vector(noise, (2,)),
        ]
        result = np.empty(len(x), RESULT)
        marks = np.empty(x.shape, np.int32)
        log = np.empty((len(x), 19, 4), np.float32) if trace else None
        elapsed = ct.c_double()
        status = self.lib.launch(
            self.ctx,
            x.ctypes.data,
            len(x),
            params.ctypes.data,
            scores.ctypes.data,
            bearing.ctypes.data,
            temp,
            marks.ctypes.data,
            result.ctypes.data,
            None if log is None else log.ctypes.data,
            ct.byref(elapsed),
            self.msg,
        )
        if status:
            raise RuntimeError(self.msg.value.decode())
        if result["error"].any():
            if self.owners > 1 and np.isin(result["error"], [0, 4, 6]).all():
                raise CapacityError(result["error"], elapsed.value)
            raise ArithmeticError(
                f"Metal kernel error codes {np.unique(result['error'])}"
            )
        return marks, result["tick"].astype(np.int32), result, elapsed.value, log
