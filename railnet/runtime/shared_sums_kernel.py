"""Native exact kernel for shared-sum programs (railnet/csrc/shared_sums.c), via ctypes.

``NativeSharedSums(program)`` packs a ``SharedSumProgram`` for the C kernel: the virtual
inputs as (a, b, sign) arrays and Stage A's terms as a CSR over the non-empty groups, each term
coded ``(item << 1) | negative``. ``stage_a`` returns G exactly as the program's numpy
reference does; ``run`` adds the exact Stage B (128-bit integer sum, one rounding to float32).
The library builds on first use with the system C compiler and rebuilds when its source
changes. A program with no virtual inputs (``compile_shared_sums(..., levels=0)``) runs the
plain route terms through the same code: the baseline for timing.
"""

from __future__ import annotations

import ctypes
import hashlib
import platform
import shutil
import subprocess
from pathlib import Path

import numpy as np

from railnet.compiler.shared_sums import SharedSumProgram

SRC = Path(__file__).resolve().parents[1] / "csrc" / "shared_sums.c"
LIB = SRC.with_name("libshared_sums.so")
_LIB = None

_i64p = ctypes.POINTER(ctypes.c_int64)
_i32p = ctypes.POINTER(ctypes.c_int32)
_i8p = ctypes.POINTER(ctypes.c_int8)
_u32p = ctypes.POINTER(ctypes.c_uint32)


def _flags() -> list[str]:
    f = ["-O3", "-shared", "-fPIC", "-std=c11"]
    if platform.machine() in ("x86_64", "AMD64"):
        f.append("-mavx2")
    return f


def _build() -> Path:
    stamp = LIB.with_name(LIB.name + ".srchash")
    want = hashlib.sha256(SRC.read_bytes() + " ".join(_flags()).encode()).hexdigest()
    if LIB.exists() and stamp.exists() and stamp.read_text().strip() == want:
        return LIB
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("no C compiler found to build the shared-sum kernel")
    tmp = LIB.with_name(LIB.name + ".tmp")
    subprocess.run([cc, *_flags(), str(SRC), "-o", str(tmp)], check=True)
    tmp.replace(LIB)
    stamp.write_text(want)
    return LIB


def library():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(_build()))
        lib.ss_items.argtypes = [
            _i64p,
            ctypes.c_int64,
            ctypes.c_int64,
            _i32p,
            _i32p,
            _i8p,
            ctypes.c_int64,
        ]
        lib.ss_items.restype = None
        lib.ss_stage_a.argtypes = [
            _i64p,
            ctypes.c_int64,
            _i64p,
            _i64p,
            _u32p,
            ctypes.c_int64,
            _i64p,
        ]
        lib.ss_stage_a.restype = None
        lib.ss_stage_b.argtypes = [
            _i64p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            _i64p,
            _i32p,
            _u32p,
        ]
        lib.ss_stage_b.restype = None
        _LIB = lib
    return _LIB


def _p(a, t):
    return a.ctypes.data_as(t)


class NativeSharedSums:
    """One program packed for the C kernel."""

    def __init__(self, program: SharedSumProgram):
        self.program = program
        m, n = program.shape
        self.m, self.n, self.R = m, n, program.rail_count
        self.P = program.n_virtual
        if n + self.P >= 2**31:
            raise ValueError("too many items for 31-bit term codes")
        self.pa = np.ascontiguousarray(program.pairs[:, 0], np.int32)
        self.pb = np.ascontiguousarray(program.pairs[:, 1], np.int32)
        self.ps = np.ascontiguousarray(program.pairs[:, 2], np.int8)
        g = program.group
        starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, np.int64)
        self.gid = np.ascontiguousarray(g[starts], np.int64)
        self.ptr = np.ascontiguousarray(np.r_[starts, len(g)], np.int64)
        self.term = np.ascontiguousarray(
            (program.item.astype(np.uint32) << 1) | (program.sign < 0).astype(np.uint32)
        )
        self.lib = library()

    @property
    def terms(self) -> int:
        return int(len(self.term))

    def items(self, X) -> np.ndarray:
        """X: (n,) or (n, B) integer activations -> items, (n + P, B) int64."""
        X = np.asarray(X, dtype=np.int64)
        X2 = X[:, None] if X.ndim == 1 else X
        if X2.shape[0] != self.n:
            raise ValueError(f"expected {self.n} activations per token, got {X2.shape[0]}")
        top = int(np.abs(X2).max(initial=0))
        p = self.program
        if top * (1 << max(p.levels, 0)) >= 1 << 62 or top * max(p.max_group_terms, 1) >= 1 << 62:
            raise OverflowError("activations too large for exact int64 Stage A")
        B = X2.shape[1]
        xe = np.empty((self.n + self.P, B), np.int64)
        xe[: self.n] = X2
        self.lib.ss_items(
            _p(xe, _i64p),
            self.n,
            self.P,
            _p(self.pa, _i32p),
            _p(self.pb, _i32p),
            _p(self.ps, _i8p),
            B,
        )
        return xe

    def accumulate(self, xe: np.ndarray, G: np.ndarray | None = None) -> np.ndarray:
        """Stage A on prepared items: G, (m * rails, B) int64 (groups with no term stay 0)."""
        B = xe.shape[1]
        if G is None:
            G = np.zeros((self.m * self.R, B), np.int64)
        self.lib.ss_stage_a(
            _p(xe, _i64p),
            len(self.gid),
            _p(self.gid, _i64p),
            _p(self.ptr, _i64p),
            _p(self.term, _u32p),
            B,
            _p(G, _i64p),
        )
        return G

    def stage_a(self, X) -> np.ndarray:
        """G, shape (m, rails) for one token, (m, rails, B) for B tokens."""
        X = np.asarray(X)
        G = self.accumulate(self.items(X))
        return G.reshape(self.m, self.R) if X.ndim == 1 else G.reshape(self.m, self.R, -1)

    def stage_b(self, G, rails_bits, fmt: str = "bf16", exp_base: int | None = None) -> np.ndarray:
        from railnet.runtime.bf16_tile_model import rail_exp_base, rail_parts

        base = rail_exp_base(rails_bits, fmt) if exp_base is None else exp_base
        parts = rail_parts(rails_bits, base, fmt)
        sig = np.array([s for s, _ in parts], np.int64)
        sh = np.array([k for _, k in parts], np.int32)
        if (sh < 0).any() or sh.max(initial=0) > 62:
            raise ValueError("rail shifts outside the exact Stage B's range")
        G = np.ascontiguousarray(G, np.int64)
        B = 1 if G.ndim == 2 else G.shape[2]
        out = np.empty((self.m, B), np.uint32)
        self.lib.ss_stage_b(
            _p(G, _i64p), self.m, self.R, B, _p(sig, _i64p), _p(sh, _i32p), _p(out, _u32p)
        )
        return out[:, 0] if G.ndim == 2 else out

    def run(self, X, rails_bits, fmt: str = "bf16", exp_base: int | None = None) -> np.ndarray:
        """Float32 bits of every output: exact Stage A, exact Stage B, one rounding."""
        return self.stage_b(self.stage_a(X), rails_bits, fmt, exp_base)
