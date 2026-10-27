"""The layer unit's float64 operators against the host's float64, bit for bit, over millions
of operands each: the RTL compiled by Verilator, the reference in numpy.

Every float64 operator of the layer unit -- ``Fp64Add`` (and subtract), ``Fp64Mul``,
``Fp64Div``, ``Fp64Sqrt``, ``Fp64Rint``, ``Fp64Exp``, ``GeluTanh``, ``Rope`` -- is a
pipeline with one operand set a cycle. The bench streams ``--cases`` sets through each,
one a cycle, in chunks of ``--chunk``, and compares every result with the host's:

* add, sub, mul, div, sqrt: numpy's float64 (IEEE-754, round to nearest even);
* rint: ``numpy.rint``; exp: ``hostmath.exp_reference``; GELU:
  ``hostmath.gelu_tanh_reference(x, mul)``; Rope: ``x * cos + rotate_half(x) * sin``, as
  railnet/transformer.py evaluates it;
* and the exact tile's one rounding, ``IntToFp32Pipe(113)`` (Stage B's exact integer to
  float32, round to nearest even): ``bf16_tile_model.int_to_f32_bits``, on integers of
  every bit length, exact ties and their neighbours, carries into the next binade, the
  extremes and uniformly random 113-bit patterns;

NaN results as the canonical quiet NaN 0x7FF8000000000000 (fp64.py's convention; exp
passes a NaN through as given, rint keeps one a NaN). The operands mix normal values of
every scale, subnormals and the smallest normals, near-cancellation, rounding ties, overflow
and underflow, uniformly random bit patterns (every exponent, infinities and NaN among
them), the unit's own working range (softmax's exponents, the MLP's activations, rotary
tables) and the cross product of the special values.

    python research/fp64_fuzz_verilator.py [--units add mul ...] [--cases 10000000]
        -> results/fp64_fuzz_verilator.json

SIMULATED (the RTL, compiled by Verilator; the bench and the reference on the host).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "fp64_fuzz_verilator.json"
UNITS = ("add", "mul", "div", "sqrt", "rint", "exp", "gelu", "rope", "i2f", "silu")
I2F_W = 113  # the exact Stage B's integer (StageBExact on 256 rails)

_HARNESS = r"""
#include "V__TOP__.h"
#include "verilated.h"
#include <cstdint>

struct Fz { VerilatedContext* ctx; V__TOP__* t; };

static void edge(V__TOP__* t) { t->eval(); t->clk = 1; t->eval(); t->clk = 0; t->eval(); }

extern "C" {
void* fz_new() {
    Fz* f = new Fz();
    f->ctx = new VerilatedContext();
    f->t = new V__TOP__(f->ctx);
    f->t->clk = 0; f->t->rst = 1; f->t->valid_in = 0;
    edge(f->t);
    f->t->rst = 0;
    edge(f->t);
    return f;
}
// n operand sets in, one a cycle, then ``drain`` idle cycles; the results (valid_out) in
// order into ``out`` (at most ``cap``); returns their number
uint64_t fz_run(void* p, uint64_t n, const uint64_t* a, const uint64_t* b, const uint64_t* c,
                const uint64_t* d, const uint8_t* ctl, uint64_t* out, uint64_t cap,
                uint64_t drain) {
    V__TOP__* t = ((Fz*)p)->t;
    uint64_t k = 0;
    for (uint64_t i = 0; i < n + drain; i++) {
        bool v = i < n;
        t->a = v ? a[i] : 0; t->b = v ? b[i] : 0; t->c = v ? c[i] : 0; t->d = v ? d[i] : 0;
        t->ctl = v ? ctl[i] : 0;
        t->valid_in = v;
        edge(t);
        if (t->valid_out && k < cap) out[k++] = t->y;
    }
    return k;
}
void fz_free(void* p) { Fz* f = (Fz*)p; f->t->final(); delete f->t; delete f->ctx; delete f; }
}
"""


def _wrapper(unit: str):
    """The unit behind one port set: a, b, c, d (float64 bits), ctl (sub / first_half),
    valid_in -> y, valid_out."""
    from amaranth import Module
    from amaranth.lib import wiring
    from amaranth.lib.wiring import In, Out

    from amaranth import Cat

    from hardware.rtl.bf16w_tile import IntToFp32Pipe
    from hardware.rtl.fp64 import Fp64Add, Fp64Div, Fp64Mul, Fp64Sqrt
    from hardware.rtl.layer_unit import Fp64Exp, Fp64Rint, GeluTanh, Rope, SiluMul

    class Fuzz(wiring.Component):
        def __init__(self):
            ports = {k: In(64) for k in "abcd"} | {"ctl": In(1), "valid_in": In(1)}
            super().__init__(ports | {"y": Out(64), "valid_out": Out(1)})

        def elaborate(self, platform):
            m = Module()
            make = {"add": Fp64Add, "mul": Fp64Mul, "div": Fp64Div, "sqrt": Fp64Sqrt,
                    "rint": Fp64Rint, "exp": Fp64Exp, "gelu": GeluTanh, "rope": Rope,
                    "i2f": lambda: IntToFp32Pipe(I2F_W), "silu": SiluMul}  # fmt: skip
            m.submodules.u = u = make[unit]()
            if unit == "i2f":  # the integer's low 64 bits in a, the rest in b
                m.d.comb += u.i.eq(Cat(self.a, self.b)[:I2F_W])
                m.d.comb += [u.valid_in.eq(self.valid_in), self.valid_out.eq(u.valid_out)]
                m.d.comb += self.y.eq(u.f)
                return m
            if unit in ("gelu", "silu"):
                m.d.comb += [u.x.eq(self.a), u.mul.eq(self.b)]
            elif unit == "rope":
                m.d.comb += [u.x.eq(self.a), u.other.eq(self.b), u.cos.eq(self.c),
                             u.sin.eq(self.d), u.first_half.eq(self.ctl)]  # fmt: skip
            else:
                m.d.comb += u.a.eq(self.a)
                if unit in ("add", "mul", "div"):
                    m.d.comb += u.b.eq(self.b)
                if unit == "add":
                    m.d.comb += u.sub.eq(self.ctl)
            if unit == "rint":  # one cycle, no valid: the valid alongside
                m.d.sync += self.valid_out.eq(self.valid_in)
            else:
                m.d.comb += [u.valid_in.eq(self.valid_in), self.valid_out.eq(u.valid_out)]
            m.d.comb += self.y.eq(u.y)
            return m

    return Fuzz()


def build(unit: str, jobs: int | None = None) -> Path:
    """The unit's bench as a shared library (cached by a hash of the Verilog and the bench)."""
    from hardware.rtl.verilator_sim import BUILD, _verilog

    top = f"fuzz_{unit}"
    verilog = _verilog(_wrapper(unit), top)
    harness = _HARNESS.replace("__TOP__", top)
    key = hashlib.sha1((verilog + harness).encode()).hexdigest()[:16]
    out = BUILD / f"fuzz_{key}"
    lib = out / "libfuzz.so"
    if lib.exists():
        return lib
    out.mkdir(parents=True, exist_ok=True)
    (out / "top.v").write_text(verilog, encoding="utf-8")
    (out / "harness.cpp").write_text(harness, encoding="utf-8")
    jobs = jobs or max(1, (os.cpu_count() or 2) // 2)
    subprocess.run(
        ["verilator", "--cc", "top.v", "--top-module", top, "--prefix", f"V{top}", "-O3",
         "--x-assign", "0", "--x-initial", "0", "--noassert", "-Wno-fatal", "-Wno-lint",
         "-Wno-style", "--build", "-j", str(jobs), "-CFLAGS", "-fPIC -O2"],
        cwd=out, check=True, capture_output=True,
    )  # fmt: skip
    root = subprocess.run(["verilator", "--getenv", "VERILATOR_ROOT"], capture_output=True,
                          text=True, check=True).stdout.strip()  # fmt: skip
    inc = Path(root) / "include"
    obj = out / "obj_dir"
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-O2", "-std=c++17", f"-I{obj}", f"-I{inc}",
         f"-I{inc / 'vltstd'}", "harness.cpp", str(obj / f"V{top}__ALL.a"),
         str(obj / "libverilated.a"), "-lpthread", "-latomic", "-o", lib.name],
        cwd=out, check=True, capture_output=True,
    )  # fmt: skip
    shutil.rmtree(obj, ignore_errors=True)
    return lib


class Bench:
    def __init__(self, unit: str):
        self.lib = ctypes.CDLL(str(build(unit)))
        self.lib.fz_new.restype = ctypes.c_void_p
        self.lib.fz_run.restype = ctypes.c_uint64
        ptr, u64 = ctypes.c_void_p, ctypes.c_uint64
        self.lib.fz_run.argtypes = [ptr, u64] + [ptr] * 6 + [u64, u64]
        self.lib.fz_free.argtypes = [ctypes.c_void_p]
        self.p = self.lib.fz_new()

    def run(self, a, b, c, d, ctl) -> np.ndarray:
        n = len(a)
        cols = [np.ascontiguousarray(v, dtype=np.uint64) for v in (a, b, c, d)]
        ctl = np.ascontiguousarray(ctl, dtype=np.uint8)
        out = np.zeros(n, dtype=np.uint64)
        k = self.lib.fz_run(self.p, n, *(v.ctypes.data for v in cols), ctl.ctypes.data,
                            out.ctypes.data, n, 256)  # fmt: skip
        if k != n:
            raise RuntimeError(f"{k} results for {n} operand sets")
        return out

    def close(self):
        self.lib.fz_free(self.p)


# --- operands -----------------------------------------------------------------------------

F = np.float64
SPECIALS = np.array([0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0**-1074, -(2.0**-1074),
                     np.finfo(F).max, -np.finfo(F).max, 2.0**-1022, 1.5, 2.0**53, 0.5,
                     2.0**-1022 - 2.0**-1074, 3.0], dtype=F)  # fmt: skip


def _bits_any(rng, n):
    return rng.integers(0, 2**64, n, dtype=np.uint64).view(F)


def _finite(v):
    return np.where(np.isfinite(v), v, 1.0)


def _scaled(rng, n, lo, hi):
    return rng.standard_normal(n) * 2.0 ** rng.integers(lo, hi, n).astype(F)


def _pairs(rng, n):
    """(a, b): six kinds of pair in equal parts (test_fp64._operands's, at scale)."""
    k = n // 6
    tiny = 2.0**-1022
    x = _scaled(rng, k, -60, 60)
    with np.errstate(all="ignore"):
        parts = [
            (_scaled(rng, k, -60, 60), _scaled(rng, k, -60, 60) * 2.0 ** rng.integers(-60, 60, k)),
            (x, -(x.view(np.int64) + rng.integers(-3, 4, k)).view(F)),  # near-cancellation
            (rng.uniform(-2, 2, k) * tiny,
             rng.uniform(-2, 2, k) * tiny * rng.choice([1.0, 1e-3, 2.0**-50, 2**40], k)),
            (rng.uniform(-1, 1, k) * 1.7e308,
             rng.uniform(-1, 1, k) * 1.7e308 * rng.choice([1.0, 1e-300, 2.0, 1e-308], k)),
            (_scaled(rng, k, -1074, 1023), _scaled(rng, k, -1074, 1023)),  # every exponent
        ]  # fmt: skip
    rest = n - 5 * k
    parts.append((_bits_any(rng, rest), _bits_any(rng, rest)))
    a = np.concatenate([p[0] for p in parts])
    b = np.concatenate([p[1] for p in parts])
    return a, b


def _with_specials(cols, first: bool, finite: bool = False):
    """The cross product of SPECIALS (the finite ones for a unit that takes finite operands
    only) on the first two columns, in the first chunk."""
    if not first:
        return cols
    sp = SPECIALS[np.isfinite(SPECIALS)] if finite else SPECIALS
    p, q = np.meshgrid(sp, sp)
    extra = [p.ravel(), q.ravel()] + [np.full(p.size, c[0]) for c in cols[2:]]
    return [np.concatenate([e.astype(c.dtype), c]) for e, c in zip(extra, cols)]


_M64 = (1 << 64) - 1


def _i2f_ints(rng, n: int, first: bool) -> list[int]:
    """Integers for Stage B's conversion: in six equal parts, every bit length (both signs),
    exact ties (the 25th bit set, nothing below), their neighbours (one either side), runs
    of ones that carry into the next binade, small values (exact), and uniform two's
    complement patterns; the extremes and the binade edges first."""
    import random

    r = random.Random(int(rng.integers(2**63)))
    top = 1 << (I2F_W - 1)
    k = n // 6
    out = []
    if first:  # added to the n
        out += [0, 1, -1, top - 1, -top, -(top - 1), 2**24, 2**24 + 1, 2**25 - 1, 2**25 + 1,
                -(2**24) - 1, 2**111 + 2**87, 2**111 + 3 * 2**87, 2**111 + 2**87 + 1]  # fmt: skip
    extra = len(out)
    sign = lambda v: -v if r.random() < 0.5 else v  # noqa: E731
    for _ in range(k):
        b = r.randint(1, I2F_W - 1)
        out.append(sign((1 << (b - 1)) | r.getrandbits(b - 1) if b > 1 else 1))
    ties = []
    for _ in range(k):
        sh = r.randint(0, I2F_W - 26)
        ties.append(sign(((r.getrandbits(23) | 1 << 23) * 2 + 1) << sh))
    out += ties
    for t in ties:  # a tie with one more or one less below its guard bit
        out.append(t + r.choice((-1, 1)))
    for _ in range(k):
        sh = r.randint(0, I2F_W - 26)
        out.append(sign(((1 << 25) - 1) << sh | (r.getrandbits(sh) if sh else 0)))
    for _ in range(k):
        out.append(r.randint(-(2**24), 2**24))
    want = n + extra
    while len(out) < want:
        out.append(r.getrandbits(I2F_W) - top)
    return out


def _i2f_cols(vals: list[int]):
    u = [v & ((1 << I2F_W) - 1) for v in vals]
    lo = np.fromiter((x & _M64 for x in u), np.uint64, len(u))
    hi = np.fromiter((x >> 64 for x in u), np.uint64, len(u))
    z = np.zeros(len(u), np.uint64)
    return lo, hi, z, z.copy(), np.zeros(len(u), np.uint8)


def _i2f_value(lo, hi) -> list[int]:
    top = 1 << (I2F_W - 1)
    vals = [int(a) | int(b) << 64 for a, b in zip(lo, hi)]
    return [v - (1 << I2F_W) if v >= top else v for v in vals]


def _i2f_classes(lo, hi) -> dict:
    """zero, exact (nothing rounded off), tie (exactly half an ulp off), carry (rounded up
    into the next binade), other."""
    c = dict.fromkeys(("zero", "exact", "tie", "carry", "other"), 0)
    for v in _i2f_value(lo, hi):
        m = abs(v)
        if m == 0:
            c["zero"] += 1
            continue
        sh = m.bit_length() - 24
        if sh <= 0 or not m & ((1 << sh) - 1):
            c["exact"] += 1
        elif m & ((1 << sh) - 1) == 1 << (sh - 1):
            c["tie"] += 1
        elif (m >> sh) == (1 << 24) - 1 and m >> (sh - 1) & 1:
            c["carry"] += 1
        else:
            c["other"] += 1
    return c


def operands(unit: str, rng, n: int, first: bool):
    """(a, b, c, d, ctl) for ``n`` cases of ``unit`` (the specials' cross product added in the
    first chunk)."""
    if unit == "i2f":
        return _i2f_cols(_i2f_ints(rng, n, first))
    z = np.zeros(n, dtype=F)
    ctl = np.zeros(n, dtype=np.uint8)
    if unit in ("add", "mul"):
        a, b = _pairs(rng, n)
        if unit == "add":
            ctl = rng.integers(0, 2, n).astype(np.uint8)
    elif unit == "div":
        a, b = _pairs(rng, n)
        k = n // 8  # exact quotients and their neighbourhood
        a[:k] = rng.integers(-(2**20), 2**20, k).astype(F)
        b[:k] = rng.integers(1, 2**10, k).astype(F)
        b[k : 2 * k] = 2.0 ** rng.integers(-1074, 1024, k).astype(F)  # powers of two
    elif unit == "sqrt":
        k = n // 5
        r = rng.integers(1, 2**26, k).astype(F)
        with np.errstate(all="ignore"):
            a = np.concatenate([
                np.abs(_scaled(rng, k, -1074, 1023)),
                rng.uniform(0, 4, k) * 2.0**-1022,  # subnormal and near
                r * r,  # perfect squares
                ((r * r).view(np.int64) + rng.integers(-2, 3, k)).view(F),  # next to them
                _bits_any(rng, n - 4 * k),
            ])  # fmt: skip
        b = z
    elif unit == "rint":
        k = n // 4
        a = np.concatenate([
            _scaled(rng, k, -3, 60),
            rng.integers(-(2**52), 2**52, k).astype(F) + 0.5,  # ties (exact below 2^52)
            _scaled(rng, k, -1074, 1023),
            _bits_any(rng, n - 3 * k),
        ])  # fmt: skip
        b = z
    elif unit == "exp":
        from railnet.hostmath import _EXP_HI, _EXP_LO

        k = n // 6
        edges = np.array([_EXP_HI, _EXP_LO, -708.3964185322641, 0.0], dtype=F)
        near = edges[rng.integers(0, len(edges), k)]
        near = (near.view(np.int64) + rng.integers(-(2**20), 2**20, k)).view(F)
        a = np.concatenate([
            rng.uniform(-30, 0, k),  # softmax's range
            rng.uniform(_EXP_LO - 5, _EXP_HI + 5, k),
            _scaled(rng, k, -1074, 0),  # tiny of every scale
            near,  # either side of the overflow, the underflow, the subnormal edge, zero
            rng.uniform(-745, -708, k),  # results subnormal
            _bits_any(rng, n - 5 * k),
        ])  # fmt: skip
        b = z
    elif unit in ("gelu", "silu"):
        k = n // 6
        x = np.concatenate([
            rng.standard_normal(2 * k) * 3.0,  # the MLP's range
            _scaled(rng, k, -1074, 0),
            rng.uniform(-90, 90, k),  # past tanh's saturation, SiLU's clip at +-60
            _scaled(rng, k, -200, 200),  # x^3 overflowing and underflowing
            _finite(_bits_any(rng, n - 5 * k)),
        ])  # fmt: skip
        mul = np.where(rng.random(n) < 0.2, 1.0, rng.standard_normal(n) * 2.0)
        mul = np.where(rng.random(n) < 0.05, _finite(_bits_any(rng, n)), mul)
        a, b = x, mul
    elif unit == "rope":
        k = n // 2
        x = np.concatenate([_scaled(rng, k, -20, 20), _finite(_bits_any(rng, n - k))])
        other = np.concatenate([_scaled(rng, k, -20, 20), _finite(_bits_any(rng, n - k))])
        ang = rng.uniform(0, 2**15, n) * 10000.0 ** -rng.random(n)
        cos, sin = np.cos(ang), np.sin(ang)
        j = rng.random(n) < 0.05  # any finite table entry
        cos[j], sin[j] = _finite(_bits_any(rng, j.sum())), _finite(_bits_any(rng, j.sum()))
        ctl = rng.integers(0, 2, n).astype(np.uint8)
        a, b, c, d = _with_specials([x, other, cos, sin], first, finite=True)
        return a, b, c, d, np.concatenate([np.zeros(len(a) - n, np.uint8), ctl])
    else:
        raise ValueError(unit)
    a, b, c, d = _with_specials([a, b, np.zeros(len(a)), np.zeros(len(a))], first,
                                finite=unit in ("gelu", "silu"))  # fmt: skip
    if len(ctl) != len(a):
        ctl = np.concatenate([np.zeros(len(a) - len(ctl), np.uint8), ctl])
    return a, b, c, d, ctl


def reference(unit: str, a, b, c, d, ctl) -> np.ndarray:
    """The host's result bits (NaN results the canonical quiet NaN but for exp's and rint's
    NaN, compared by class: see ``compare``)."""
    from hardware.rtl.fp64 import QNAN
    from railnet.hostmath import exp_reference, gelu_tanh_reference

    if unit == "i2f":
        from railnet.runtime.bf16_tile_model import int_to_f32_bits

        vals = _i2f_value(a, b)
        return np.fromiter((int_to_f32_bits(v) for v in vals), np.uint64, len(vals))
    with np.errstate(all="ignore"):
        if unit == "add":
            v = np.where(ctl == 1, a - b, a + b)
        elif unit == "mul":
            v = a * b
        elif unit == "div":
            v = a / b
        elif unit == "sqrt":
            v = np.sqrt(a)
        elif unit == "rint":
            v = np.rint(a)
        elif unit == "exp":
            v = exp_reference(a)
        elif unit == "gelu":
            v = gelu_tanh_reference(a, b)
        elif unit == "silu":
            from railnet.transformer import silu

            v = silu(a) * b
        elif unit == "rope":
            rot = np.where(ctl == 1, -b, b)
            v = a * c + rot * d
    w = v.view(np.uint64).copy()
    if unit not in ("exp", "rint"):
        w[np.isnan(v)] = QNAN
    return w


def compare(unit: str, got, want, a) -> np.ndarray:
    """Indices that differ (exp: a NaN in, the same NaN out; rint: a NaN stays a NaN)."""
    bad = got != want
    if unit == "rint":
        both = np.isnan(got.view(F)) & np.isnan(want.view(F))
        bad &= ~both
    return np.flatnonzero(bad)


def _classes(bits) -> dict:
    v = bits.view(F)
    e = (bits >> np.uint64(52)) & np.uint64(0x7FF)
    return {
        "zero": int(np.count_nonzero(v == 0)),
        "subnormal": int(np.count_nonzero((e == 0) & (v != 0))),
        "normal": int(np.count_nonzero((e != 0) & (e != 0x7FF))),
        "inf": int(np.count_nonzero(np.isinf(v))),
        "nan": int(np.count_nonzero(np.isnan(v))),
    }


def fuzz(unit: str, cases: int, chunk: int, seed: int) -> dict:
    rng = np.random.default_rng([seed, UNITS.index(unit)])
    t0 = time.perf_counter()
    bench = Bench(unit)
    build_s = time.perf_counter() - t0
    done = 0
    sim_s = 0.0
    bad_examples = []
    mismatches = 0
    classes: dict = {}
    try:
        while done < cases:
            n = min(chunk, cases - done)
            cols = operands(unit, rng, n, first=done == 0)
            t0 = time.perf_counter()
            got = bench.run(*(c.view(np.uint64) if c.dtype == F else c for c in cols[:4]),
                            cols[4])  # fmt: skip
            sim_s += time.perf_counter() - t0
            want = reference(unit, *cols)
            bad = compare(unit, got, want, cols[0])
            mismatches += bad.size
            for i in bad[: max(0, 8 - len(bad_examples))]:
                bad_examples.append({
                    "operands": [hex(int(np.asarray(c).view(np.uint64)[i])) for c in cols[:4]]
                    + [int(cols[4][i])],
                    "got": hex(int(got[i])),
                    "want": hex(int(want[i])),
                })  # fmt: skip
            got_classes = _i2f_classes(*cols[:2]) if unit == "i2f" else _classes(want)
            for k, v in got_classes.items():
                classes[k] = classes.get(k, 0) + v
            done += len(got)
            print(f"{unit}: {done:,} cases, {mismatches} mismatches", flush=True)
    finally:
        bench.close()
    return {
        "unit": unit,
        "cases": done,
        "mismatches": int(mismatches),
        "examples": bad_examples,
        "result_classes": classes,
        "build_s": round(build_s, 1),
        "sim_s": round(sim_s, 1),
        "mcases_per_s": round(done / sim_s / 1e6, 2) if sim_s else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--units", nargs="+", default=list(UNITS), choices=UNITS)
    ap.add_argument("--cases", type=int, default=10_000_000)
    ap.add_argument("--chunk", type=int, default=1 << 20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if shutil.which("verilator") is None:
        print("verilator is not installed", file=sys.stderr)
        return 2
    path = Path(args.out)
    prev = json.loads(path.read_text()) if path.exists() else {}
    runs = {r["unit"]: r for r in prev.get("runs", [])}
    for unit in args.units:
        runs[unit] = fuzz(unit, args.cases, args.chunk, args.seed)
        report = {
            "description": __doc__.split("\n\n")[0],
            "measured": time.strftime("%Y-%m-%d"),
            "evidence_tier": "SIMULATED (Verilator-compiled RTL against the host's float64)",
            "seed": args.seed,
            "runs": [runs[u] for u in UNITS if u in runs],
            "total_cases": sum(r["cases"] for r in runs.values()),
            "total_mismatches": sum(r["mismatches"] for r in runs.values()),
        }
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({u: (r["cases"], r["mismatches"]) for u, r in runs.items()}))
    return 0 if all(r["mismatches"] == 0 for r in runs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
