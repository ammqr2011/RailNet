"""One Amaranth component compiled by Verilator, driven port by port from Python.

``VerilatedComponent(dut)`` exports ``dut`` (a ``wiring.Component`` on the ``sync`` clock)
to Verilog as ``verilator_sim`` does the card (RTLIL with identical modules merged, Yosys
``write_verilog``), compiles it with a small C++ bench into a shared library, and offers
the testbench calls of Amaranth's simulator: ``set(port, value)``, ``get(port)`` (the
outputs as they settle on the current inputs) and ``tick()`` (one rising edge). A unit the
Amaranth simulator takes minutes or hours over -- an attention head of a 32B model with
eight lanes is a thousand float64 operators -- runs in Verilator at tens of thousands of
cycles a second, for its cycle counts and its bits.

Needs ``verilator`` (5.x) and a C++ compiler; the library is cached under
hardware/rtl/build/verilator/ by a hash of the Verilog and the bench. SIMULATED.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

_BENCH = r"""
#include "V__TOP__.h"
#include "verilated.h"
#include <cstdint>

static inline void setw(CData& p, const uint32_t* w) { p = (CData)w[0]; }
static inline void setw(SData& p, const uint32_t* w) { p = (SData)w[0]; }
static inline void setw(IData& p, const uint32_t* w) { p = w[0]; }
static inline void setw(QData& p, const uint32_t* w) { p = (QData)w[0] | ((QData)w[1] << 32); }
template <std::size_t N> static inline void setw(VlWide<N>& p, const uint32_t* w) {
    for (std::size_t i = 0; i < N; i++) p[i] = w[i];
}
static inline void getw(CData p, uint32_t* w) { w[0] = p; }
static inline void getw(SData p, uint32_t* w) { w[0] = p; }
static inline void getw(IData p, uint32_t* w) { w[0] = p; }
static inline void getw(QData p, uint32_t* w) { w[0] = (uint32_t)p; w[1] = (uint32_t)(p >> 32); }
template <std::size_t N> static inline void getw(const VlWide<N>& p, uint32_t* w) {
    for (std::size_t i = 0; i < N; i++) w[i] = p[i];
}

struct Vc { VerilatedContext* ctx; V__TOP__* t; uint64_t cycles = 0; };

extern "C" {
void* vc_new() {
    Vc* v = new Vc();
    v->ctx = new VerilatedContext();
    v->t = new V__TOP__(v->ctx);
    v->t->clk = 0;
    v->t->rst = 0;
    v->t->eval();
    return v;
}
void vc_free(void* p) { Vc* v = (Vc*)p; v->t->final(); delete v->t; delete v->ctx; delete v; }
void vc_set(void* p, int port, const uint32_t* w) {
    V__TOP__* t = ((Vc*)p)->t;
    switch (port) {
__SETS__
    }
}
void vc_get(void* p, int port, uint32_t* w) {
    V__TOP__* t = ((Vc*)p)->t;
    t->eval();
    switch (port) {
__GETS__
    }
}
void vc_tick(void* p, uint64_t n) {
    Vc* v = (Vc*)p;
    for (uint64_t i = 0; i < n; i++) {
        v->t->eval();
        v->t->clk = 1;
        v->t->eval();
        v->t->clk = 0;
        v->t->eval();
    }
    v->cycles += n;
}
uint64_t vc_cycles(void* p) { return ((Vc*)p)->cycles; }
}
"""


def _ports(dut) -> list[tuple[str, int, bool]]:
    """(name, width, is an input) of each of ``dut``'s ports, in signature order."""
    from amaranth.lib.wiring import Flow

    out = []
    for path, member, value in dut.signature.flatten(dut):
        out.append(("__".join(str(p) for p in path), len(value), member.flow == Flow.In))
    return out


def build(dut, top: str = "unit", jobs: int | None = None) -> tuple[Path, list]:
    """The compiled bench of ``dut`` (cached) and its ports."""
    from hardware.rtl.verilator_sim import BUILD, _verilog_isolated

    if shutil.which("verilator") is None:
        raise RuntimeError("verilator is not installed")
    ports = _ports(dut)
    verilog = _verilog_isolated(dut, top)
    sets = "\n".join(
        f"        case {i}: setw(t->{name}, w); break;"
        for i, (name, _w, is_in) in enumerate(ports)
        if is_in
    )
    gets = "\n".join(
        f"        case {i}: getw(t->{name}, w); break;" for i, (name, _w, _in) in enumerate(ports)
    )
    bench = _BENCH.replace("__TOP__", top).replace("__SETS__", sets).replace("__GETS__", gets)
    key = hashlib.sha1((verilog + bench).encode()).hexdigest()[:16]
    out = BUILD / f"unit_{key}"
    lib = out / "libunit.so"
    if lib.exists():
        return lib, ports
    out.mkdir(parents=True, exist_ok=True)
    (out / "top.v").write_text(verilog, encoding="utf-8")
    (out / "bench.cpp").write_text(bench, encoding="utf-8")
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
         f"-I{inc / 'vltstd'}", "bench.cpp", str(obj / f"V{top}__ALL.a"),
         str(obj / "libverilated.a"), "-lpthread", "-latomic", "-o", lib.name],
        cwd=out, check=True, capture_output=True,
    )  # fmt: skip
    shutil.rmtree(obj, ignore_errors=True)
    return lib, ports


class VerilatedComponent:
    """``dut`` in Verilator: ``set``, ``get`` and ``tick`` as Amaranth's testbench has them
    (``get`` of an output: its value on the inputs as last set, after the last edge)."""

    def __init__(self, dut, top: str = "unit"):
        path, ports = build(dut, top)
        self._lib = ctypes.CDLL(str(path))
        self._lib.vc_new.restype = ctypes.c_void_p
        for f in ("vc_set", "vc_get"):
            getattr(self._lib, f).argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        self._lib.vc_tick.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self._lib.vc_cycles.argtypes = [ctypes.c_void_p]
        self._lib.vc_cycles.restype = ctypes.c_uint64
        self._lib.vc_free.argtypes = [ctypes.c_void_p]
        self._p = self._lib.vc_new()
        self._ports = {name: (i, width, is_in) for i, (name, width, is_in) in enumerate(ports)}
        self._buf = {
            name: (ctypes.c_uint32 * max(2, -(-width // 32)))()
            for name, (_i, width, _in) in self._ports.items()
        }

    def set(self, port: str, value: int) -> None:
        i, width, is_in = self._ports[port]
        if not is_in:
            raise ValueError(f"{port} is an output")
        buf = self._buf[port]
        value = int(value) & ((1 << width) - 1)
        for k in range(len(buf)):
            buf[k] = (value >> (32 * k)) & 0xFFFFFFFF
        self._lib.vc_set(self._p, i, buf)

    def get(self, port: str) -> int:
        i, width, _in = self._ports[port]
        buf = self._buf[port]
        self._lib.vc_get(self._p, i, buf)
        return sum(int(buf[k]) << (32 * k) for k in range(len(buf))) & ((1 << width) - 1)

    def tick(self, n: int = 1) -> None:
        self._lib.vc_tick(self._p, n)

    @property
    def cycles(self) -> int:
        return int(self._lib.vc_cycles(self._p))

    def close(self) -> None:
        if self._p:
            self._lib.vc_free(self._p)
            self._p = None


__all__ = ["VerilatedComponent", "build"]
