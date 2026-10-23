"""The Verilator export's RTLIL with its identical modules merged (verilator_sim.dedupe_rtlil).

Amaranth writes a module per instance; the layer sequencer's units are hundreds of modules
the same line for line, and Yosys's export took half an hour on them. Merged, an instance of
any of them is an instance of one: the same logic, a fraction of the RTLIL. The Verilator
tests (test_verilator_bridge.py: the same card as Amaranth's simulator, cycle for cycle)
build every design through it.
"""

from __future__ import annotations

import pytest

pytest.importorskip("amaranth")


def _two_adders():
    from amaranth import Module
    from amaranth.lib import wiring
    from amaranth.lib.wiring import In, Out

    from hardware.rtl.fp64 import Fp64Add

    class Two(wiring.Component):
        def __init__(self):
            ports = {"a": In(64), "b": In(64), "v": In(1), "s": In(1)}
            super().__init__(ports | {"y0": Out(64), "y1": Out(64)})

        def elaborate(self, platform):
            m = Module()
            m.submodules.u0 = u0 = Fp64Add()
            m.submodules.u1 = u1 = Fp64Add()
            for u in (u0, u1):  # wired alike (Amaranth orders a module's ports by its nets)
                m.d.comb += [
                    u.a.eq(self.a),
                    u.b.eq(self.b),
                    u.sub.eq(self.s),
                    u.valid_in.eq(self.v),
                ]
            m.d.comb += [self.y0.eq(u0.y), self.y1.eq(u1.y)]
            return m

    return Two()


def test_identical_instances_become_one_module():
    from amaranth.back import rtlil

    from hardware.rtl.verilator_sim import dedupe_rtlil

    il = rtlil.convert(_two_adders(), name="two")
    out = dedupe_rtlil(il)
    assert il.count("\nmodule ") - out.count("\nmodule ") == 1
    cells = [ln.split()[1] for ln in out.splitlines() if ln.strip().startswith("cell \\two.")]
    assert len(cells) == 2 and cells[0] == cells[1]  # both instances of the one kept
    assert dedupe_rtlil(out) == out  # nothing left to merge


def test_only_identical_modules_merge_and_parents_follow_their_children():
    from hardware.rtl.verilator_sim import dedupe_rtlil

    leaf = "  wire width 1 input 1 \\a\n  wire width 1 output 2 \\y\n  connect \\y \\a\nend\n"
    other = leaf.replace("connect \\y \\a", "connect \\y 1'0")
    mid = "  cell \\{} \\c\n    connect \\a \\a\n  end\nend\n"
    il = (
        f"module \\l0\n{leaf}module \\l1\n{leaf}module \\l2\n{other}"
        f"module \\m0\n{mid.format('l0')}module \\m1\n{mid.format('l1')}"
        f"attribute \\top 1\nmodule \\t\n  cell \\m0 \\x\n  end\n  cell \\m1 \\y\n  end\n"
        "  cell \\l2 \\z\n  end\nend\n"
    )
    out = dedupe_rtlil(il)
    names = [ln.split()[1] for ln in out.splitlines() if ln.startswith("module ")]
    assert names == ["\\l0", "\\l2", "\\m0", "\\t"]  # l1 is l0; then m1 is m0; l2 differs
    assert "cell \\m0 \\y" in out and "cell \\l2 \\z" in out
