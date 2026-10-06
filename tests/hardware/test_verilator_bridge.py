"""The Verilator-compiled card against the Amaranth simulation of the same RTL.

hardware/rtl/verilator_sim.py compiles ResidentWeightTop with Verilator and runs the bench
in C++. It has to be the same card, driven the same way: the driver loads and dispatches
the same layers through both, and the results must equal the golden model and each other,
and every dispatch must take the same number of cycles. Skipped without verilator.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest

pytest.importorskip("amaranth")
pytestmark = pytest.mark.skipif(shutil.which("verilator") is None, reason="needs verilator")

CARD = dict(
    num_tiles=4,
    rails=16,
    datapath="bf16w",
    lanes=3,
    codebook_depth=64,
    codebook_banks=1,
    codebook_share=2,
    rail_share=True,
    resident_words=4096,
    x_depth=128,
    prog_words=512,
    route_w=8,
    route_code_short=3,
    route_code_groups=2,
    term_reg=True,
    rmw_reg=True,
)


def _run(bridge, layers, xs):
    from railnet.runtime.pcie import RailNetPCIeDriver

    drv = RailNetPCIeDriver(bridge=bridge)
    for ct in layers:
        drv.load_resident(ct)
    out, cycles = [], []
    for ct, x in xs:
        c0 = bridge.cycles
        out.append(drv.dispatch_linear(x, ct))
        cycles.append(bridge.cycles - c0)
    return out, cycles


def test_verilator_and_amaranth_run_the_same_card_in_the_same_cycles():
    from hardware.rtl.cosim import RtlSimBridge
    from hardware.rtl.verilator_sim import VerilatorBridge
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(71)
    a = bf16_tensor(rng, 10, 96, rails=16, routes=40, max_terms=3)
    a.route_ids = np.minimum(rng.geometric(0.12, a.route_ids.shape) - 1, 39)
    b = bf16_tensor(rng, 6, 64, rails=16, routes=30, max_terms=3)
    xs = []
    for ct in (a, b, a):
        xs.append(
            (ct, rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-6, 3, ct.in_features))
        )

    amaranth = RtlSimBridge(
        weight_port="external", prog_port="external", dram_latency=12, dram_interval=1, **CARD
    )
    try:
        y_am, cyc_am = _run(amaranth, (a, b), xs)
    finally:
        amaranth.close()
    verilated = VerilatorBridge(dram_latency=12, dram_interval=1, **CARD)
    try:
        y_vl, cyc_vl = _run(verilated, (a, b), xs)
        assert verilated.read_csr(0x60) == 0x524E4301  # CARD_ID
    finally:
        verilated.close()
    for (ct, x), ya, yv in zip(xs, y_am, y_vl):
        np.testing.assert_array_equal(yv, golden(ct, x, lanes=3))
        np.testing.assert_array_equal(yv, ya)
    assert cyc_vl == cyc_am, (cyc_vl, cyc_am)


def test_the_board_card_top_with_two_clocks_under_verilator():
    """The card top (RailNetCardTop: the PCIe-side clock crossings, the register slice, the
    write hold while a load drains, the abort's result drop) compiled by Verilator, its
    host clock at 100 and its core at ~77 MHz (and at the opposite ratio): the driver gets
    the golden results, as from the Amaranth simulation of the same card top; the cycle
    counts differ only by the crossings' phase."""
    from hardware.rtl.cosim import RtlSimBridge
    from hardware.rtl.verilator_sim import VerilatorBridge
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(72)
    a = bf16_tensor(rng, 10, 96, rails=16, routes=40, max_terms=3)
    a.route_ids = np.minimum(rng.geometric(0.12, a.route_ids.shape) - 1, 39)
    b = bf16_tensor(rng, 6, 64, rails=16, routes=30, max_terms=3)
    xs = [
        (ct, rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-6, 3, ct.in_features))
        for ct in (a, b, a, b)
    ]
    amaranth = RtlSimBridge(
        weight_port="external",
        prog_port="external",
        dram_latency=12,
        dram_interval=1,
        card_top=True,
        **CARD,
    )
    try:
        y_am, _ = _run(amaranth, (a, b), xs)
    finally:
        amaranth.close()
    for clocks in ((10, 13), (13, 7)):
        verilated = VerilatorBridge(
            dram_latency=12, dram_interval=1, card_top=True, clocks=clocks, **CARD
        )
        try:
            y_vl, cyc = _run(verilated, (a, b), xs)
            assert verilated.read_csr(0x60) == 0x524E4301  # CARD_ID, across the crossing
            ratio = verilated.core_cycles / verilated.cycles
        finally:
            verilated.close()
        for (ct, x), ya, yv in zip(xs, y_am, y_vl):
            np.testing.assert_array_equal(yv, golden(ct, x, lanes=3))
            np.testing.assert_array_equal(yv, ya)
        assert abs(ratio - clocks[0] / clocks[1]) < 0.01  # both clocks ran at their rates
        assert all(c > 0 for c in cyc)
