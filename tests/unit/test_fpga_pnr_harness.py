"""The FPGA P&R harness must keep the whole grid alive with three pins.

If an input were constant or an output unobserved, synthesis would prune the
logic behind it and the harness's P&R result would describe a smaller design
than the grid. These tests pin both properties in simulation.
"""

from __future__ import annotations

from amaranth.back import rtlil
from amaranth.lib import wiring
from amaranth.sim import Simulator

from hardware.fpga.pnr_harness import CardPnRHarness, GridPnRHarness, top_ports

SMALL = dict(num_tiles=2, rails=8, codebook_depth=8, route_depth=16)


def test_harness_exposes_only_clock_reset_and_leds():
    harness = GridPnRHarness(**SMALL)
    assert sorted(harness.signature.members.keys()) == ["clk", "debug_leds", "rst_n"]
    text = rtlil.convert(harness, name="h")
    for port in ("clk", "rst_n", "debug_leds"):
        assert f"\\{port}" in text


def test_every_top_input_toggles_and_the_leds_move():
    harness = GridPnRHarness(**SMALL)
    ins, _outs = top_ports(harness.top)
    seen = {v.name: set() for v in ins}
    leds_seen: set = set()

    async def bench(ctx):
        ctx.set(harness.rst_n, 1)
        for _ in range(160):
            ctx.set(harness.clk, 0)
            await ctx.delay(5e-9)
            ctx.set(harness.clk, 1)
            await ctx.delay(5e-9)
            leds_seen.add(ctx.get(harness.debug_leds))
            for v in ins:
                seen[v.name].add(ctx.get(v))

    sim = Simulator(harness)
    sim.add_testbench(bench)
    sim.run()
    stuck = sorted(name for name, values in seen.items() if len(values) < 2)
    assert not stuck, f"inputs never toggle (synthesis would constant-fold them): {stuck}"
    assert len(leds_seen) > 4, f"LED signature barely moves: {sorted(leds_seen)}"


def test_resident_top_harness_drives_every_input():
    harness = GridPnRHarness(resident_words=64, x_depth=32, **SMALL)
    ins, _outs = top_ports(harness.top)
    assert {"s_axis_load_tdata", "s_axis_tdata", "s_axi_wdata"} <= {v.name for v in ins}
    seen = {v.name: set() for v in ins}

    async def bench(ctx):
        ctx.set(harness.rst_n, 1)
        for _ in range(120):
            ctx.set(harness.clk, 0)
            await ctx.delay(5e-9)
            ctx.set(harness.clk, 1)
            await ctx.delay(5e-9)
            for v in ins:
                seen[v.name].add(ctx.get(v))

    sim = Simulator(harness)
    sim.add_testbench(bench)
    sim.run()
    assert not [n for n, vals in seen.items() if len(vals) < 2]


def test_input_width_covers_the_whole_top_interface():
    ins, outs = top_ports(GridPnRHarness(**SMALL).top)
    names = {v.name for v in ins}
    assert {"s_axis_tdata", "s_axi_wdata", "prog_route_data", "prog_rail_data"} <= names
    assert {"m_axis_tdata", "s_axi_rdata", "irq"} <= {v.name for v in outs}


CARD_SMALL = dict(
    num_tiles=2, rails=8, codebook_depth=8, x_depth=32, prog_words=32, route_w=4, prog_port="onchip"
)  # 2 x 4-bit route ids: too narrow for program words


def test_card_harness_has_three_pins_and_a_pll():
    harness = CardPnRHarness(**CARD_SMALL)
    assert sorted(harness.signature.members.keys()) == ["clk", "debug_leds", "rst_n"]
    text = rtlil.convert(harness, name="h")
    assert "EHXPLLL" in text and "\CLKOP_DIV" in text


def test_card_harness_drives_every_input_in_both_clock_domains():
    harness = CardPnRHarness(pll=False, **CARD_SMALL)
    card = harness.card
    ins = [v for _p, member, v in card.signature.flatten(card) if member.flow == wiring.In]
    assert {"w_resp_data", "w_req_ready", "s_axis_load_tdata", "s_axi_wdata"} <= {
        v.name for v in ins
    }
    seen = {v.name: set() for v in ins}
    leds_seen: set = set()

    async def host_clock(ctx):
        while True:
            ctx.set(harness.clk, 0)
            await ctx.delay(5e-9)
            ctx.set(harness.clk, 1)
            await ctx.delay(5e-9)

    async def core_clock(ctx):
        while True:
            ctx.set(harness.sim_core_clk, 0)
            await ctx.delay(6.5e-9)
            ctx.set(harness.sim_core_clk, 1)
            await ctx.delay(6.5e-9)

    async def bench(ctx):
        ctx.set(harness.rst_n, 1)
        for _ in range(400):
            await ctx.delay(3.7e-9)
            leds_seen.add(ctx.get(harness.debug_leds))
            for v in ins:
                seen[v.name].add(ctx.get(v))

    sim = Simulator(harness)
    sim.add_process(host_clock)
    sim.add_process(core_clock)
    sim.add_testbench(bench)
    sim.run()
    stuck = sorted(name for name, values in seen.items() if len(values) < 2)
    assert not stuck, f"inputs never toggle: {stuck}"
    # the host half of the signature moves; the core half watches the DRAM request port,
    # which stays idle until random CSR traffic happens to arm a layer
    assert len({v & 3 for v in leds_seen}) > 2
