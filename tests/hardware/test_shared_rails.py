"""One rail memory for every tile: RailNetGrid(rail_share=True).

A layer's rails are the same in every tile -- the driver and the on-card engine write them
by broadcast -- and every tile's Stage B issues the same rail index in the same cycle (one
start_reduction, one rail count). So the grid keeps one rail memory, read at tile 0's
index, instead of one block RAM per tile. Every result must equal the golden model: the
host passes, and the resident card at 256 rails / 3 lanes with shared codebooks, the coded
stream and overlap.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("amaranth")


def _modules(rtlil_text: str) -> dict:
    """RTLIL module name -> its text."""
    return {
        m.group(1): m.group(2)
        for m in re.finditer(r"^module (\S+)\n(.*?)^end$", rtlil_text, re.M | re.S)
    }


def test_the_grid_holds_the_only_rail_memory():
    from amaranth.back import rtlil

    from hardware.rtl.bf16w_tile import RailNetBf16wTile
    from hardware.rtl.grid import RailNetGrid

    tile = rtlil.convert(RailNetBf16wTile(rails=16, lanes=3, codebook_banks=1, external_rails=True))
    assert "rail_mem" not in tile
    grid = RailNetGrid(
        num_tiles=4,
        rails=16,
        datapath="bf16w",
        lanes=3,
        codebook_banks=1,
        codebook_share=2,
        route_source="stream",
        rail_share=True,
    )
    mods = _modules(rtlil.convert(grid, name="grid"))
    holders = [
        name for name, body in mods.items() if re.search(r"memory .*\\rail_mem$", body, re.M)
    ]
    assert holders == ["\\grid"], holders


def test_shared_rails_are_a_bf16w_option():
    from hardware.rtl.bf16w_tile import RailNetBf16wTile
    from hardware.rtl.grid import RailNetGrid

    with pytest.raises(ValueError, match="BF16-weight"):
        RailNetGrid(num_tiles=4, datapath="int8", rail_share=True)
    with pytest.raises(ValueError, match="exact Stage B"):
        RailNetBf16wTile(stage_b="float", external_rails=True)


def _bridge(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(num_tiles=4, rails=16, datapath="bf16w", lanes=4, codebook_banks=1)
    return RtlSimBridge(**(base | kw))


@pytest.mark.parametrize("weight_stream", [False, True])
def test_host_passes_with_shared_rails(weight_stream):
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(71 + weight_stream)
    bridge = _bridge(codebook_depth=8, route_depth=16, weight_stream=weight_stream, rail_share=True)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["rail_share"]
        for _ in range(2):  # a second layer rewrites the rails
            ct = bf16_tensor(rng, 7, 40)
            x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
    finally:
        bridge.close()


@pytest.mark.parametrize("overlap", [False, True])
def test_the_resident_card_with_shared_rails_codebooks_and_coded_stream(overlap):
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(73 + overlap)
    a = bf16_tensor(rng, 10, 96, rails=256, routes=50, max_terms=3)
    a.route_ids = np.minimum(rng.geometric(0.1, a.route_ids.shape) - 1, 49)
    b = bf16_tensor(rng, 6, 64, rails=256, routes=30, max_terms=3)
    bridge = _bridge(
        rails=256,
        lanes=3,
        codebook_depth=64,
        codebook_share=2,
        rail_share=True,
        route_code_short=4,
        resident_words=2048,
        x_depth=128,
        prog_words=1024,
        overlap=overlap,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(a)
        drv.load_resident(b)
        for ct in (a, b, a):  # the engine rewrites the shared rails for every layer
            x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-6, 3, ct.in_features)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()
