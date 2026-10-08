"""Wide programming: the card writes several codebook entries (or rails) a cycle.

``prog_entries = w`` (hardware/rtl/grid.py, resident.py): the codebooks and the shared rail
memory are w memories interleaved by the entry's low bits, the programming engine writes
w entries a cycle from program words the driver packs w to a word, and an in-band (AXI-Lite)
write still writes one entry, its slot masked. A layer's codebook loads w times faster --
at thousands of tiles that load is most of a token (docs/MAIN_DESIGN.md). Every result
must still be the golden model's; the layer's programming must take fewer cycles.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.runtime.pcie import RailNetPCIeDriver, _pack_entries
from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden


def _bridge(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(
        num_tiles=4,
        rails=256,
        datapath="bf16w",
        lanes=3,
        codebook_banks=1,
        codebook_depth=64,
        codebook_share=2,
        rail_share=True,
    )
    return RtlSimBridge(**(base | kw))


def test_entries_pack_low_slot_first_and_pad_the_last_word():
    assert _pack_entries([1, 2, 3], 2, 8) == [0x0201, 0x03]
    assert _pack_entries([0x1FF], 1, 8) == [0xFF]  # a slot keeps its own bits only


@pytest.mark.parametrize(
    "per,prog_port,route_w", [(2, "onchip", 16), (4, "onchip", 16), (2, "external", 16)]
)
def test_resident_card_programmed_wide_equals_the_golden_model(per, prog_port, route_w):
    """Two layers resident, run a, b, a: the engine rewrites the codebook and the 256 shared
    rails for every layer, ``per`` entries a cycle (program words from on-chip memory or,
    external, from card memory through the weight port) -- every output exact."""
    rng = np.random.default_rng(90 + per + (prog_port == "external"))
    a = bf16_tensor(rng, 10, 48, rails=256, routes=50, max_terms=3)
    b = bf16_tensor(rng, 6, 40, rails=256, routes=37, max_terms=3)  # an odd count: padding
    bridge = _bridge(
        prog_entries=per,
        resident_words=2048,
        x_depth=128,
        prog_words=512,
        prog_port=prog_port,
        route_w=route_w,
        weight_port="external" if prog_port == "external" else "onchip",
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["prog_entries"] == per
        drv.load_resident(a)
        drv.load_resident(b)
        for ct in (a, b, a):
            x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-6, 3, ct.in_features)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()


def test_wide_programming_takes_fewer_cycles():
    """The same layer (256 rails + 50 codebook entries) dispatched on a card that programs
    one entry a cycle and on one that programs four: the wide card's dispatch is shorter by
    about the 230 cycles the engine saves (306 entries in 77 words instead of 306)."""
    rng = np.random.default_rng(97)
    ct = bf16_tensor(rng, 8, 32, rails=256, routes=50, max_terms=3)
    x = rng.standard_normal(32) * 2.0 ** rng.integers(-6, 3, 32)
    cycles = {}
    for per in (1, 4):
        bridge = _bridge(prog_entries=per, resident_words=1024, x_depth=64, prog_words=512)
        try:
            drv = RailNetPCIeDriver(bridge=bridge)
            drv.load_resident(ct)
            c0 = bridge.cycles
            y = drv.dispatch_linear(x, ct)
            cycles[per] = bridge.cycles - c0
            np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
        finally:
            bridge.close()
    saved = cycles[1] - cycles[4]
    assert 200 <= saved <= 260, cycles


@pytest.mark.parametrize("weight_stream", [False, True])
def test_in_band_programming_of_a_wide_card_writes_one_entry(weight_stream):
    """Without the engine the driver programs over AXI-Lite, one entry a write: the top turns
    each into its word and a one-slot mask, so the other entries of the word are kept."""
    rng = np.random.default_rng(99 + weight_stream)
    bridge = _bridge(
        rails=16,
        lanes=4,
        codebook_depth=8,
        route_depth=16,
        prog_entries=4,
        weight_stream=weight_stream,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        for _ in range(2):
            ct = bf16_tensor(rng, 7, 40)
            x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
    finally:
        bridge.close()


def test_wide_programming_needs_shared_rails_and_bf16w_tiles():
    from hardware.rtl.grid import RailNetGrid

    with pytest.raises(ValueError, match="shared rails"):
        RailNetGrid(num_tiles=4, datapath="bf16w", rails=16, prog_entries=2)
    with pytest.raises(ValueError, match="power of two"):
        RailNetGrid(num_tiles=4, datapath="bf16w", rails=16, rail_share=True, prog_entries=3)
