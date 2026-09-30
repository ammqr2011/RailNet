"""Two tiles, one codebook: RailNetGrid(codebook_share=2).

Tiles 2p and 2p+1 read one codebook memory through the two ports of a true dual-port
block RAM (hardware/rtl/bf16w_tile.py: RouteDecoderPair), which halves the exact card's
largest memory -- a whole layer's route set, 8,192 entries, 15 of a tile's ~23 block RAMs
at 256 rails. The driver builds each pass's codebook per pair instead of per tile (the
union of both rows' routes in the chunk) and addresses both rows into it.

Every result must equal the golden model: the route-table and weight-stream host paths
with codebooks small enough to force several chunks, and the resident card at the default
256 rails / 3 lanes with and without overlapped passes. A driver that programs one
codebook per tile on a sharing card gets wrong results -- the grouping is load-bearing.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")


def _bridge(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(
        num_tiles=4,
        rails=16,
        datapath="bf16w",
        lanes=4,
        codebook_banks=1,
        codebook_share=2,
    )
    return RtlSimBridge(**(base | kw))


@pytest.mark.parametrize("weight_stream", [False, True])
def test_host_passes_with_a_codebook_per_pair(weight_stream):
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(21 + weight_stream)
    bridge = _bridge(codebook_depth=8, route_depth=16, weight_stream=weight_stream)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        for _ in range(2):
            ct = bf16_tensor(rng, 7, 40)  # two output groups, the last of three rows
            x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x))
            info = drv.last_dispatch
            assert info["passes"] > info["output_groups"], "expected several chunks"
    finally:
        bridge.close()


def test_a_driver_that_ignores_the_sharing_is_wrong(monkeypatch):
    """The same card, but the driver told it has one codebook per tile. The card's capability
    registers say otherwise, so the driver refuses; on a card without them it would write one
    codebook per tile, and the second tile of a pair would overwrite the first's."""
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(23)
    bridge = _bridge(codebook_depth=8, route_depth=16)
    monkeypatch.setitem(bridge.hw_caps, "codebook_share", 1)
    try:
        ct = bf16_tensor(rng, 4, 40)
        x = rng.standard_normal(40) * 2.0 ** rng.integers(-8, 4, 40)
        with pytest.raises(ValueError, match="codebook_share=1 but the card reports 2"):
            RailNetPCIeDriver(bridge=bridge).dispatch_linear(x, ct)
        blind = RailNetPCIeDriver(bridge=bridge)
        monkeypatch.setattr(blind, "_read_card_caps", lambda: {})  # a card without them
        assert not np.array_equal(blind.dispatch_linear(x, ct), golden(ct, x))
    finally:
        bridge.close()


@pytest.mark.parametrize("overlap", [False, True])
def test_the_resident_card_with_shared_codebooks_at_the_default_rails(overlap):
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(31 + overlap)
    ct = bf16_tensor(rng, 10, 160, rails=256, routes=60, max_terms=3)
    bridge = _bridge(
        rails=256,
        lanes=3,
        codebook_depth=64,
        resident_words=1024,
        x_depth=160,
        prog_words=512,
        overlap=overlap,
    )
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        drv.load_resident(ct)
        for _ in range(2):
            x = rng.standard_normal(160) * 2.0 ** rng.integers(-6, 3, 160)
            np.testing.assert_array_equal(drv.dispatch_linear(x, ct), golden(ct, x, lanes=3))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()


def test_sharing_needs_a_single_codebook_bank_and_pairs_of_tiles():
    from hardware.rtl.grid import RailNetGrid

    with pytest.raises(ValueError, match="codebook_banks=1"):
        RailNetGrid(num_tiles=4, datapath="bf16w", lanes=3, codebook_banks=2, codebook_share=2)
    with pytest.raises(ValueError, match="even tile count"):
        RailNetGrid(num_tiles=3, datapath="bf16w", lanes=3, codebook_banks=1, codebook_share=2)
    with pytest.raises(ValueError, match="BF16-weight"):
        RailNetGrid(num_tiles=4, datapath="int8", codebook_share=2)
