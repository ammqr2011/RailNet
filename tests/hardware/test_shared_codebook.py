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


def test_sharing_needs_pairs_of_bf16w_tiles():
    from hardware.rtl.grid import RailNetGrid

    with pytest.raises(ValueError, match="even tile count"):
        RailNetGrid(num_tiles=3, datapath="bf16w", lanes=3, codebook_banks=1, codebook_share=2)
    with pytest.raises(ValueError, match="BF16-weight"):
        RailNetGrid(num_tiles=4, datapath="int8", codebook_share=2)


@pytest.mark.parametrize("prog_entries", [1, 4])
def test_a_shared_codebook_pair_of_banks_loads_one_while_the_tiles_read_the_other(prog_entries):
    """RouteDecoderPair(banks=2): every cycle both tiles read the active bank's codebook --
    the entries written there before -- while the other bank takes a whole new codebook
    through its own port A; swapping the banks then reads the new one."""
    from amaranth.sim import Simulator

    from hardware.rtl.bf16w_tile import RouteDecoderPair

    rails, depth, lanes = 16, 32, 3
    dut = RouteDecoderPair(rails, depth, lanes, prog_entries=prog_entries, banks=2)
    tw = dut.term_w
    rng = np.random.default_rng(5)
    books = rng.integers(0, 1 << (tw * lanes), (2, depth))
    got = []

    async def tb(ctx):
        def write(bank, book):
            return [(bank, w, book[w * prog_entries : (w + 1) * prog_entries])
                    for w in range(depth // prog_entries)]  # fmt: skip

        async def load(bank, book):
            for b, w, vals in write(bank, book):
                ctx.set(dut.prog_en, 1)
                ctx.set(dut.prog_bank, b)
                ctx.set(dut.prog_addr, w)
                ctx.set(dut.prog_data, sum(int(v) << (tw * lanes * j) for j, v in enumerate(vals)))
                await ctx.tick()
            ctx.set(dut.prog_en, 0)

        await load(0, books[0])  # bank 0 while nothing reads
        ctx.set(dut.active_bank, 0)
        # bank 1 loads while both tiles read bank 0, a route a cycle each
        reads = []
        for b, w, vals in write(1, books[1]):
            ctx.set(dut.prog_en, 1)
            ctx.set(dut.prog_bank, b)
            ctx.set(dut.prog_addr, w)
            ctx.set(dut.prog_data, sum(int(v) << (tw * lanes * j) for j, v in enumerate(vals)))
            ra, rb = int(rng.integers(depth)), int(rng.integers(depth))
            ctx.set(dut.route_id_a, ra)
            ctx.set(dut.route_id_b, rb)
            ctx.set(dut.valid_in_a, 1)
            ctx.set(dut.valid_in_b, 1)
            reads.append((0, ra, rb))
            await ctx.tick()  # the read's terms, from the registered port
            got.append(_terms(ctx, dut, lanes))
        ctx.set(dut.prog_en, 0)
        ctx.set(dut.active_bank, 1)  # swapped: the new codebook
        for _ in range(8):
            ra, rb = int(rng.integers(depth)), int(rng.integers(depth))
            ctx.set(dut.route_id_a, ra)
            ctx.set(dut.route_id_b, rb)
            reads.append((1, ra, rb))
            await ctx.tick()
            got.append(_terms(ctx, dut, lanes))
        got.insert(0, reads)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    reads, outs = got[0], got[1:]
    assert len(outs) == len(reads)
    for (bank, ra, rb), (a, b) in zip(reads, outs, strict=True):
        assert a == _unpack(books[bank][ra], tw, lanes, dut.ridx_w)
        assert b == _unpack(books[bank][rb], tw, lanes, dut.ridx_w)


def _terms(ctx, dut, lanes):
    return tuple(
        tuple(
            (ctx.get(getattr(dut, f"{s}_t{k}_rail")), ctx.get(getattr(dut, f"{s}_t{k}_sign")),
             ctx.get(getattr(dut, f"{s}_t{k}_valid")))
            for k in range(lanes)
        )
        for s in "ab"
    )  # fmt: skip


def _unpack(word, tw, lanes, ridx_w):
    word = int(word)
    out = []
    for k in range(lanes):
        t = (word >> (tw * k)) & ((1 << tw) - 1)
        out.append((t & ((1 << ridx_w) - 1), (t >> (tw - 2)) & 1, (t >> (tw - 1)) & 1))
    return tuple(out)
