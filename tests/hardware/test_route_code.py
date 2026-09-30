"""The two-level route-id code: RouteCodeDecoder against the golden encoder.

Random codebook addresses (short and long, all-long and all-short beats, the largest
address), packed by hardware/rtl/route_code.py: encode_stream into card-memory words, fed
to the decoder with gaps on the input and stalls on the output: every beat must come back
in order, and no beat may come out before all its bits are in.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from amaranth.sim import Simulator  # noqa: E402

from hardware.rtl.route_code import RouteCodeDecoder, encode_stream, stream_bits  # noqa: E402


def _addresses(rng, n, tiles, route_w, short_w, p_short):
    short = rng.random((n, tiles)) < p_short
    a = np.where(
        short,
        rng.integers(0, 1 << short_w, (n, tiles)),
        rng.integers(1 << short_w, 1 << route_w, (n, tiles)),
    )
    a[0] = (1 << route_w) - 1  # the largest address, all long
    a[1] = 0  # all short
    return a


def _decode(words, n_beats, tiles, route_w, short_w, word_w, rng):
    dut = RouteCodeDecoder(word_w=word_w, tiles=tiles, route_w=route_w, short_w=short_w)
    got = []

    async def tb(ctx):
        wi = 0
        for _ in range(20 * (n_beats + len(words)) + 50):
            ctx.set(dut.in_valid, int(wi < len(words) and rng.random() < 0.8))
            ctx.set(dut.in_data, words[wi] if wi < len(words) else 0)
            ctx.set(dut.out_ready, int(rng.random() < 0.7))
            await ctx.delay(1e-9)
            if ctx.get(dut.out_valid) and ctx.get(dut.out_ready):
                v = ctx.get(dut.out_data)
                got.append([(v >> (route_w * t)) & ((1 << route_w) - 1) for t in range(tiles)])
            if ctx.get(dut.in_valid) and ctx.get(dut.in_ready):
                wi += 1
            await ctx.tick()
            if len(got) == n_beats:
                break

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return got


@pytest.mark.parametrize(
    "tiles,route_w,short_w,word_w,p_short",
    [
        (4, 13, 10, 52, 0.6),
        (4, 13, 10, 52, 0.0),
        (4, 13, 10, 52, 1.0),
        (2, 9, 4, 18, 0.5),
        (12, 13, 10, 156, 0.6),  # the ECP5-85F card's tile count
    ],
)
def test_the_decoder_returns_every_beat(tiles, route_w, short_w, word_w, p_short):
    rng = np.random.default_rng(tiles * 100 + short_w + int(p_short * 10))
    n = 120
    addr = _addresses(rng, n, tiles, route_w, short_w, p_short)
    words = encode_stream(addr, tiles, route_w, short_w, word_w)
    assert len(words) == -(-stream_bits(addr, short_w, route_w) // word_w)
    got = _decode(words, n, tiles, route_w, short_w, word_w, rng)
    assert len(got) == n
    np.testing.assert_array_equal(np.array(got), addr)


def test_the_code_is_shorter_when_short_codes_dominate():
    rng = np.random.default_rng(1)
    addr = _addresses(rng, 1000, 4, 13, 10, 0.6)
    bits = stream_bits(addr, 10, 13)
    assert bits < 4000 * 13  # 60% short: ~11.8 bits per id
    assert bits == 4000 + sum(10 if a < 1024 else 13 for a in addr.reshape(-1))


@pytest.mark.parametrize("tiles,route_w", [(4, 13), (12, 13), (3, 5), (1, 17)])
def test_the_uncoded_packing_puts_tile_t_at_bits_t_times_route_w(tiles, route_w):
    from railnet.runtime.route_code import pack_beats

    rng = np.random.default_rng(tiles + route_w)
    addr = rng.integers(0, 1 << route_w, (37, tiles))
    want = [sum(int(a) << (route_w * t) for t, a in enumerate(beat)) for beat in addr]
    assert pack_beats(addr, tiles, route_w) == want


@pytest.mark.parametrize(
    "tiles,groups,route_w,short_w", [(4, 2, 13, 10), (12, 3, 13, 10), (6, 6, 5, 2)]
)
def test_each_decoder_group_has_its_own_stream_in_lanes(tiles, groups, route_w, short_w):
    """encode_groups: group g's stream is its own tiles' ids coded alone, in lanes of
    word_w / groups bits, lane c of a card word at bits [c * lane_w, ...)."""
    from railnet.runtime.route_code import encode_groups

    rng = np.random.default_rng(tiles * groups)
    addr = _addresses(rng, 77, tiles, route_w, short_w, 0.6)
    word_w = tiles * route_w
    lane_w, gsize = word_w // groups, tiles // groups
    streams = encode_groups(addr, tiles, groups, route_w, short_w, word_w)
    assert len(streams) == groups
    for g, words in enumerate(streams):
        lanes = [(w >> (c * lane_w)) & ((1 << lane_w) - 1) for w in words for c in range(groups)]
        want = encode_stream(addr[:, g * gsize : (g + 1) * gsize], gsize, route_w, short_w, lane_w)
        assert lanes[: len(want)] == want and not any(lanes[len(want) :])
        assert len(words) == -(-len(want) // groups)


def _resident(**kw):
    from hardware.rtl.cosim import RtlSimBridge

    base = dict(
        num_tiles=4,
        rails=16,
        datapath="bf16w",
        lanes=4,
        codebook_depth=64,
        codebook_banks=1,
        resident_words=2048,
        x_depth=128,
        prog_words=512,
    )
    return RtlSimBridge(**(base | kw))


@pytest.mark.parametrize(
    "extra",
    [
        {"route_code_short": 3},
        {
            "route_code_short": 4,
            "rails": 256,
            "lanes": 3,
            "codebook_share": 2,
            "overlap": True,
            "prog_words": 1024,
        },
        # a decoder per pair of tiles, each on its own stream
        {"route_code_short": 3, "route_code_groups": 2},
        # registered route terms in the tiles, overlapped passes (the other drain)
        {
            "route_code_short": 3,
            "route_code_groups": 2,
            "lanes": 3,
            "codebook_share": 2,
            "rail_share": True,
            "overlap": True,
            "term_reg": True,
        },
        # a decoder per tile, the streams through a slow external port with latency: the
        # channels' requests interleave and many are outstanding at once
        {
            "route_code_short": 3,
            "route_code_groups": 4,
            "lanes": 3,
            "codebook_share": 2,
            "route_w": 8,
            "weight_port": "external",
            "prog_port": "external",
            "dram_latency": 7,
            "dram_interval": 2,
        },
    ],
)
def test_the_resident_card_runs_a_coded_weight_stream(extra):
    """The card decodes the coded stream in front of the core: exact, in fewer card-memory
    words than one word per (group, input), every dispatch of the layer and after another
    layer in between."""
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    lanes = extra.get("lanes", 4)
    rails = extra.get("rails", 16)
    rng = np.random.default_rng(41 + rails)
    # skewed route ids, as in real layers: a few routes are most of the weights
    a = bf16_tensor(rng, 10, 96, rails=rails, routes=40, max_terms=lanes)
    a.route_ids = np.minimum(rng.geometric(0.12, a.route_ids.shape) - 1, 39)
    b = bf16_tensor(rng, 6, 64, rails=rails, routes=30, max_terms=lanes)
    bridge = _resident(**extra)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        ha = drv.load_resident(a)
        drv.load_resident(b)
        assert ha["code_short"] == extra["route_code_short"]
        assert len(ha["code_lens"]) == extra.get("route_code_groups", 1)
        assert sum(ha["code_lens"]) == ha["words"]
        groups = -(-a.out_features // 4)
        assert ha["words"] < groups * a.in_features, ha["words"]
        for ct in (a, b, a):
            x = rng.standard_normal(ct.in_features) * 2.0 ** rng.integers(-6, 3, ct.in_features)
            y = drv.dispatch_linear(x, ct)
            np.testing.assert_array_equal(y, golden(ct, x, lanes=lanes))
            assert drv.last_dispatch["sequencer"]
    finally:
        bridge.close()


@pytest.mark.parametrize("groups", [1, 2])
def test_a_host_dispatched_group_after_a_coded_layer_is_uncoded(monkeypatch, groups):
    """The decoder stays on after a coded layer until the next layer's REG_SEQ_SHAPE; a group
    the host starts itself (REG_X_MODE) streams one word per input and must turn it off.
    Without the sequencer the driver loads the layer uncoded and dispatches group by group.
    With a decoder per group of tiles, words a decoder left unread (its stream's last word
    ends in padding lanes) must not reach the next stream."""
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(47)
    a = bf16_tensor(rng, 8, 64, routes=30)
    a.route_ids = np.minimum(rng.geometric(0.15, a.route_ids.shape) - 1, 29)
    b = bf16_tensor(rng, 6, 48, routes=20)
    bridge = _resident(route_code_short=3, route_code_groups=groups)
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.load_resident(a)["code_short"] == 3
        x = rng.standard_normal(64)
        np.testing.assert_array_equal(drv.dispatch_linear(x, a), golden(a, x))
        monkeypatch.setitem(bridge.hw_caps, "layer_sequencer", False)
        assert drv.load_resident(b)["code_short"] == 0
        x = rng.standard_normal(48)
        np.testing.assert_array_equal(drv.dispatch_linear(x, b), golden(b, x))
        assert not drv.last_dispatch.get("sequencer")
    finally:
        bridge.close()
