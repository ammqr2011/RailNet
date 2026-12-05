"""K-split: a long row summed in parts by several tiles, rounded once.

A tile's exact Stage B sums its rails' integer sums into one wide integer and rounds that to
float32 -- the row's only rounding. A row too long for one pass is cut into input parts,
each summed by a tile (``RailNetBf16wTile(partial=True)``: ``y_wide``, the exact integer
before its rounding); every part is on the layer's one scale (the same rails and rail base,
the same activation scale), so the parts' integers add exactly, and ``KSplitMerge`` rounds
their sum once. The float32 must be the bits one tile summing every input gives
(``exact_tile_row``) -- for 2, 3 and 4 parts, parts that cancel to zero, and a batch of
tokens -- and the parts' tiles each take a fraction of the inputs' cycles.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("amaranth")

from amaranth.sim import Simulator  # noqa: E402

from hardware.rtl.bf16w_tile import KSplitMerge, RailNetBf16wTile, stage_b_wide_w  # noqa: E402
from railnet.runtime.bf16_tile_model import (  # noqa: E402
    exact_tile_row,
    f32_to_bf16_bits,
    int_to_f32_bits,
    rail_exp_base,
)


def _word(terms, tw=9):
    w = 0
    for k, (rail, sign) in enumerate(terms):
        w |= (rail | (1 << (tw - 2) if sign < 0 else rail) | 1 << (tw - 1)) << (tw * k)
    return w


def _case(rng, n_in, rails_cnt=16, n_routes=24, lanes=3):
    rails = (rng.choice([-1, 1], rails_cnt) * rng.uniform(1, 2, rails_cnt)
             * 2.0 ** rng.integers(-20, 0, rails_cnt)).astype(np.float32)  # fmt: skip
    rails_bf16 = f32_to_bf16_bits(rails)
    codebook = []
    for _ in range(n_routes):
        picked = rng.choice(rails_cnt, int(rng.integers(1, lanes + 1)), replace=False)
        codebook.append(_word([(int(r), int(rng.choice([-1, 1]))) for r in picked]))
    return rails_bf16, codebook


def _partial_sums(rails_bf16, codebook, parts, batch=1):
    """Each part (x as batch x n, route ids) through one partial tile: its y_wide per token
    (signed) and the cycles from its first input to done."""
    rails_cnt = len(rails_bf16)
    dut = RailNetBf16wTile(rails=rails_cnt, codebook_depth=max(2, len(codebook)),
                           stage_b="exact", lanes=3, batch=batch, partial=True)  # fmt: skip
    W = dut.wide_w  # noqa: N806
    out, cycles = [], []

    async def tb(ctx):
        ctx.set(dut.rail_exp_base, rail_exp_base(rails_bf16))
        for r, bits in enumerate(rails_bf16):
            ctx.set(dut.prog_rail_en, 1)
            ctx.set(dut.prog_rail_addr, r)
            ctx.set(dut.prog_rail_data, int(bits))
            await ctx.tick()
        ctx.set(dut.prog_rail_en, 0)
        for addr, word in enumerate(codebook):
            ctx.set(dut.prog_cb_en, 1)
            ctx.set(dut.prog_cb_addr, addr)
            ctx.set(dut.prog_cb_data, int(word))
            await ctx.tick()
        ctx.set(dut.prog_cb_en, 0)
        mask = (1 << 32) - 1
        for x, route_ids in parts:
            ctx.set(dut.flush, 1)
            await ctx.tick()
            ctx.set(dut.flush, 0)
            for _ in range(rails_cnt + 2):
                await ctx.tick()
            n = 0
            for i, rid in enumerate(route_ids):
                ctx.set(dut.x, sum((int(x[b, i]) & mask) << (32 * b) for b in range(batch)))
                ctx.set(dut.route_id, int(rid))
                ctx.set(dut.valid_in, 1)
                await ctx.tick()
                n += 1
            ctx.set(dut.valid_in, 0)
            for _ in range(3):
                await ctx.tick()
                n += 1
            ctx.set(dut.start_reduction, 1)
            await ctx.tick()
            ctx.set(dut.start_reduction, 0)
            while not ctx.get(dut.done):
                await ctx.tick()
                n += 1
            raw = ctx.get(dut.y_wide)
            vals = []
            for b in range(batch):
                v = raw >> (W * b) & ((1 << W) - 1)
                vals.append(v - (1 << W) if v >> (W - 1) else v)
            out.append(vals)
            cycles.append(n)
            while ctx.get(dut.busy):
                await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return out, cycles, W


def _merge(wide_w, sums, batch=1):
    """KSplitMerge over the parts' sums (a list a part of per-token integers)."""
    dut = KSplitMerge(wide_w, len(sums), batch=batch)
    got = []

    async def tb(ctx):
        mask = (1 << wide_w) - 1
        for k, vals in enumerate(sums):
            ctx.set(
                getattr(dut, f"p{k}"), sum((v & mask) << (wide_w * b) for b, v in enumerate(vals))
            )
        ctx.set(dut.valid_in, 1)
        await ctx.tick()
        ctx.set(dut.valid_in, 0)
        for _ in range(40):
            if ctx.get(dut.valid_out):
                f = ctx.get(dut.f)
                got.extend(f >> (32 * b) & 0xFFFFFFFF for b in range(batch))
                return
            await ctx.tick()
        raise AssertionError("KSplitMerge never answered")

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return got


@pytest.mark.parametrize("parts,seed", [(2, 1), (3, 2), (4, 3)])
def test_a_row_summed_in_parts_and_rounded_once_is_one_tiles_bits(parts, seed):
    """A 96-input row cut into ``parts`` contiguous parts: each part's tile's exact sum,
    added and rounded once (in Python and by KSplitMerge), is the float32 one tile summing
    the whole row gives; the parts' tiles each run about 1/parts of the inputs."""
    rng = np.random.default_rng(seed)
    n_in = 96
    rails_bf16, codebook = _case(rng, n_in)
    top = 2**31
    rows = []
    for _ in range(3):
        x = rng.integers(-top + 1, top, n_in)
        rows.append((x, rng.integers(0, len(codebook), n_in)))
    bounds = np.linspace(0, n_in, parts + 1).astype(int)
    for x, route_ids in rows:
        want = int(exact_tile_row(x, route_ids, codebook, rails_bf16))
        part_in = [(x[None, a:b], route_ids[a:b]) for a, b in zip(bounds, bounds[1:])]
        sums, cycles, wide_w = _partial_sums(rails_bf16, codebook, part_in)
        assert wide_w == stage_b_wide_w(rails=len(rails_bf16))
        total = sum(s[0] for s in sums)
        assert int(int_to_f32_bits(total)) == want
        assert _merge(wide_w, sums) == [want]
        whole, whole_cycles, _ = _partial_sums(rails_bf16, codebook, [(x[None], route_ids)])
        assert whole[0][0] == total  # the parts' integers add to the whole row's
        assert max(cycles) < whole_cycles[0] - n_in * (1 - 1 / parts) + 4


def test_parts_that_cancel_round_to_plus_zero_and_ties_to_even():
    """Two parts whose sums cancel exactly (the second part's activations the first's
    negated over the same routes): +0.0, as the whole row's exact zero; and parts whose sum
    sits halfway between two float32s round to the even one, as the whole row does."""
    rng = np.random.default_rng(9)
    rails_bf16, codebook = _case(rng, 64)
    x = rng.integers(-(2**31) + 1, 2**31, 32)
    rids = rng.integers(0, len(codebook), 32)
    xs, rs = np.concatenate([x, -x]), np.concatenate([rids, rids])
    sums, _, wide_w = _partial_sums(rails_bf16, codebook, [(xs[None, :32], rs[:32]),
                                                           (xs[None, 32:], rs[32:])])  # fmt: skip
    assert sums[0][0] == -sums[1][0] != 0
    assert _merge(wide_w, sums) == [int(exact_tile_row(xs, rs, codebook, rails_bf16))] == [0]
    # ties: float32's step at 2^25 is 4, so 2^25 + 2 lies halfway to 2^25 + 4 and rounds to
    # the even 2^25, and 2^25 + 6 halfway to 2^25 + 8, the even one; -(2^25 + 6) likewise
    for total, want in (
        (2**25 + 2, 2.0**25),
        (2**25 + 6, 2.0**25 + 8),
        (-(2**25 + 6), -(2.0**25 + 8)),
    ):
        got = _merge(wide_w, [[total - 7], [7]])
        assert got == [int(np.array([want], np.float32).view(np.uint32)[0])], hex(got[0])
        assert got == [int(int_to_f32_bits(total))]


def test_a_batch_of_tokens_merges_token_by_token():
    """Two tokens a beat (batch = 2): each token's parts add to its own whole-row sum and
    round to its own float32."""
    rng = np.random.default_rng(5)
    n_in, parts = 48, 3
    rails_bf16, codebook = _case(rng, n_in)
    x = rng.integers(-(2**31) + 1, 2**31, (2, n_in))
    rids = rng.integers(0, len(codebook), n_in)
    bounds = np.linspace(0, n_in, parts + 1).astype(int)
    sums, _, wide_w = _partial_sums(
        rails_bf16, codebook, [(x[:, a:b], rids[a:b]) for a, b in zip(bounds, bounds[1:])], batch=2
    )
    want = [int(exact_tile_row(x[b], rids, codebook, rails_bf16)) for b in range(2)]
    assert _merge(wide_w, sums, batch=2) == want


@pytest.mark.parametrize("split,out_f,in_f,seed", [(2, 6, 40, 21), (4, 3, 63, 22), (2, 2, 96, 23)])
def test_a_k_split_card_gives_the_golden_models_bits_in_shorter_passes(split, out_f, in_f, seed):
    """A four-tile BF16-weight card with K-split (RailNetTop k_split, the weights streamed
    with the activations): each row summed in ``split`` parts by as many tiles, a beat
    carrying one activation word a part -- every output the golden model's (one tile, the
    whole row, rounded once), input counts the split does not divide included (the last
    part padded); and a layer of few rows takes fewer cycles than on the same card unsplit,
    its pass ``split`` times shorter."""
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(seed)
    ct = bf16_tensor(rng, out_f, in_f, rails=16, routes=24, max_terms=3)
    x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-8, 4, in_f)
    cycles = {}
    for s in (1, split):
        bridge = RtlSimBridge(num_tiles=4, rails=16, codebook_depth=32, route_depth=16,
                              datapath="bf16w", lanes=3, weight_stream=True, k_split=s,
                              max_wait_cycles=200_000)  # fmt: skip
        try:
            drv = RailNetPCIeDriver(bridge=bridge)
            assert drv.hw_caps()["k_split"] == s
            c0 = bridge.cycles
            y = drv.dispatch_linear(x, ct)
            cycles[s] = bridge.cycles - c0
            np.testing.assert_array_equal(y, golden(ct, x, lanes=3), err_msg=f"split {s}")
            assert drv.last_dispatch["output_groups"] == -(-out_f // (4 // s))
        finally:
            bridge.close()
    if out_f <= 4 // split:  # one pass either way: the split one is shorter
        assert cycles[split] < cycles[1] - in_f * (1 - 1 / split) // 2, cycles


@pytest.mark.parametrize("split,out_f,in_f,seed", [(2, 5, 40, 31), (4, 2, 70, 32)])
def test_a_k_split_resident_card_gives_the_golden_models_bits(split, out_f, in_f, seed):
    """The resident card (weights in card memory, the host sending activations once) with
    K-split: the driver lays each output group's words out as rows x parts (tile p x rows
    + r: row r's inputs [p L, (p + 1) L)) and sends an input slot's S activations as S
    beats, which the card assembles as it does a batch's tokens; the card's own sequencer
    runs the groups -- every output the golden model's, twice (the activations replayed for
    the later groups)."""
    from hardware.rtl.cosim import RtlSimBridge
    from railnet.runtime.pcie import RailNetPCIeDriver
    from tests.hardware.test_bf16w_card_cosim import bf16_tensor, golden

    rng = np.random.default_rng(seed)
    ct = bf16_tensor(rng, out_f, in_f, rails=16, routes=24, max_terms=3)
    bridge = RtlSimBridge(num_tiles=4, rails=16, codebook_depth=32, datapath="bf16w", lanes=3,
                          resident_words=1024, x_depth=128, prog_words=1024, k_split=split,
                          max_wait_cycles=200_000)  # fmt: skip
    try:
        drv = RailNetPCIeDriver(bridge=bridge)
        assert drv.hw_caps()["k_split"] == split
        handle = drv.load_resident(ct)
        assert handle["in_features"] == -(-in_f // (8 * split)) * 8  # whole rows a part
        for _ in range(2):
            x = rng.standard_normal(in_f) * 2.0 ** rng.integers(-8, 4, in_f)
            y = drv.dispatch_linear(x, ct)
            np.testing.assert_array_equal(y, golden(ct, x, lanes=3))
        assert drv.last_dispatch["output_groups"] == -(-out_f // (4 // split))
    finally:
        bridge.close()
