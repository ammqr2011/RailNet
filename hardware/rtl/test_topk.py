"""hardware/rtl/topk.py: the card's top-k unit keeps what card_topk says it keeps."""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.topk import TopK
from railnet.runtime.card_lm_head import card_topk


def _run(rows: list[np.ndarray], k: int):
    dut = TopK(k=k, id_w=12)
    got = []

    async def tb(ctx):
        for z in rows:
            ctx.set(dut.clear, 1)
            await ctx.tick()
            ctx.set(dut.clear, 0)
            for i, b in enumerate(z.astype(np.float32).view(np.uint32)):
                ctx.set(dut.value, int(b))
                ctx.set(dut.id, i)
                ctx.set(dut.valid, 1)
                await ctx.tick()
            ctx.set(dut.valid, 0)
            await ctx.tick()
            filled = ctx.get(dut.filled)
            n = bin(filled).count("1")
            assert filled == (1 << n) - 1  # filled from the front
            vals, ids = ctx.get(dut.vals), ctx.get(dut.ids)
            got.append(
                (
                    [(ids >> (12 * j)) & 0xFFF for j in range(n)],
                    np.array([(vals >> (32 * j)) & 0xFFFFFFFF for j in range(n)], np.uint32),
                )
            )

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return got


@pytest.mark.parametrize("k", [1, 4, 16])
def test_topk_unit_is_card_topk(k):
    rng = np.random.default_rng(k)
    rows = [
        rng.standard_normal(300).astype(np.float32),
        np.round(rng.standard_normal(200) * 4).astype(np.float32),  # many ties
        np.array([0.0, -0.0, -1.0, 0.0, -0.0, -3e38, 3e38, 1e-45, -1e-45], np.float32),
        -np.abs(rng.standard_normal(50)).astype(np.float32),  # all negative
        rng.standard_normal(3).astype(np.float32),  # fewer than k
    ]
    for z, (ids, bits) in zip(rows, _run(rows, k), strict=True):
        want_ids, want_vals = card_topk(z.astype(np.float64), k)
        assert ids == want_ids.tolist()
        np.testing.assert_array_equal(bits, want_vals.astype(np.float32).view(np.uint32))


@pytest.mark.parametrize("k,lanes", [(1, 2), (4, 8), (8, 4)])
def test_topk_lanes_merge_to_card_topk(k, lanes):
    """TopKLanes: W rows a beat (the last beat short), each lane a TopK of its own, then the
    merge -- the same k entries as card_topk, ties to the earlier row across lanes too."""
    from hardware.rtl.topk import TopKLanes

    rng = np.random.default_rng(10 * k + lanes)
    rows = [
        rng.standard_normal(301).astype(np.float32),
        np.round(rng.standard_normal(203) * 3).astype(np.float32),  # ties across lanes
        np.array([0.0, -0.0, -1.0, 0.0, -0.0, -3e38, 3e38, 1e-45, -1e-45], np.float32),
        rng.standard_normal(3).astype(np.float32),  # fewer than k, one short beat
    ]
    dut = TopKLanes(k=k, id_w=12, lanes=lanes)
    got = []

    async def tb(ctx):
        for z in rows:
            ctx.set(dut.clear, 1)
            await ctx.tick()
            ctx.set(dut.clear, 0)
            bits = z.astype(np.float32).view(np.uint32)
            for r0 in range(0, z.size, lanes):
                chunk = bits[r0 : r0 + lanes]
                ctx.set(dut.value, sum(int(b) << (32 * i) for i, b in enumerate(chunk)))
                ctx.set(dut.id, r0)
                ctx.set(dut.keep, (1 << chunk.size) - 1)
                ctx.set(dut.valid, 1)
                await ctx.tick()
            ctx.set(dut.valid, 0)
            ctx.set(dut.merge, 1)
            await ctx.tick()
            ctx.set(dut.merge, 0)
            while not ctx.get(dut.merged):
                await ctx.tick()
            filled = ctx.get(dut.filled)
            n = bin(filled).count("1")
            assert filled == (1 << n) - 1
            vals, ids = ctx.get(dut.vals), ctx.get(dut.ids)
            got.append(
                (
                    [(ids >> (12 * j)) & 0xFFF for j in range(n)],
                    np.array([(vals >> (32 * j)) & 0xFFFFFFFF for j in range(n)], np.uint32),
                )
            )

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for z, (ids, bits) in zip(rows, got, strict=True):
        want_ids, want_vals = card_topk(z.astype(np.float64), k)
        assert ids == want_ids.tolist()
        np.testing.assert_array_equal(bits, want_vals.astype(np.float32).view(np.uint32))
