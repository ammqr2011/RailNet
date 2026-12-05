"""hardware/rtl/noc.py ResultGatherConcentrator: a pass's results out of the tile array.

Wide (W tiles a beat) and batched (B tokens a tile): token by token -- every beat of token 0,
then of token 1, ... -- or, with ``lanes`` = P and ``parallel`` high at the gather's start, P
tokens a beat (lane u token u B / P + t in round t), a stream a layer unit. Inactive tiles'
words are not marked (tkeep), a beat of inactive tiles is skipped, tlast marks the last.
"""

from __future__ import annotations

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.noc import ResultGatherConcentrator


def _gather(n, w, b, lanes, mask, parallel, rng):
    dut = ResultGatherConcentrator(num_tiles=n, batch=b, words=w, lanes=lanes)
    ys = rng.integers(0, 1 << 32, size=(n, b), dtype=np.uint64)
    beats = []

    async def tb(ctx):
        for i in range(n):
            ctx.set(getattr(dut, f"tile_y_{i}"), sum(int(ys[i, t]) << (32 * t) for t in range(b)))
        ctx.set(dut.tile_mask, mask)
        if lanes > 1:
            ctx.set(dut.parallel, parallel)
        ctx.set(dut.start_gather, 1)
        await ctx.tick()
        ctx.set(dut.start_gather, 0)
        for _ in range(400):  # the receiver ready at random
            ctx.set(dut.m_axis_tready, int(rng.random() < 0.7))
            await ctx.tick()

    async def watch(ctx):  # a beat is taken at an edge where valid and ready are both high
        async for _clk, _rst, valid, ready, data, keep, last, *rest in ctx.tick().sample(
            dut.m_axis_tvalid, dut.m_axis_tready, dut.m_axis_tdata, dut.m_axis_tkeep,
            dut.m_axis_tlast, *([dut.m_axis_tuser] if b > 1 else []),
            *([dut.m_axis_tpar] if lanes > 1 else []),
        ):  # fmt: skip
            if valid and ready:
                beats.append((int(data), int(keep), int(last), *[int(x) for x in rest]))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.add_testbench(watch, background=True)
    sim.run()
    return ys, beats


@pytest.mark.parametrize("parallel", [0, 1])
def test_results_leave_token_by_token_or_a_token_a_lane(parallel):
    n, w, b, lanes = 5, 2, 4, 2  # a short last beat (tile 4 alone)
    rng = np.random.default_rng(11 + parallel)
    mask = 0b11011  # tile 2 inactive
    ys, beats = _gather(n, w, b, lanes, mask, parallel, rng)
    groups = [list(range(g * w, min(n, (g + 1) * w))) for g in range(-(-n // w))]
    want = []
    if parallel:
        per = b // lanes
        for t in range(per):
            for tiles in groups:
                keep = sum(((mask >> i) & 1) << k for k, i in enumerate(tiles))
                if not keep:
                    continue
                words = []
                for u in range(lanes):
                    tok = u * per + t
                    words += [int(ys[i, tok]) for i in tiles] + [0] * (w - len(tiles))
                want.append((words, keep, t))
    else:
        for tok in range(b):
            for tiles in groups:
                keep = sum(((mask >> i) & 1) << k for k, i in enumerate(tiles))
                if not keep:
                    continue
                words = [int(ys[i, tok]) for i in tiles] + [0] * (w - len(tiles))
                words += [0] * (w * (lanes - 1))
                want.append((words, keep, tok))
    assert len(beats) == len(want)
    for k, ((data, keep, last, user, par), (words, wkeep, wuser)) in enumerate(
        zip(beats, want, strict=True)
    ):
        got_words = [(data >> (32 * j)) & 0xFFFFFFFF for j in range(w * lanes)]
        for j in range(w * lanes):  # the unmarked words need not be anything
            lane_word = j % w
            if (wkeep >> lane_word) & 1:
                assert got_words[j] == words[j], (k, j)
        assert keep == wkeep and user == wuser and par == parallel
        assert last == int(k == len(want) - 1)


def test_lanes_need_wide_beats_dividing_the_batch():
    with pytest.raises(ValueError, match="lanes"):
        ResultGatherConcentrator(num_tiles=4, batch=4, words=1, lanes=2)
    with pytest.raises(ValueError, match="lanes"):
        ResultGatherConcentrator(num_tiles=4, batch=3, words=2, lanes=2)
