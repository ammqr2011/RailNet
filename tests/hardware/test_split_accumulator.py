"""Split Stage A accumulators in the RTL lane (StageALaneBatched split_low).

Each rail's sum is kept as its low ``split_low`` bits, read and written every term, and
its high bits, read, stepped and written only when the low add carries or borrows, a
stage later. g_data must still return every rail's whole two's-complement sum. These
tests drive a lane directly with narrow widths (8-bit activations, 8 low bits, 14-bit
sums: a carry on most terms) and four rails (the same rail term after term: the high
part's forwarding), and read every rail back through Stage B's port, for one and two
tokens a term, with and without the registered write, on one bank and on two banks with
Stage B reading one while Stage A fills the other.
"""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.bf16w_tile import StageALaneBatched

RAILS, ACT_W, ACC_W, LOW = 4, 8, 14, 8


def _wrap(v: int, w: int) -> int:
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def _terms(rng, n: int, batch: int):
    out = []
    for _ in range(n):
        xs = [int(v) for v in rng.integers(-(1 << (ACT_W - 1)), 1 << (ACT_W - 1), batch)]
        xs[0] = int(rng.choice([xs[0], -(1 << (ACT_W - 1)), (1 << (ACT_W - 1)) - 1]))
        out.append((int(rng.integers(0, RAILS)), int(rng.integers(0, 2)), xs, rng.random() < 0.85))
    return out


def _golden(terms, batch):
    g = [[0] * batch for _ in range(RAILS)]
    for rail, sign, xs, valid in terms:
        if valid:
            for b in range(batch):
                g[rail][b] += -xs[b] if sign else xs[b]
    return [[_wrap(v, ACC_W) for v in row] for row in g]


def _pack(xs) -> int:
    return sum((x & ((1 << ACT_W) - 1)) << (ACT_W * b) for b, x in enumerate(xs))


def _unpack(v: int, batch: int):
    return [_wrap(v >> (ACC_W * b), ACC_W) for b in range(batch)]


async def _feed(ctx, dut, terms, batch):
    for rail, sign, xs, valid in terms:
        ctx.set(dut.rail, rail)
        ctx.set(dut.sign, sign)
        ctx.set(dut.x, _pack(xs))
        ctx.set(dut.valid, int(valid))
        await ctx.tick()
    ctx.set(dut.valid, 0)


async def _read_all(ctx, dut, batch, clear: bool):
    got = []
    for r in range(RAILS):
        ctx.set(dut.g_addr, r)
        ctx.set(dut.clear, int(clear))
        await ctx.tick()
        got.append(_unpack(ctx.get(dut.g_data), batch))
    ctx.set(dut.clear, 0)
    return got


@pytest.mark.parametrize("split", [0, LOW])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("write_reg", [False, True])
def test_one_bank_passes(split, batch, write_reg):
    rng = np.random.default_rng(7 + batch + 2 * write_reg)
    dut = StageALaneBatched(RAILS, ACT_W, ACC_W, batch, write_reg=write_reg, split_low=split)
    passes = [_terms(rng, 150, batch) for _ in range(3)]
    results = []

    async def tb(ctx):
        ctx.set(dut.flush, 1)
        await ctx.tick()
        ctx.set(dut.flush, 0)
        for _ in range(RAILS + 2):
            await ctx.tick()
        for p, terms in enumerate(passes):
            await _feed(ctx, dut, terms, batch)
            for _ in range(4):  # the drain: the high write is a stage after the low one
                await ctx.tick()
            # read and clear (as Stage B does), so the next pass starts from zero
            results.append(await _read_all(ctx, dut, batch, clear=True))
            del p

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    for terms, got in zip(passes, results, strict=True):
        assert got == _golden(terms, batch)


@pytest.mark.parametrize("split", [0, LOW])
def test_two_banks_stage_b_beside_stage_a(split):
    """Bank 0 filled; then Stage A fills bank 1 while Stage B reads and clears bank 0."""
    rng = np.random.default_rng(31)
    batch = 2
    dut = StageALaneBatched(RAILS, ACT_W, ACC_W, batch, banks=2, split_low=split)
    p0, p1 = _terms(rng, 120, batch), _terms(rng, 120, batch)
    got = {}

    async def tb(ctx):
        for a in (0, 1):  # flush both banks
            ctx.set(dut.a_bank, a)
            ctx.set(dut.b_bank, 1 - a)
            ctx.set(dut.flush, 1)
            await ctx.tick()
            ctx.set(dut.flush, 0)
            for _ in range(RAILS + 2):
                await ctx.tick()
        ctx.set(dut.a_bank, 0)
        ctx.set(dut.b_bank, 1)
        await _feed(ctx, dut, p0, batch)
        for _ in range(4):
            await ctx.tick()
        # swap: Stage A on bank 1, Stage B reading bank 0 at the same time
        ctx.set(dut.a_bank, 1)
        ctx.set(dut.b_bank, 0)
        read0 = []
        for i, (rail, sign, xs, valid) in enumerate(p1):
            ctx.set(dut.rail, rail)
            ctx.set(dut.sign, sign)
            ctx.set(dut.x, _pack(xs))
            ctx.set(dut.valid, int(valid))
            if i < RAILS:
                ctx.set(dut.g_addr, i)
                ctx.set(dut.clear, 1)
            else:
                ctx.set(dut.clear, 0)
            await ctx.tick()
            if i < RAILS:  # the registered read of rail i
                read0.append(_unpack(ctx.get(dut.g_data), batch))
        ctx.set(dut.valid, 0)
        ctx.set(dut.clear, 0)
        got["bank0"] = read0
        for _ in range(4):
            await ctx.tick()
        ctx.set(dut.a_bank, 0)
        ctx.set(dut.b_bank, 1)
        got["bank1"] = await _read_all(ctx, dut, batch, clear=False)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert got["bank0"] == _golden(p0, batch)
    assert got["bank1"] == _golden(p1, batch)


def test_split_parameters_are_checked():
    for kw in ({"split_low": 6}, {"split_low": ACC_W}, {"split_low": LOW, "rate": 2}):
        with pytest.raises(ValueError):
            StageALaneBatched(RAILS, ACT_W, ACC_W, 1, **kw)
