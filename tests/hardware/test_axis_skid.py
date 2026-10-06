"""hardware/rtl/cdc.py: AxisSkid, the register slice between the activation crossing and the
core: every beat through once, in order, whatever the two sides' valid and ready do, and one
beat a cycle when neither stalls; its input ready is a register."""

from __future__ import annotations

import random

import pytest

pytest.importorskip("amaranth")

from amaranth.sim import Simulator  # noqa: E402

from hardware.rtl.cdc import AxisSkid  # noqa: E402


def _run(beats, p_valid, p_ready, seed, cycles):
    dut = AxisSkid(16)
    rng = random.Random(seed)
    got, sent = [], []

    async def bench(ctx):
        i = 0
        for _ in range(cycles):
            offer = i < len(beats) and rng.random() < p_valid
            ctx.set(dut.i_valid, offer)
            if offer:
                ctx.set(dut.i_data, beats[i])
                ctx.set(dut.i_last, int(i == len(beats) - 1))
            ctx.set(dut.o_ready, rng.random() < p_ready)
            # sample the handshakes this cycle, then clock
            if ctx.get(dut.o_valid) and ctx.get(dut.o_ready):
                got.append((ctx.get(dut.o_data), ctx.get(dut.o_last)))
            if offer and ctx.get(dut.i_ready):
                sent.append(beats[i])
                i += 1
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-8)
    sim.add_testbench(bench)
    sim.run()
    return got, sent


@pytest.mark.parametrize("p_valid,p_ready", [(1.0, 1.0), (0.7, 0.4), (0.3, 0.9), (0.9, 0.2)])
def test_every_beat_once_in_order(p_valid, p_ready):
    beats = list(range(1, 201))
    got, sent = _run(beats, p_valid, p_ready, seed=int(100 * p_valid + p_ready * 7), cycles=3000)
    assert sent == beats
    assert [d for d, _ in got] == beats
    assert [last for _, last in got] == [0] * 199 + [1]


def test_one_beat_a_cycle_when_nothing_stalls():
    beats = list(range(1, 101))
    got, _ = _run(beats, 1.0, 1.0, seed=0, cycles=102)  # one cycle in, then one out a cycle
    assert [d for d, _ in got] == beats
