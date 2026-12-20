"""The checksum units' RTL (hardware/rtl/exact_checksum.py) against the software checker's
arithmetic: sum_j u_j v_j mod p for signed v of 113 bits (exact sums) and 32 bits
(activations), one value a cycle (ExactChecksum) and digit-serial (ExactChecksumSerial), and
the end-to-end check on a layer's exact sums."""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.exact_checksum import ExactChecksum, ExactChecksumSerial
from railnet.verification.checksums import PRIMES


def _run(width, values, us, digit=None, gaps=0):
    """Feed values (with their u) and return the accumulators. digit=None: the one-a-cycle
    unit; else the serial unit with that digit, holding valid until ready (and idling
    ``gaps`` cycles between values, changing v and u meanwhile)."""
    dut = ExactChecksum(v_width=width) if digit is None else ExactChecksumSerial(width, digit=digit)
    got = []

    async def bench(ctx):
        ctx.set(dut.clear, 1)
        await ctx.tick()
        ctx.set(dut.clear, 0)
        for v, u in zip(values, us):
            ctx.set(dut.v, v & ((1 << width) - 1))
            for i in range(len(PRIMES)):
                ctx.set(dut.u[i], u[i])
            ctx.set(dut.valid, 1)
            if digit is not None:
                while not ctx.get(dut.ready):
                    await ctx.tick()
            await ctx.tick()
            if digit is not None:
                ctx.set(dut.valid, 0)
                ctx.set(dut.v, (v * 7919 + 1) & ((1 << width) - 1))  # latched: must not matter
                for i in range(len(PRIMES)):
                    ctx.set(dut.u[i], (u[i] * 3) % PRIMES[i])
                for _ in range(gaps):
                    await ctx.tick()
        ctx.set(dut.valid, 0)
        await ctx.tick()
        if digit is not None:
            while not ctx.get(dut.ready):
                await ctx.tick()
        got.extend(ctx.get(a) for a in dut.acc)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(bench)
    sim.run()
    return got


def _values(width, seed, count=40):
    rng = np.random.default_rng(seed)
    top = 1 << (width - 1)
    edge = [top - 1, -top, -1, 0, 1, PRIMES[0], -PRIMES[1], PRIMES[0] * PRIMES[1]]
    vals = [v for v in edge if -top <= v < top]
    vals += [
        int(rng.integers(-(2**62), 2**62)) * int(rng.integers(1, 2**40)) % (2 * top) - top
        for _ in range(count)
    ]
    us = [[int(rng.integers(1, p)) for p in PRIMES] for _ in vals]
    us[0] = [p - 1 for p in PRIMES]  # the largest multiplier
    return vals, us


def _want(vals, us):
    return [sum(u[i] * (v % p) for v, u in zip(vals, us)) % p for i, p in enumerate(PRIMES)]


@pytest.mark.parametrize("width", [113, 32])
def test_matches_modular_arithmetic(width):
    vals, us = _values(width, width)
    assert _run(width, vals, us) == _want(vals, us)


@pytest.mark.parametrize(("width", "digit"), [(113, 1), (113, 4), (113, 7), (32, 2), (32, 31)])
def test_serial_matches_modular_arithmetic(width, digit):
    vals, us = _values(width, width + digit, count=12)
    assert _run(width, vals, us, digit=digit, gaps=digit % 3) == _want(vals, us)


def test_serial_cycles_per_value():
    for width, digit, cycles in ((113, 1, 38), (113, 4, 15), (32, 1, 36), (113, 31, 8)):
        assert ExactChecksumSerial.cycles(width, digit) == cycles
    dut = ExactChecksumSerial(113, digit=4)
    busy = []

    async def bench(ctx):
        ctx.set(dut.v, 5)
        ctx.set(dut.u[0], 1)
        ctx.set(dut.u[1], 1)
        ctx.set(dut.valid, 1)
        await ctx.tick()
        ctx.set(dut.valid, 0)
        while not ctx.get(dut.ready):
            busy.append(1)
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(bench)
    sim.run()
    assert len(busy) + 1 == dut.cycles_per_value


def test_clear_mid_stream_restarts_the_sum():
    rng = np.random.default_rng(3)
    a = [int(rng.integers(-(2**60), 2**60)) for _ in range(5)]
    b = [int(rng.integers(-(2**60), 2**60)) for _ in range(4)]
    ua = [[int(rng.integers(1, p)) for p in PRIMES] for _ in a]
    ub = [[int(rng.integers(1, p)) for p in PRIMES] for _ in b]
    dut = ExactChecksum(v_width=113)
    got = []

    async def bench(ctx):
        for vals, us in ((a, ua), (b, ub)):
            ctx.set(dut.clear, 1)
            await ctx.tick()
            ctx.set(dut.clear, 0)
            for v, u in zip(vals, us):
                ctx.set(dut.v, v & ((1 << 113) - 1))
                for i in range(len(PRIMES)):
                    ctx.set(dut.u[i], u[i])
                ctx.set(dut.valid, 1)
                await ctx.tick()
            ctx.set(dut.valid, 0)
            await ctx.tick()
            got.append([ctx.get(acc) for acc in dut.acc])

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(bench)
    sim.run()
    for (vals, us), g in zip(((a, ua), (b, ub)), got):
        assert g == [
            sum(u[i] * (v % p) for v, u in zip(vals, us)) % p for i, p in enumerate(PRIMES)
        ]
    assert got[0] != got[1]


@pytest.mark.parametrize("digit", [None, 4])
def test_rtl_checks_a_layer_like_the_software(digit):
    from railnet.compiler.shared_sums import compile_shared_sums
    from railnet.verification.checksums import LayerChecksum, exact_S
    from tests.unit.test_shared_sums import _synthetic

    ids, routes, R, rails = _synthetic(31, m=24, n=40)
    ck = LayerChecksum(ids, routes, rails, seed=32)
    rng = np.random.default_rng(33)
    x = rng.integers(-(2**31) + 1, 2**31, size=ids.shape[1], dtype=np.int64)
    S = exact_S(compile_shared_sums(ids, routes, R, levels=0).stage_a(x), rails)
    us = [[int(ck.u[i][j]) for i in range(2)] for j in range(len(S))]
    out_side = _run(113, S, us, digit=digit)
    in_side = _run(
        32, [int(v) for v in x], [[int(ck.w[i][k]) for i in range(2)] for k in range(len(x))]
    )
    assert out_side == in_side == [int(v) for v in ck.input_side(x)]
    S[5] ^= 1 << 70  # one flipped bit in one exact sum
    assert _run(113, S, us, digit=digit) != in_side
