"""The checksum units' RTL (hardware/rtl/exact_checksum.py) against the software checker's
arithmetic: sum_j u_j v_j mod p for signed v of 113 bits (exact sums) and 32 bits
(activations), one value a cycle (ExactChecksum) and digit-serial (ExactChecksumSerial), the
end-to-end check on a layer's exact sums, the serial unit's check of the float32 rounding, and
the serial checker wired to the exact tile's own outputs."""

import numpy as np
import pytest
from amaranth.hdl import Elaboratable, Module
from amaranth.sim import Simulator

from hardware.rtl.bf16w_tile import RailNetBf16wTile
from hardware.rtl.exact_checksum import ExactChecksum, ExactChecksumSerial
from railnet.verification.checksums import PRIMES

PRIMES_C = tuple((1 << 31) - p for p in PRIMES)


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


def _rounding_cases(seed):
    """Exact sums at the rounding's edges: ties (kept bit even and odd), carries into the next
    binade, sticky bits, exact small values, zero, the extremes of 113 bits."""
    rng = np.random.default_rng(seed)
    vals = [0, 1, -1, (1 << 24) - 1, 1 << 24, (1 << 112) - 1, -(1 << 112), -((1 << 112) - 1)]
    for k in (1, 2, 7, 31, 60, 88):
        for kept in ((1 << 23) | 6, (1 << 23) | 7, (1 << 24) - 1):
            half = 1 << (k - 1)
            for extra in (0, 1, half, half + 1, half - 1):
                v = (kept << k) + extra
                if v < 1 << 112:
                    vals += [v, -v]
    vals += [int(rng.integers(-(2**62), 2**62)) << int(rng.integers(0, 50)) for _ in range(30)]
    return vals


def _run_round(vals, ys, digit=4):
    dut = ExactChecksumSerial(113, digit=digit, round_check=True)
    flags = []

    async def bench(ctx):
        ctx.set(dut.clear, 1)
        await ctx.tick()
        ctx.set(dut.clear, 0)
        for v, y in zip(vals, ys):
            ctx.set(dut.v, v & ((1 << 113) - 1))
            ctx.set(dut.y, y)
            ctx.set(dut.u[0], 1)
            ctx.set(dut.u[1], 1)
            ctx.set(dut.valid, 1)
            await ctx.tick()
            ctx.set(dut.valid, 0)
            ctx.set(dut.y, y ^ 1)  # latched: must not matter
            while not ctx.get(dut.ready):
                await ctx.tick()
            flags.append(ctx.get(dut.round_err))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(bench)
    sim.run()
    return flags


def test_rounding_check_passes_correct_roundings():
    from railnet.runtime.bf16_tile_model import int_to_f32_bits

    vals = _rounding_cases(5)
    assert not any(_run_round(vals, [int_to_f32_bits(v) for v in vals]))


def test_rounding_check_flags_a_wrong_rounding_and_holds_it():
    from railnet.runtime.bf16_tile_model import int_to_f32_bits

    rng = np.random.default_rng(6)
    vals = _rounding_cases(6)
    for trial in range(12):
        j = int(rng.integers(len(vals)))
        ys = [int_to_f32_bits(v) for v in vals]
        if trial % 3 == 0:  # truncation instead of round to nearest even, where they differ
            k = int(rng.integers(30, 80))
            vals[j] = (((1 << 23) | 5) << k) + (1 << (k - 1)) + 1
            ys[j] = int_to_f32_bits(vals[j]) - 1
        else:  # one flipped bit of y
            ys[j] ^= 1 << int(rng.integers(32))
        flags = _run_round(vals, ys)
        assert flags == [0] * j + [1] * (len(vals) - j)  # raised at the bad value, then held


class _CheckedTile(Elaboratable):
    """The exact tile with a serial checker on its outputs: the exact sum before the rounding
    (``partial``: y_wide), the float32 result and done, as a card would wire them."""

    def __init__(self, rails, depth, cs=PRIMES_C):
        self.tile = RailNetBf16wTile(
            rails=rails, codebook_depth=depth, stage_b="exact", lanes=3, partial=True
        )
        self.ck = ExactChecksumSerial(self.tile.wide_w, cs=cs, digit=4, round_check=True)

    def elaborate(self, platform):
        m = Module()
        m.submodules.tile, m.submodules.ck = self.tile, self.ck
        m.d.comb += [
            self.ck.v.eq(self.tile.y_wide),
            self.ck.y.eq(self.tile.y),
            self.ck.valid.eq(self.tile.done),
        ]
        return m


def _run_checked_tile(ids, words, rails, x, ck_u, bad_word=None):
    """Every row of a layer through the tile, u_j set for row j before its result; returns
    (float32 results, checker accumulators, round_err, the checker ready at every done)."""
    from railnet.runtime.bf16_tile_model import rail_exp_base

    top = _CheckedTile(len(rails), len(words))
    tile, ck = top.tile, top.ck
    out = {"y": [], "ready": []}
    cb = (
        list(words)
        if bad_word is None
        else [*words[: bad_word[0]], bad_word[1], *words[bad_word[0] + 1 :]]
    )

    async def tb(ctx):
        ctx.set(ck.clear, 1)
        ctx.set(tile.rail_exp_base, rail_exp_base(rails))
        for r, bits in enumerate(rails):
            ctx.set(tile.prog_rail_en, 1)
            ctx.set(tile.prog_rail_addr, r)
            ctx.set(tile.prog_rail_data, int(bits))
            await ctx.tick()
        ctx.set(tile.prog_rail_en, 0)
        ctx.set(ck.clear, 0)
        for addr, word in enumerate(cb):
            ctx.set(tile.prog_cb_en, 1)
            ctx.set(tile.prog_cb_addr, addr)
            ctx.set(tile.prog_cb_data, int(word))
            await ctx.tick()
        ctx.set(tile.prog_cb_en, 0)
        for j, route_ids in enumerate(ids):
            for i in range(len(PRIMES)):
                ctx.set(ck.u[i], int(ck_u[i][j]))
            ctx.set(tile.flush, 1)
            await ctx.tick()
            ctx.set(tile.flush, 0)
            for _ in range(len(rails) + 2):
                await ctx.tick()
            for xv, rid in zip(x, route_ids):
                ctx.set(tile.x, int(xv))
                ctx.set(tile.route_id, int(rid))
                ctx.set(tile.valid_in, 1)
                await ctx.tick()
            ctx.set(tile.valid_in, 0)
            for _ in range(3):
                await ctx.tick()
            ctx.set(tile.start_reduction, 1)
            await ctx.tick()
            ctx.set(tile.start_reduction, 0)
            while not ctx.get(tile.done):
                await ctx.tick()
            out["y"].append(ctx.get(tile.y))
            out["ready"].append(ctx.get(ck.ready))
            while ctx.get(tile.busy) or not ctx.get(ck.ready):
                await ctx.tick()
        for _ in range(ExactChecksumSerial.cycles(ck.v_width, 4) + 2):
            await ctx.tick()
        out["acc"] = [ctx.get(a) for a in ck.acc]
        out["round_err"] = ctx.get(ck.round_err)

    sim = Simulator(top)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return out


def test_checker_on_the_tile_checks_a_whole_layer():
    """The real tile computes a layer row by row; the checker on its outputs matches the
    input side and sees every rounding right. A wrong weight word in the tile's codebook
    (the codebook read the check knows nothing of) is caught."""
    from railnet.runtime.bf16_tile_model import encode_terms, exact_tile_row, term_width
    from railnet.verification.checksums import LayerChecksum
    from tests.unit.test_shared_sums import _synthetic

    ids, routes, R, rails = _synthetic(41, m=10, n=24)
    words = [encode_terms(routes[str(k)], term_width(R)) for k in range(len(routes))]
    ck = LayerChecksum(ids, routes, rails, seed=42)
    rng = np.random.default_rng(43)
    x = rng.integers(-(2**31) + 1, 2**31, size=ids.shape[1], dtype=np.int64)
    want = [int(v) for v in ck.input_side(x)]

    clean = _run_checked_tile(ids, words, rails, x, ck.u)
    assert clean["y"] == [int(exact_tile_row(x, row, words, rails)) for row in ids]
    assert all(clean["ready"])
    assert clean["acc"] == want and clean["round_err"] == 0

    used = int(ids[0, 0])  # a route id the layer reads
    other = encode_terms([(0, 1)], term_width(R))
    assert other != words[used]
    bad = _run_checked_tile(ids, words, rails, x, ck.u, bad_word=(used, other))
    assert bad["acc"] != want and bad["round_err"] == 0  # the sums are wrong, each rounded right
