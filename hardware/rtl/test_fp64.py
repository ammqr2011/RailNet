"""hardware/rtl/fp64.py against numpy's float64: random, subnormal, cancelling and special
operands, bit for bit (NaN results as the canonical quiet NaN)."""

import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.fp64 import QNAN, Fp64Add, Fp64Mul


def _operands(rng, n):
    """Pairs covering normal values of every scale, subnormals, values that cancel, ties
    for rounding, overflow and underflow, zeros of both signs, infinities and NaN."""
    a = []
    b = []
    scale = 2.0 ** rng.integers(-60, 60, n)
    a += list(rng.standard_normal(n) * scale)
    b += list(rng.standard_normal(n) * scale * 2.0 ** rng.integers(-60, 60, n))
    # near-cancellation: b = -a perturbed in its last bits
    x = rng.standard_normal(n) * scale
    a += list(x)
    b += list(-(x.view(np.int64) + rng.integers(-3, 4, n)).view(np.float64))
    # subnormal and around the smallest normal
    tiny = np.float64(2.0**-1022)
    a += list(rng.uniform(-2, 2, n) * tiny)
    b += list(rng.uniform(-2, 2, n) * tiny * rng.choice([1.0, 1e-3, 2.0**-50], n))
    # huge (overflow on add or multiply)
    a += list(rng.uniform(-1, 1, n) * 1.7e308)
    b += list(rng.uniform(-1, 1, n) * 1.7e308 * rng.choice([1.0, 1e-300, 2.0], n))
    # random bit patterns (every exponent, NaN and inf among them)
    a += list(rng.integers(0, 2**63, n, dtype=np.uint64).view(np.float64))
    b += list(rng.integers(0, 2**63, n, dtype=np.uint64).view(np.float64))
    specials = [0.0, -0.0, np.inf, -np.inf, np.nan, 1.0, -1.0, 2.0**-1074, -(2.0**-1074),
                np.finfo(np.float64).max, 2.0**-1022, 1.5, 2.0**53]  # fmt: skip
    for p in specials:
        for q in specials:
            a.append(p)
            b.append(q)
    return np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)


def _bits(v):
    return np.asarray(v, dtype=np.float64).view(np.uint64)


def _want(vals):
    w = _bits(vals).copy()
    w[np.isnan(vals)] = QNAN
    return w


def _run(dut, pairs, extra=None):
    out = []

    async def tb(ctx):
        for i, (x, y) in enumerate(pairs):
            ctx.set(dut.a, int(x))
            ctx.set(dut.b, int(y))
            if extra is not None:
                ctx.set(dut.sub, int(extra[i]))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(32):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return np.array(out, dtype=np.uint64)


def _check(got, want, a, b, op):
    bad = np.flatnonzero(got != want)
    assert not bad.size, f"{bad.size} of {len(want)} differ, e.g. " + "; ".join(
        f"{a[i]!r} {op} {b[i]!r}: {got[i]:#x} != {want[i]:#x}" for i in bad[:4]
    )


@pytest.mark.parametrize("seed", [1, 2])
def test_fp64_add_and_sub_are_numpys(seed):
    rng = np.random.default_rng(seed)
    a, b = _operands(rng, 400)
    sub = rng.integers(0, 2, len(a))
    with np.errstate(all="ignore"):
        want = _want(np.where(sub == 1, a - b, a + b))
    got = _run(Fp64Add(), list(zip(_bits(a), _bits(b))), extra=sub)
    assert len(got) == len(a)
    _check(got, want, a, b, "+/-")


@pytest.mark.parametrize("seed", [3, 4])
def test_fp64_mul_is_numpys(seed):
    rng = np.random.default_rng(seed)
    a, b = _operands(rng, 400)
    with np.errstate(all="ignore"):
        want = _want(a * b)
    got = _run(Fp64Mul(), list(zip(_bits(a), _bits(b))))
    assert len(got) == len(a)
    _check(got, want, a, b, "*")


@pytest.mark.parametrize("seed", [5, 6])
def test_fp64_div_is_numpys(seed):
    from hardware.rtl.fp64 import Fp64Div

    rng = np.random.default_rng(seed)
    a, b = _operands(rng, 300)
    # exact quotients and ties' neighbourhood: small integers
    a = np.concatenate([a, rng.integers(-50, 50, 200).astype(np.float64)])
    b = np.concatenate([b, rng.integers(1, 20, 200).astype(np.float64)])
    with np.errstate(all="ignore"):
        want = _want(a / b)
    got = _run(Fp64Div(), list(zip(_bits(a), _bits(b))))
    assert len(got) >= len(a)
    _check(got[: len(a)], want, a, b, "/")


def test_fp64_sqrt_is_numpys():
    from hardware.rtl.fp64 import Fp64Sqrt

    rng = np.random.default_rng(7)
    x = np.concatenate(
        [
            np.abs(rng.standard_normal(300)) * 2.0 ** rng.integers(-1000, 1000, 300),
            rng.uniform(0, 4, 100) * 2.0**-1022,  # subnormal and near
            np.arange(1, 60, dtype=np.float64) ** 2,  # perfect squares
            rng.integers(0, 2**63, 100, dtype=np.uint64).view(np.float64),  # any pattern
            [0.0, -0.0, -1.0, np.inf, -np.inf, np.nan, 2.0**-1074, 1.7e308, 2.0, 0.5],
        ]
    )
    with np.errstate(all="ignore"):
        want = _want(np.sqrt(x))
    dut = Fp64Sqrt()
    out = []

    async def tb(ctx):
        for v in _bits(x):
            ctx.set(dut.a, int(v))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))
        ctx.set(dut.valid_in, 0)
        for _ in range(32):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                out.append(ctx.get(dut.y))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    got = np.array(out, dtype=np.uint64)
    _check(got, want, x, x, "sqrt")


@pytest.mark.parametrize("unit", ["add", "mul", "div", "sqrt"])
def test_fp64_latency_is_as_declared(unit):
    """The first result appears exactly the declared number of cycles after its operands
    (Softmax and the layer unit's sequencing rely on it)."""
    from hardware.rtl.fp64 import Fp64Div, Fp64Sqrt

    dut = {"add": Fp64Add, "mul": Fp64Mul, "div": Fp64Div, "sqrt": Fp64Sqrt}[unit]()
    want = getattr(dut, "LATENCY", 3)
    seen = []

    async def tb(ctx):
        ctx.set(dut.a, int(_bits(2.0)))
        if hasattr(dut, "b"):
            ctx.set(dut.b, int(_bits(3.0)))
        ctx.set(dut.valid_in, 1)
        await ctx.tick()
        ctx.set(dut.valid_in, 0)
        for c in range(1, 40):
            if ctx.get(dut.valid_out):
                seen.append(c)
            await ctx.tick()

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert seen == [want], seen
