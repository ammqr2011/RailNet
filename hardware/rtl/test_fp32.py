"""Test pure-Amaranth FP32/BF16 arithmetic units against Python float."""

import struct
import numpy as np
import pytest
from amaranth.sim import Simulator

from hardware.rtl.fp32 import (
    Bf16ToFp32,
    CombFp32Adder,
    Fp32Multiplier,
    Fp32ToBf16,
    PipelinedFp32Adder,
)


def float_to_fp32_bits(f: float) -> int:
    return struct.unpack(">I", struct.pack(">f", float(f)))[0]


def fp32_bits_to_float(bits: int) -> float:
    return struct.unpack(">f", struct.pack(">I", bits & 0xFFFFFFFF))[0]


def float_to_bf16_bits(f: float) -> int:
    u32 = float_to_fp32_bits(f)
    return (u32 >> 16) & 0xFFFF


def bf16_bits_to_float(bits: int) -> float:
    u32 = (bits & 0xFFFF) << 16
    return fp32_bits_to_float(u32)


def test_bf16_to_fp32():
    dut = Bf16ToFp32()
    test_vals = [0.0, 1.0, -1.0, 0.5, -0.25, 3.140625, 128.0, -0.00390625]

    for val in test_vals:
        b16 = float_to_bf16_bits(val)
        expected_f = bf16_bits_to_float(b16)

        got_bits = {}

        async def tb(ctx):
            ctx.set(dut.bf16, b16)
            await ctx.delay(1e-9)
            got_bits["val"] = ctx.get(dut.fp32)

        sim = Simulator(dut)
        sim.add_testbench(tb)
        sim.run()

        got_f = fp32_bits_to_float(got_bits["val"])
        assert got_f == expected_f, f"Mismatch: expected {expected_f}, got {got_f}"


def test_fp32_to_bf16():
    dut = Fp32ToBf16()
    test_vals = [0.0, 1.0, -1.0, 0.5, -0.25, 3.1415926, 128.0]

    for val in test_vals:
        u32 = float_to_fp32_bits(val)
        # Expected BF16 with round to nearest even:
        rnd = (u32 >> 16) + (1 if ((u32 & 0x8000) and ((u32 & 0x7FFF) or (u32 & 0x10000))) else 0)
        expected_b16 = rnd & 0xFFFF

        got_bits = {}

        async def tb(ctx):
            ctx.set(dut.fp32, u32)
            await ctx.delay(1e-9)
            got_bits["val"] = ctx.get(dut.bf16)

        sim = Simulator(dut)
        sim.add_testbench(tb)
        sim.run()

        assert got_bits["val"] == expected_b16, (
            f"For {val}: expected {hex(expected_b16)}, got {hex(got_bits['val'])}"
        )


def test_pipelined_fp32_adder():
    dut = PipelinedFp32Adder(tag_w=7)

    test_pairs = [
        (1.0, 2.0, 0),  # 1 + 2 = 3
        (5.5, -2.5, 0),  # 5.5 + (-2.5) = 3.0
        (10.0, 3.0, 1),  # 10 - 3 = 7.0
        (0.0, 4.25, 0),  # 0 + 4.25 = 4.25
        (7.5, 0.0, 0),  # 7.5 + 0 = 7.5
        (1.0, -1.0, 0),  # 1 - 1 = 0
        (100.0, 0.03125, 0),  # 100.03125
    ]

    results = []

    async def tb(ctx):
        for idx, (a_f, b_f, sub) in enumerate(test_pairs):
            ctx.set(dut.a, float_to_fp32_bits(a_f))
            ctx.set(dut.b, float_to_fp32_bits(b_f))
            ctx.set(dut.sub, sub)
            ctx.set(dut.tag_in, idx)
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                results.append((ctx.get(dut.tag_out), fp32_bits_to_float(ctx.get(dut.res))))

        ctx.set(dut.valid_in, 0)
        # Flush remaining pipeline stages (2 stages)
        for _ in range(4):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                results.append((ctx.get(dut.tag_out), fp32_bits_to_float(ctx.get(dut.res))))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    for idx, (a_f, b_f, sub) in enumerate(test_pairs):
        expected = a_f - b_f if sub else a_f + b_f
        # Find matching tag
        matched = [res for tag, res in results if tag == idx]
        assert len(matched) == 1, f"Missing result for tag {idx}"
        got = matched[0]
        assert np.isclose(got, expected, atol=1e-5), (
            f"Op {idx} ({a_f}, {b_f}, sub={sub}): expected {expected}, got {got}"
        )


def test_fp32_multiplier():
    dut = Fp32Multiplier()

    test_pairs = [
        (2.0, 3.0),
        (-1.5, 4.0),
        (0.0, 10.0),
        (2.5, 0.5),
        (-3.0, -3.0),
    ]

    results = []

    async def tb(ctx):
        for a_f, b_f in test_pairs:
            ctx.set(dut.a, float_to_fp32_bits(a_f))
            ctx.set(dut.b, float_to_fp32_bits(b_f))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                results.append(fp32_bits_to_float(ctx.get(dut.res)))

        ctx.set(dut.valid_in, 0)
        for _ in range(3):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                results.append(fp32_bits_to_float(ctx.get(dut.res)))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()

    for (a_f, b_f), got in zip(test_pairs, results):
        expected = a_f * b_f
        assert np.isclose(got, expected, atol=1e-5), (
            f"Mul ({a_f}, {b_f}): expected {expected}, got {got}"
        )


def _run_multiplier_bits(a_bits, b_bits):
    dut = Fp32Multiplier()
    got = {}

    async def tb(ctx):
        ctx.set(dut.a, a_bits)
        ctx.set(dut.b, b_bits)
        ctx.set(dut.valid_in, 1)
        await ctx.tick()
        ctx.set(dut.valid_in, 0)
        for _ in range(3):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                got["bits"] = ctx.get(dut.res)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return got["bits"]


_MUL_INF = 0x7F800000
_MUL_NEG_INF = 0xFF800000
_MUL_NAN = 0x7FC00000


def test_fp32_multiplier_inf_times_finite_is_inf():
    result = _run_multiplier_bits(_MUL_INF, float_to_fp32_bits(2.0))
    assert result == _MUL_INF, hex(result)


def test_fp32_multiplier_inf_times_negative_finite_flips_sign():
    result = _run_multiplier_bits(_MUL_INF, float_to_fp32_bits(-2.0))
    assert result == _MUL_NEG_INF, hex(result)


def test_fp32_multiplier_zero_times_infinity_is_nan_not_zero():
    """Without special-casing, is_zero_a forces the whole result to 0.0
    regardless of what b is, silently turning the IEEE-754-mandated NaN
    for 0*Inf into a finite value with different comparison semantics."""
    result = _run_multiplier_bits(float_to_fp32_bits(0.0), _MUL_INF)
    assert (result & 0x7F800000) == 0x7F800000, f"exponent must be all-ones: {hex(result)}"
    assert (result & 0x7FFFFF) != 0, f"must be NaN, not Infinity: {hex(result)}"


def test_fp32_multiplier_nan_propagates():
    result = _run_multiplier_bits(_MUL_NAN, float_to_fp32_bits(5.0))
    assert (result & 0x7F800000) == 0x7F800000
    assert (result & 0x7FFFFF) != 0


def test_fp32_multiplier_infinity_times_infinity_is_infinity():
    result = _run_multiplier_bits(_MUL_INF, _MUL_INF)
    assert result == _MUL_INF, hex(result)


def _run_multiplier_many(pairs):
    """Stream float32 pairs through one Fp32Multiplier, one per cycle; return result bits."""
    dut = Fp32Multiplier()
    got = []

    async def tb(ctx):
        for a, b in pairs:
            ctx.set(dut.a, float_to_fp32_bits(a))
            ctx.set(dut.b, float_to_fp32_bits(b))
            ctx.set(dut.valid_in, 1)
            await ctx.tick()
            if ctx.get(dut.valid_out):
                got.append(ctx.get(dut.res))
        ctx.set(dut.valid_in, 0)
        for _ in range(3):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                got.append(ctx.get(dut.res))

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    assert len(got) == len(pairs)
    return got


def test_fp32_multiplier_random_pairs_bit_exact():
    """The multiplier used to truncate the 48-bit product instead of rounding
    it: about half of all products came out 1 ULP low, which the isclose()
    test above cannot see. A bit-exact card needs IEEE round-to-nearest-even."""
    rng = np.random.default_rng(1)
    pairs = [
        (
            np.float32(rng.uniform(-2, 2) * 2.0 ** rng.integers(-30, 30)),
            np.float32(rng.uniform(-2, 2) * 2.0 ** rng.integers(-30, 30)),
        )
        for _ in range(300)
    ]
    got = _run_multiplier_many(pairs)
    bad = [
        (a, b, hex(float_to_fp32_bits(a * b)), hex(g))
        for (a, b), g in zip(pairs, got)
        if g != float_to_fp32_bits(a * b)
    ]
    assert not bad, f"{len(bad)}/300 mismatches (a, b, expected, got): {bad[:5]}"


# Rounding corner cases: exact ties (round to even, both directions), a
# rounding carry out of the significand, the product in [2, 4), and results
# just inside the normal range.
_MUL_EDGE_PAIRS = [
    (1 + 2.0**-23, 1 + 2.0**-23),  # 1 + 2^-22 + 2^-46: rounds down (below the tie)
    (1 + 2.0**-12, 1 + 2.0**-12),  # exact: 1 + 2^-11 + 2^-24
    (1 + 2.0**-12, 1 + 3 * 2.0**-12),  # exact tie at bit 24, keeps the even LSB
    (1 + 3 * 2.0**-12, 1 + 3 * 2.0**-12),  # tie that rounds up to even
    (2 - 2.0**-23, 1 + 2.0**-23),  # 2 + 2^-23 - 2^-46, just above 2: rounds down to 2.0
    (2 - 2.0**-22, 1 + 2.0**-23),  # 2 - 2^-45, just below 2: rounds up, carrying into the exponent
    ((2 - 2.0**-22) * 2.0**-63, (1 + 2.0**-23) * 2.0**-64),  # the same carry lands on 2^-126
    (1.5, 1.5),  # product in [2, 4)
    (-(2 - 2.0**-23), 2 - 2.0**-23),
    (2.0**-63, 2.0**-63),  # exponent sum 127 -> 2^-126, the smallest normal
    (1.5 * 2.0**-64, 1.5 * 2.0**-63),  # exponent sum 126 but the product is normal
    (3.0, 1 / 3),
]


def test_fp32_multiplier_rounding_edges_bit_exact():
    pairs = [(np.float32(a), np.float32(b)) for a, b in _MUL_EDGE_PAIRS]
    got = _run_multiplier_many(pairs)
    for (a, b), g in zip(pairs, got):
        want = float_to_fp32_bits(a * b)
        assert g == want, f"{a!r} * {b!r}: expected {hex(want)}, got {hex(g)}"


def test_fp32_multiplier_overflow_is_infinity_and_underflow_is_signed_zero():
    """IEEE round-to-nearest overflows to Infinity. Below the normal range the
    unit flushes to zero and keeps the sign; subnormal inputs read as zero."""
    big = np.float32(2.0**100)
    tiny = np.float32(2.0**-100)
    sub = np.float32(2.0**-140)  # subnormal: reads as zero, not as a power of two
    got = _run_multiplier_many(
        [
            (big, big),
            (-big, big),
            (tiny, tiny),
            (-tiny, tiny),
            (np.float32(-0.0), np.float32(5.0)),
            (sub, big),
            (-sub, big),
        ]
    )
    assert got[0] == _MUL_INF, hex(got[0])
    assert got[1] == _MUL_NEG_INF, hex(got[1])
    assert got[2] == 0x00000000, hex(got[2])
    assert got[3] == 0x80000000, hex(got[3])
    assert got[4] == 0x80000000, hex(got[4])
    assert got[5] == 0x00000000, hex(got[5])
    assert got[6] == 0x80000000, hex(got[6])


# ==============================================================================
# Bit-exact rounding regression tests.
#
# The tests above only check np.isclose(atol=1e-5), which a systematic 1-ULP
# truncation bias (round-toward-zero instead of round-to-nearest-even) sails
# straight through -- that's exactly how it went unnoticed. These compare
# against numpy's float32 arithmetic (which does implement correct
# round-to-nearest-even) bit-for-bit instead.
# ==============================================================================

# Pairs deliberately chosen so the exact mathematical sum is not representable
# in a 23-bit mantissa, forcing the adder to actually round (nonzero guard
# and/or sticky bits) rather than just pass through an already-exact value.
ROUNDING_ADD_PAIRS = [
    (1.0, 2.0**-30),  # b is far below 1.0's last representable bit -> must round
    (1.0, -(2.0**-30)),
    (1.5, 2.0**-25),
    (100.0, 2.0**-20),
    (2.0**10, 2.0**-14),
    (1.0000001192092896, 1.0000002384185791e-07),  # 1.0 + half-ULP-ish, tie case
    (16777215.0, 1.0),  # carry-out path: 0xFFFFFF + 1 = 0x1000000, needs renormalize
    (16777216.0, 0.5),  # carry-out path with a fractional bit to round away
]


def _run_comb_adder(dut, a_f, b_f, sub):
    got = {}

    async def tb(ctx):
        ctx.set(dut.a, float_to_fp32_bits(a_f))
        ctx.set(dut.b, float_to_fp32_bits(b_f))
        ctx.set(dut.sub, sub)
        await ctx.delay(1e-9)
        got["bits"] = ctx.get(dut.res)

    sim = Simulator(dut)
    sim.add_testbench(tb)
    sim.run()
    return got["bits"]


def _run_pipelined_adder(dut, a_f, b_f, sub):
    got = {}

    async def tb(ctx):
        ctx.set(dut.a, float_to_fp32_bits(a_f))
        ctx.set(dut.b, float_to_fp32_bits(b_f))
        ctx.set(dut.sub, sub)
        ctx.set(dut.valid_in, 1)
        await ctx.tick()
        ctx.set(dut.valid_in, 0)
        for _ in range(4):
            await ctx.tick()
            if ctx.get(dut.valid_out):
                got["bits"] = ctx.get(dut.res)

    sim = Simulator(dut)
    sim.add_clock(1e-6)
    sim.add_testbench(tb)
    sim.run()
    return got["bits"]


@pytest.mark.parametrize("a_f,b_f", ROUNDING_ADD_PAIRS)
def test_comb_fp32_adder_matches_numpy_float32_bit_exact(a_f, b_f):
    expected_bits = float_to_fp32_bits(np.float32(a_f) + np.float32(b_f))
    got_bits = _run_comb_adder(CombFp32Adder(), a_f, b_f, sub=0)
    assert got_bits == expected_bits, (
        f"CombFp32Adder({a_f} + {b_f}): expected {hex(expected_bits)} "
        f"({fp32_bits_to_float(expected_bits)!r}), got {hex(got_bits)} "
        f"({fp32_bits_to_float(got_bits)!r})"
    )


@pytest.mark.parametrize("a_f,b_f", ROUNDING_ADD_PAIRS)
def test_pipelined_fp32_adder_matches_numpy_float32_bit_exact(a_f, b_f):
    expected_bits = float_to_fp32_bits(np.float32(a_f) + np.float32(b_f))
    got_bits = _run_pipelined_adder(PipelinedFp32Adder(tag_w=7), a_f, b_f, sub=0)
    assert got_bits == expected_bits, (
        f"PipelinedFp32Adder({a_f} + {b_f}): expected {hex(expected_bits)} "
        f"({fp32_bits_to_float(expected_bits)!r}), got {hex(got_bits)} "
        f"({fp32_bits_to_float(got_bits)!r})"
    )


def test_comb_fp32_adder_random_pairs_bit_exact():
    """Broad sweep: random float32 pairs across a wide exponent range, checked
    bit-for-bit against numpy's (correctly-rounding) float32 addition."""
    rng = np.random.default_rng(0)
    dut = CombFp32Adder()
    mismatches = []
    for _ in range(200):
        a = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        b = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        expected_bits = float_to_fp32_bits(a + b)
        got_bits = _run_comb_adder(dut, float(a), float(b), sub=0)
        if got_bits != expected_bits:
            mismatches.append((float(a), float(b), hex(expected_bits), hex(got_bits)))
    assert not mismatches, (
        f"{len(mismatches)}/200 mismatches (a, b, expected, got): {mismatches[:5]}"
    )


def test_comb_fp32_adder_random_pairs_explicit_subtraction_bit_exact():
    """Same sweep as above but with sub=1, to exercise the eff_sub path via
    the explicit subtract control rather than only via mixed operand signs."""
    rng = np.random.default_rng(1)
    dut = CombFp32Adder()
    mismatches = []
    for _ in range(200):
        a = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        b = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        expected_bits = float_to_fp32_bits(a - b)
        got_bits = _run_comb_adder(dut, float(a), float(b), sub=1)
        if got_bits != expected_bits:
            mismatches.append((float(a), float(b), hex(expected_bits), hex(got_bits)))
    assert not mismatches, (
        f"{len(mismatches)}/200 mismatches (a, b, expected, got): {mismatches[:5]}"
    )


def test_pipelined_fp32_adder_random_pairs_bit_exact():
    rng = np.random.default_rng(2)
    dut = PipelinedFp32Adder(tag_w=7)
    mismatches = []
    for _ in range(80):
        a = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        b = np.float32(rng.uniform(-1, 1) * 2.0 ** rng.integers(-40, 40))
        expected_bits = float_to_fp32_bits(a + b)
        got_bits = _run_pipelined_adder(dut, float(a), float(b), sub=0)
        if got_bits != expected_bits:
            mismatches.append((float(a), float(b), hex(expected_bits), hex(got_bits)))
    assert not mismatches, (
        f"{len(mismatches)}/80 mismatches (a, b, expected, got): {mismatches[:5]}"
    )


# ==============================================================================
# Fp32ToBf16 Inf/NaN handling.
# ==============================================================================

FP32_POS_INF = 0x7F800000
FP32_NEG_INF = 0xFF800000
FP32_NAN_HIGH_MANT = 0x7FC00000  # quiet NaN, significant bits in the kept half
FP32_NAN_LOW_MANT_ONLY = 0x7F800001  # signaling NaN whose only set bit truncates away


def _run_fp32_to_bf16(fp32_bits):
    dut = Fp32ToBf16()
    got = {}

    async def tb(ctx):
        ctx.set(dut.fp32, fp32_bits)
        await ctx.delay(1e-9)
        got["bits"] = ctx.get(dut.bf16)

    sim = Simulator(dut)
    sim.add_testbench(tb)
    sim.run()
    return got["bits"]


def test_fp32_to_bf16_preserves_positive_infinity():
    assert _run_fp32_to_bf16(FP32_POS_INF) == 0x7F80


def test_fp32_to_bf16_preserves_negative_infinity():
    assert _run_fp32_to_bf16(FP32_NEG_INF) == 0xFF80


def test_fp32_to_bf16_preserves_nan_with_significant_bits_in_kept_half():
    result = _run_fp32_to_bf16(FP32_NAN_HIGH_MANT)
    assert (result & 0x7F80) == 0x7F80, f"exponent must stay all-ones: got {hex(result)}"
    assert (result & 0x7F) != 0, f"must stay a NaN (nonzero mantissa): got {hex(result)}"


def test_fp32_to_bf16_does_not_collapse_nan_to_infinity_when_mantissa_truncates_to_zero():
    """A NaN whose only set mantissa bit lives below bit 16 truncates to a
    zero BF16 mantissa if nothing forces it to stay nonzero -- silently
    turning a NaN into +/-Infinity, a distinct IEEE-754 value with different
    comparison/arithmetic semantics."""
    result = _run_fp32_to_bf16(FP32_NAN_LOW_MANT_ONLY)
    assert (result & 0x7F80) == 0x7F80
    assert (result & 0x7F) != 0, f"NaN collapsed to Infinity's encoding: got {hex(result)}"
