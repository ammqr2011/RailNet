"""The BF16 tile golden model's arithmetic helpers (railnet/runtime/bf16_tile_model.py).

The model itself is checked against the RTL tile bit for bit in
hardware/rtl/test_bf16_tiles.py; these pin the helpers to IEEE float32 where
the RTL is IEEE, and to the RTL's flush-to-zero where it is not.
"""

import numpy as np

from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.runtime.bf16_tile_model import (
    decode_terms,
    f32_to_bf16_bits,
    fixed_tile_row,
    mul_f32,
    tile_row,
)


def test_mul_matches_ieee_float32_in_the_normal_range():
    rng = np.random.default_rng(0)
    a = (rng.uniform(-2, 2, 20000) * 2.0 ** rng.integers(-50, 50, 20000)).astype(np.float32)
    b = (rng.uniform(-2, 2, 20000) * 2.0 ** rng.integers(-50, 50, 20000)).astype(np.float32)
    assert np.array_equal(mul_f32(a, b).view(np.uint32), (a * b).view(np.uint32))


def test_mul_flushes_subnormals_and_overflows_to_infinity():
    sub = np.float32(2.0**-140)
    got = mul_f32(
        np.array([sub, -sub, 2.0**-100, -(2.0**-100), 2.0**100], dtype=np.float32),
        np.array([2.0**100, 2.0**100, 2.0**-100, 2.0**-100, 2.0**100], dtype=np.float32),
    )
    assert got.view(np.uint32).tolist() == [
        0x00000000,
        0x80000000,
        0x00000000,
        0x80000000,
        0x7F800000,
    ]


def test_mul_rounding_carry_into_the_smallest_normal():
    # (2 - 2^-22)(1 + 2^-23) = 2 - 2^-45 rounds up to 2 at 24 bits. Scaled by 2^-127 the exact
    # product sits just below 2^-126, and the carry makes it the smallest normal (RTL: res_exp 1),
    # while (2 - 2^-22) * 2^-127 alone, with no carry, flushes to zero.
    a = np.array([(2 - 2.0**-22) * 2.0**-63, (2 - 2.0**-22) * 2.0**-63], dtype=np.float32)
    b = np.array([(1 + 2.0**-23) * 2.0**-64, 2.0**-64], dtype=np.float32)
    assert mul_f32(a, b).view(np.uint32).tolist() == [0x00800000, 0x00000000]


def test_bf16_rounding_is_nearest_even_for_finite_values():
    rng = np.random.default_rng(1)
    v = (rng.standard_normal(50000) * 2.0 ** rng.integers(-60, 60, 50000)).astype(np.float32)
    u = v.view(np.uint32).astype(np.uint64)
    rne = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # the classic bias-and-shift RNE
    assert np.array_equal(f32_to_bf16_bits(v), rne)
    # railnet.dtypes' converter truncates instead (it is only used to compare results):
    assert not np.array_equal(f32_to_bf16_bits(v), fp32_array_to_bf16_bits(v))


def test_decode_terms_reads_the_27_bit_layout():
    word = (5 | (1 << 7) | (1 << 8)) | ((9 | (1 << 8)) << 9)  # -R5 + R9, lane 2 inactive
    rail, neg, active = decode_terms([word])
    assert rail[0, :2].tolist() == [5, 9]
    assert neg[0].tolist() == [True, False, False]
    assert active[0].tolist() == [True, True, False]


def test_tile_row_on_exact_values():
    # rails 0.5 and 0.25; weights +R0, -R1, +R0+R1 -> 0.5, -0.25, 0.75
    rails = fp32_array_to_bf16_bits(np.array([0.5, 0.25], dtype=np.float32))
    cb = [0 | (1 << 8), 1 | (1 << 7) | (1 << 8), (0 | (1 << 8)) | ((1 | (1 << 8)) << 9)]
    x = fp32_array_to_bf16_bits(np.array([2.0, 4.0, 8.0], dtype=np.float32))
    got = np.array([tile_row(x, [0, 1, 2], cb, rails)], dtype=np.uint32).view(np.float32)[0]
    assert got == 0.5 * 2 - 0.25 * 4 + 0.75 * 8


def test_fixed_tile_row_sums_integers_exactly_then_rounds_once():
    # Two inputs that cancel except for 1: a float32 Stage A would lose the 1 (2^30 + 1
    # is not a float32); the integer Stage A keeps it and G = 1 exactly.
    rails = fp32_array_to_bf16_bits(np.array([1.0], dtype=np.float32))
    cb = [0 | (1 << 8)]
    x = np.array([2**30 + 1, -(2**30)], dtype=np.int64)
    got = np.array([fixed_tile_row(x, [0, 0], cb, rails)], dtype=np.uint32).view(np.float32)[0]
    assert got == 1.0


def test_int_to_f32_bits_is_nearest_even_without_double_rounding():
    from railnet.runtime.bf16_tile_model import int_to_f32_bits

    rng = np.random.default_rng(4)
    vals = [int(v) for v in rng.integers(-(2**53), 2**53, 5000)]
    want = np.array(vals, dtype=np.int64).astype(np.float64).astype(np.float32).view(np.uint32)
    assert [int_to_f32_bits(v) for v in vals] == [int(w) for w in want]
    # Beyond float64's 53 bits: 2^100 + 2^76 is an exact tie (keeps the even 2^100); one more
    # rounds up. Rounding through float64 first would see neither.
    assert int_to_f32_bits(2**100 + 2**76) == 0x71800000
    assert int_to_f32_bits(2**100 + 2**76 + 1) == 0x71800001
    assert int_to_f32_bits(-(2**100 + 3 * 2**76)) == 0xF1800002


def test_exact_tile_row_is_the_rational_dot_product_rounded_once():
    from fractions import Fraction

    from railnet.runtime.bf16_tile_model import (
        bf16_bits_to_f32,
        exact_tile_row,
        int_to_f32_bits,
        rail_exp_base,
    )

    rails = fp32_array_to_bf16_bits(np.array([0.75, -(2.0**-30), 1.5 * 2.0**-12], dtype=np.float32))
    cb = [0 | (1 << 8), (1 | (1 << 8)) | ((2 | (1 << 7) | (1 << 8)) << 9)]  # +R0 ; +R1 - R2
    x = np.array([2**31 - 1, -(2**30) + 7, 12345], dtype=np.int64)
    ids = [0, 1, 1]
    got = int(exact_tile_row(x, ids, cb, rails))
    rq = [Fraction(float(v)) for v in bf16_bits_to_f32(rails)]
    w = [rq[0], rq[1] - rq[2], rq[1] - rq[2]]
    exact = sum(Fraction(int(a)) * b for a, b in zip(x, w)) * Fraction(2) ** (
        134 - rail_exp_base(rails)
    )
    assert exact.denominator == 1 and got == int_to_f32_bits(int(exact))


def test_block_fixed_special_activations():
    """Where the activation conversion meets special values: an all-zero vector is zeros
    with scale 1; -0.0 becomes the integer 0; subnormal entries are exact when the
    vector's largest magnitude is small, and round to 0 beside a normal maximum (within
    the conversion's bound); non-finite activations and a vector whose scale would fall
    below float64's range are refused, never converted to wrong integers."""
    import pytest

    from railnet.runtime.bf16_tile_model import block_fixed

    q, s = block_fixed(np.zeros(4))
    assert s == 1.0 and not q.any()
    q, s = block_fixed(np.array([-0.0, 1.0]))
    assert q[0] == 0 and q[1] * s == 1.0
    tiny = np.array([2.0**-1030, -(2.0**-1035), 2.0**-1040])  # subnormals, scale 2^-1060
    q, s = block_fixed(tiny)
    assert np.array_equal(q.astype(np.float64) * s, tiny)
    q, s = block_fixed(np.array([1.0, 2.0**-1060]))
    assert q[1] == 0 and abs(2.0**-1060 - q[1] * s) <= s / 2
    for bad in (np.array([1.0, np.nan]), np.array([np.inf, 1.0])):
        with pytest.raises(ValueError, match="finite"):
            block_fixed(bad)
    with pytest.raises(ValueError, match="too small"):
        block_fixed(np.array([2.0**-1070, 2.0**-1074]))
