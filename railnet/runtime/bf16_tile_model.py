"""Bit-accurate model of the BF16 RailNet tile (hardware/rtl/bf16_tile.py).

The RTL tile computes one output row as:

  Stage A  three float32 accumulators per rail, one per term position of a
           route (lane t takes the t-th term of every weight). For each
           input i in order, lane t does G_t[rail] = G_t[rail] +/- x_i, one
           IEEE round-to-nearest-even float32 add each. Accumulators start at
           +0.0.
  Stage B  acc = +0.0; for r = 0 .. R-1:
               s   = (G_0[r] + G_1[r]) + G_2[r]        (float32 adds)
               acc = acc + mul(s, rail[r])              (float32)
  Output   acc as float32 bits, and its BF16 rounding (nearest even).

``mul`` is the RTL multiplier: IEEE round to nearest even on the 24-bit
significands, except that it has no subnormals -- subnormal inputs read as
zero and results below the normal range flush to a signed zero. The adders
are IEEE float32 (hardware/rtl/test_fp32.py checks both bit for bit).

This is the golden model a BF16 card is checked against, the way
card_emulator.py is for the INT8 card. ``fixed_tile_row`` models the BF16-weight
tile (hardware/rtl/bf16w_tile.py): the same rails and Stage B, with an exact
integer Stage A on block-fixed-point activations.
"""

from __future__ import annotations

import math

import numpy as np

LANES = 3
_MIN_NORMAL = np.float32(2.0**-126)


def bf16_bits_to_f32(bits) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(v) -> np.ndarray:
    """Round float32 to BF16 bits, nearest even; overflow clamps to the largest
    finite BF16 as the RTL's Fp32ToBf16 does (Inf/NaN pass through)."""
    u = np.asarray(v, dtype=np.float32).view(np.uint32).astype(np.int64)
    upper = u >> 16
    round_up = ((u >> 15) & 1) & (((u & 0x7FFF) != 0) | (upper & 1))
    rounded = upper + round_up
    special = ((u >> 23) & 0xFF) == 0xFF
    nan = special & ((u & 0x7FFFFF) != 0)
    out = rounded & 0xFFFF
    overflow = ~special & (((rounded >> 7) & 0xFF) == 0xFF)
    out = np.where(overflow, ((u >> 16) & 0x8000) | 0x7F7F, out)
    out = np.where(special, (u >> 16) | np.where(nan, 0x40, 0), out)
    return out.astype(np.uint16)


def mul_f32(a, b) -> np.ndarray:
    """The RTL float32 multiplier, elementwise (see module docstring)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    a = np.where(np.abs(a) < _MIN_NORMAL, np.copysign(np.float32(0), a), a)  # subnormal in -> 0
    b = np.where(np.abs(b) < _MIN_NORMAL, np.copysign(np.float32(0), b), b)
    exact = a.astype(np.float64) * b.astype(np.float64)  # 24 x 24 bits: exact in float64
    with np.errstate(over="ignore"):
        p = exact.astype(np.float32)
        # Round at 24 bits as if the exponent were unbounded, then flush: scale the
        # small products into the normal range so float32 rounding keeps 24 bits.
        small = np.abs(exact) < 2.0**-126
        scaled = (exact * 2.0**64).astype(np.float32)
    p = np.where(
        small,
        np.where(
            np.abs(scaled) >= np.float32(2.0**-62),
            np.copysign(_MIN_NORMAL, exact),
            np.copysign(np.float32(0), exact),
        ).astype(np.float32),
        p,
    )
    return p.astype(np.float32)


def term_width(rails: int) -> int:
    """Bits per route term (hardware/rtl/bf16w_tile.py): 9 up to 128 rails, then wider."""
    return max(9, max(1, (rails - 1).bit_length()) + 2)


def decode_terms(
    words, lanes: int = LANES, term_w: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Codebook words (``term_w`` bits per term: rail | negative | active, low bits first;
    9 bits = rail[0:7] | negative[7] | active[8]) -> (rail, negative, active), each (n, lanes)."""
    w = np.asarray(words, dtype=np.int64)[:, None] >> (term_w * np.arange(lanes))
    return (
        (w & ((1 << (term_w - 2)) - 1)).astype(np.int64),
        ((w >> (term_w - 2)) & 1).astype(bool),
        ((w >> (term_w - 1)) & 1).astype(bool),
    )


def encode_terms(terms, term_w: int = 9) -> int:
    """[(rail, +1/-1), ...] -> one codebook word (the inverse of decode_terms)."""
    word = 0
    for k, (rail, sgn) in enumerate(terms):
        word |= (int(rail) | ((1 if sgn < 0 else 0) << (term_w - 2)) | (1 << (term_w - 1))) << (
            term_w * k
        )
    return word


def int_to_f32_bits(n: int) -> int:
    """Exact Python integer -> float32 bits, round to nearest even (no double rounding)."""
    if n == 0:
        return 0
    sign = 0x80000000 if n < 0 else 0
    m = -n if n < 0 else n
    e = m.bit_length() - 1  # value = m, leading one at bit e
    if e > 23:
        shift = e - 23
        kept = m >> shift
        rem = m - (kept << shift)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and kept & 1):
            kept += 1
            if kept == 1 << 24:
                kept >>= 1
                e += 1
    else:
        kept = m << (23 - e)
    if e + 127 >= 255:
        return sign | 0x7F800000
    return sign | ((e + 127) << 23) | (kept & 0x7FFFFF)


# 16-bit rail formats the exact Stage B decodes: (mantissa bits, exponent bits, scale
# exponent). A rail is sig * 2^(e_eff - scale), sig the mantissa with the hidden bit
# (none when the exponent field is 0, whose effective exponent is 1, as in IEEE), and
# scale = exponent bias + mantissa bits: 127 + 7 for BF16, 15 + 10 for FP16.
RAIL_FORMATS = {"bf16": (7, 8, 134), "fp16": (10, 5, 25)}


def rail_scale_exp(fmt: str = "bf16") -> int:
    """The power of two the host applies with the layer's exponent base: the exact Stage B's
    float32 result times 2^(exp_base - rail_scale_exp(fmt)) is the true sum."""
    return RAIL_FORMATS[fmt][2]


def _rail_fields(b: np.ndarray, fmt: str) -> tuple[np.ndarray, np.ndarray]:
    mant_bits, exp_bits, _ = RAIL_FORMATS[fmt]
    return (b >> mant_bits) & ((1 << exp_bits) - 1), b & ((1 << mant_bits) - 1)


def rail_parts(rails_bf16, exp_base: int, fmt: str = "bf16") -> list[tuple[int, int]]:
    """Each rail (BF16 or FP16 bits) as (signed significand, shift):
    rail = sig * 2^(shift + exp_base - rail_scale_exp(fmt)).

    A subnormal rail (exponent field 0) has no hidden bit and the exponent of 1, as in IEEE.
    A zero rail (+0 or -0) is (0, 0): it adds nothing, whatever its shift would be."""
    mant_bits = RAIL_FORMATS[fmt][0]
    parts = []
    for b in np.asarray(rails_bf16, dtype=np.int64).tolist():
        if not b & 0x7FFF:
            parts.append((0, 0))
            continue
        e, m = (int(v) for v in _rail_fields(np.asarray(b, dtype=np.int64), fmt))
        sig = m | ((1 << mant_bits) if e else 0)
        parts.append((-sig if b & 0x8000 else sig, max(e, 1) - exp_base))
    return parts


def rail_exp_base(rails_bf16, fmt: str = "bf16") -> int:
    """The smallest exponent among the non-zero rails (the per-layer base the exact Stage B
    shifts from). Zero rails -- a compiler pads a palette with them when a tensor needs
    fewer values -- add nothing and do not count; with no non-zero rail it is 1."""
    b = np.asarray(rails_bf16, dtype=np.int64)
    live = (b & 0x7FFF) != 0
    if not live.any():
        return 1
    return int(np.maximum(_rail_fields(b[live], fmt)[0], 1).min())


def tile_row(x_bf16, route_ids, codebook_words, rails_bf16) -> np.uint32:
    """One output of the tile: returns the float32 accumulator's bits.

    x_bf16: (n,) BF16 bits of the inputs, in stream order.
    route_ids: (n,) codebook index of each weight of this row.
    codebook_words: (depth,) 27-bit words.
    rails_bf16: (R,) BF16 bits of the rails.
    """
    x = bf16_bits_to_f32(x_bf16)
    rail, neg, active = decode_terms(np.asarray(codebook_words)[np.asarray(route_ids)])
    R = len(rails_bf16)
    G = np.zeros((LANES, R), dtype=np.float32)
    for t in range(LANES):
        sel = active[:, t]
        vals = np.where(neg[sel, t], -x[sel], x[sel]).astype(np.float32)
        np.add.at(G[t], rail[sel, t], vals)  # sequential float32 adds, input order
    s = ((G[0] + G[1]).astype(np.float32) + G[2]).astype(np.float32)
    prods = mul_f32(s, bf16_bits_to_f32(rails_bf16))
    acc = np.float32(0.0)
    for p in prods:
        acc = np.float32(acc + p)
    return np.float32(acc).view(np.uint32)


def fixed_tile_row(x_int, route_ids, codebook_words, rails_bf16, lanes: int = LANES) -> np.uint32:
    """One output of the BF16-weight tile (hardware/rtl/bf16w_tile.py): float32 bits.

    x_int: (n,) block-fixed activations as integers (the host applies the scale).
    Stage A is an exact integer sum per rail, so lane order does not matter;
    Stage B is s -> float32 (nearest even), times the rail with the RTL
    multiplier, added into +0.0 in rail order.
    """
    x = np.asarray(x_int, dtype=np.int64)
    # the tile's codebook words carry term_width(rails) bits per term, as exact_tile_row reads
    # them (9 up to 128 rails; wider beyond -- the default 256 rails need 10)
    rail, neg, active = decode_terms(
        np.asarray(codebook_words)[np.asarray(route_ids)], lanes, term_width(len(rails_bf16))
    )
    G = np.zeros(len(rails_bf16), dtype=np.int64)
    for t in range(lanes):
        sel = active[:, t]
        np.add.at(G, rail[sel, t], np.where(neg[sel, t], -x[sel], x[sel]))
    s = G.astype(np.float64).astype(np.float32)  # exact int64 -> float64, then one RNE rounding
    prods = mul_f32(s, bf16_bits_to_f32(rails_bf16))
    acc = np.float32(0.0)
    for p in prods:
        acc = np.float32(acc + p)
    return np.float32(acc).view(np.uint32)


def exact_tile_row(
    x_int,
    route_ids,
    codebook_words,
    rails_bf16,
    exp_base: int | None = None,
    lanes: int = LANES,
    fmt: str = "bf16",
) -> np.uint32:
    """One output of the exact-weight tile with the exact Stage B: float32 bits of
    round_to_nearest_even(sum_r G_r * sig_r * 2^shift_r), an exact integer sum.

    Rails are BF16 or (``fmt="fp16"``) FP16 bits. The true output is that value times
    2^(exp_base - rail_scale_exp(fmt)) times the activations' scale, both powers of two
    applied by the host."""
    x = np.asarray(x_int, dtype=np.int64)
    rail, neg, active = decode_terms(
        np.asarray(codebook_words)[np.asarray(route_ids)], lanes, term_width(len(rails_bf16))
    )
    G = [0] * len(rails_bf16)
    for t in range(lanes):
        for i in np.nonzero(active[:, t])[0]:
            G[rail[i, t]] += -int(x[i]) if neg[i, t] else int(x[i])
    base = rail_exp_base(rails_bf16, fmt) if exp_base is None else exp_base
    acc = sum(g * sig << k for g, (sig, k) in zip(G, rail_parts(rails_bf16, base, fmt)))
    return np.uint32(int_to_f32_bits(acc))


def block_fixed(x, act_w: int = 32) -> tuple[np.ndarray, float]:
    """One activation vector as act_w-bit integers times one power-of-two scale
    (round to nearest) -- what the driver sends a BF16-weight card."""
    xf = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(xf)):
        raise ValueError("activations must be finite")
    m = float(np.max(np.abs(xf), initial=0.0))
    if m == 0.0:
        return np.zeros(xf.shape, dtype=np.int64), 1.0
    # floor(log2(m)) read from m's bits (frexp: m = f * 2^e, f in [0.5, 1)), not from a
    # float log2: the same scale on every machine, and m just below a power of two does not
    # round up to it
    scale = 2.0 ** (math.frexp(m)[1] - 1 + 1 - (act_w - 1))
    if scale == 0.0:
        # a vector of deep subnormals only (largest magnitude below 2^(act_w - 1076)): its
        # power of two is below float64's range, so x / scale would not be the exact quotient
        raise ValueError(f"activations too small for a block-fixed scale (largest magnitude {m!r})")
    top = 2 ** (act_w - 1) - 1
    return np.clip(np.rint(xf / scale), -top, top).astype(np.int64), float(scale)


def tile_rows(x_bf16, route_ids_2d, codebook_words, rails_bf16) -> np.ndarray:
    """Every row of a weight block: (rows, n) route ids -> (rows,) float32 bits."""
    return np.array(
        [tile_row(x_bf16, r, codebook_words, rails_bf16) for r in np.asarray(route_ids_2d)],
        dtype=np.uint32,
    )


__all__ = [
    "LANES",
    "bf16_bits_to_f32",
    "block_fixed",
    "decode_terms",
    "encode_terms",
    "exact_tile_row",
    "f32_to_bf16_bits",
    "fixed_tile_row",
    "int_to_f32_bits",
    "mul_f32",
    "RAIL_FORMATS",
    "rail_exp_base",
    "rail_parts",
    "rail_scale_exp",
    "term_width",
    "tile_row",
    "tile_rows",
]
