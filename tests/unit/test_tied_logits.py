"""The LM head sums every logit in one defined order (LM head order version 1), so the
logits depend on nothing but the table and h: not the chunking, the thread count, the
BLAS build or the machine. The native kernel, the numpy reference and the definition
written out in plain Python floats must agree bit for bit -- NaN, infinities, signed
zeros and subnormals included -- in both 16-bit formats.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

import railnet.embedding as E
from railnet.embedding import (
    LOGITS_CHUNK_ROWS,
    _bits_to_f64,
    decode_into,
    lm_head_reference,
    tied_logits,
)


def _definition(rows: np.ndarray, h: np.ndarray, fmt: str) -> np.ndarray:
    """LM head order version 1, one Python float operation at a time."""
    vals = _bits_to_f64(rows, fmt)
    out = []
    for row in vals:
        p = [0.0] * 8
        for i, (e, x) in enumerate(zip(row.tolist(), h.tolist())):
            p[i % 8] = p[i % 8] + e * x
        out.append(((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7])))
    return np.array(out, dtype=np.float64)


def _table(rng, vocab, hidden, fmt, specials=True):
    vals = rng.standard_normal((vocab, hidden)) * 2.0 ** rng.integers(-20, 6, (vocab, hidden))
    if fmt == "bf16":
        rows = (vals.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
        pool = [0x0000, 0x8000, 0x7F80, 0xFF80, 0x7FC1, 0x7F81, 0x0001, 0x807F, 0x7F7F]
    else:
        with np.errstate(over="ignore"):
            rows = vals.astype(np.float16).view(np.uint16)
        pool = [0x0000, 0x8000, 0x7C00, 0xFC00, 0x7E01, 0x7C01, 0x0001, 0x83FF, 0x7BFF]
    if specials:  # in ~10% of the rows, one or two each: most logits stay finite
        for v in np.flatnonzero(rng.random(vocab) < 0.1):
            k = int(rng.integers(1, 3))
            rows[v, rng.integers(0, hidden, k)] = rng.choice(np.array(pool, dtype=np.uint16), k)
        # and small ordinary values everywhere: subnormal products, signed zeros
        tiny = rng.random(rows.shape) < 0.01
        rows[tiny] = rng.choice(np.array(pool[:2] + pool[6:8], dtype=np.uint16), int(tiny.sum()))
    return rows


def _h(rng, hidden, specials=True):
    h = rng.standard_normal(hidden) * 2.0 ** rng.integers(-10, 10, hidden)
    if specials and hidden > 4:
        h[rng.integers(0, hidden, 2)] = [0.0, -0.0]
    return h


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def _same(a, b) -> bool:
    """Bit for bit, except that a NaN matches any NaN: IEEE 754 leaves the sign and
    payload a NaN result carries to the hardware (and C lets a compiler swap the
    operands of an add), so no two implementations can promise them."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    return bool(np.array_equal(na, nb) and np.array_equal(_bits(a[~na]), _bits(b[~nb])))


def _native_or_skip():
    if E._native_lm_head() is None:
        pytest.skip("native library not buildable here")
    return E._native_lm_head()


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("vocab,hidden", [(1, 7), (5, 8), (9, 53), (37, 64), (6, 1)])
def test_reference_is_the_definition(fmt, vocab, hidden):
    rng = np.random.default_rng(vocab * 100 + hidden)
    rows, h = _table(rng, vocab, hidden, fmt), _h(rng, hidden)
    with np.errstate(invalid="ignore", over="ignore"):
        want = _definition(rows, h, fmt)
    for chunk in (1, 3, LOGITS_CHUNK_ROWS):
        assert _same(lm_head_reference(rows, h, fmt, chunk), want)


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("vocab,hidden", [(1, 7), (4, 8), (7, 53), (257, 1152), (1030, 96)])
def test_native_kernel_equals_the_reference(fmt, vocab, hidden):
    """Specials in the table and in h (NaNs, infinities, 0 x Inf, subnormals, signed
    zeros), a hidden size that is not a multiple of 8, vocab not a multiple of the 4-row
    block. Non-NaN logits bit for bit; NaN in the same places."""
    _native_or_skip()
    rng = np.random.default_rng(vocab + hidden)
    rows, h = _table(rng, vocab, hidden, fmt), _h(rng, hidden)
    got = tied_logits(rows, h, fmt=fmt)
    want = lm_head_reference(rows, h, fmt)
    assert _same(got, want)
    if vocab >= 37:
        assert np.isfinite(want).mean() > 0.7, "most logits should test ordinary arithmetic"
    h[rng.integers(0, hidden)] = np.inf  # now 0 x Inf and Inf - Inf in every row
    assert _same(tied_logits(rows, h, fmt=fmt), lm_head_reference(rows, h, fmt))


def test_thread_count_chunking_and_layout_do_not_change_the_logits():
    fn = _native_or_skip()
    rng = np.random.default_rng(3)
    rows, h = _table(rng, 3001, 160, "bf16", specials=False), _h(rng, 160)
    base = tied_logits(rows, h)
    for threads in (1, 2, 3, 8):
        out = np.empty(rows.shape[0])
        table = E._decode_table("bf16")
        st = fn(
            rows.ctypes.data,
            rows.shape[0],
            160,
            0,
            table.ctypes.data,
            h.ctypes.data,
            out.ctypes.data,
            threads,
        )
        assert st == 0 and np.array_equal(_bits(out), _bits(base))
    strided = np.asfortranarray(rows)
    assert np.array_equal(_bits(tied_logits(strided, h, 100)), _bits(base))
    assert np.array_equal(_bits(lm_head_reference(rows, h, "bf16", 7)), _bits(base))


def test_the_logits_are_the_product_up_to_rounding():
    rng = np.random.default_rng(4)
    rows, h = _table(rng, 500, 1152, "bf16", specials=False), _h(rng, 1152, specials=False)
    np.testing.assert_allclose(
        tied_logits(rows, h), _bits_to_f64(rows) @ h, rtol=1e-10, atol=1e-300
    )


def test_tied_logits_decodes_the_high_bf16_bits():
    # 0xBF80 is -1.0 and 0x4000 is 2.0: a 16-bit shift loop would zero them.
    rows = np.array([[0xBF80, 0x4000]], dtype=np.uint16)
    assert tied_logits(rows, np.array([3.0, 5.0])).tolist() == [7.0]


def test_kernel_rejects_bad_arguments():
    fn = _native_or_skip()
    rows = np.zeros((2, 8), dtype=np.uint16)
    h, out = np.zeros(8), np.zeros(2)
    P = ctypes.c_void_p
    assert fn(rows.ctypes.data, 2, 8, 2, None, h.ctypes.data, out.ctypes.data, 0) == -2  # fmt
    assert fn(rows.ctypes.data, 2, 0, 0, None, h.ctypes.data, out.ctypes.data, 0) == -2
    assert fn(rows.ctypes.data, 2, 8, 1, None, h.ctypes.data, out.ctypes.data, 0) == -1  # table
    assert fn(P(None), 2, 8, 0, None, h.ctypes.data, out.ctypes.data, 0) == -1
    with pytest.raises(ValueError):
        tied_logits(rows, np.zeros(7))


# The table decode that _bits_to_f64 uses for large arrays (the dense reference backend).


def _lut_or_skip():
    if E._native_lut_decoder() is None:
        pytest.skip("native library not buildable here")


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_native_decode_equals_numpy_on_every_pattern(fmt):
    """Every 16-bit pattern (NaNs, infinities, subnormals, signed zeros), shuffled and
    repeated past the native threshold, decodes to numpy's exact float64 bits."""
    _lut_or_skip()
    rng = np.random.default_rng(0)
    bits = rng.permutation(np.tile(np.arange(1 << 16, dtype=np.uint32), 3)).astype(np.uint16)
    bits = np.concatenate([bits, bits[:5]])  # not a multiple of the native block
    out = np.full(bits.size, np.nan)
    decode_into(bits, out, fmt)
    want = E._bits_to_f64_numpy(bits, fmt)
    assert np.array_equal(out.view(np.uint64), want.view(np.uint64))
    m = bits.size // 7 * 7
    got = _bits_to_f64(bits[:m].reshape(-1, 7), fmt)  # 2-D, through the public helper
    assert np.array_equal(got.view(np.uint64), want[:m].reshape(-1, 7).view(np.uint64))
