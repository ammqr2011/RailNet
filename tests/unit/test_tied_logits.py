"""The buffered LM head must return exactly what the plain chunked product did."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.embedding import LOGITS_CHUNK_ROWS, _bits_to_f64, tied_logits


def _reference(rows, h, chunk):
    out = np.empty(rows.shape[0], dtype=np.float64)
    for s in range(0, rows.shape[0], chunk):
        out[s : s + chunk] = _bits_to_f64(rows[s : s + chunk]) @ h
    return out


@pytest.mark.parametrize("vocab,chunk", [(5000, 1024), (4096, 1024), (700, 1024), (3000, 1)])
def test_tied_logits_is_bit_identical_to_the_plain_chunked_product(vocab, chunk):
    rng = np.random.default_rng(vocab)
    # Real BF16 patterns: random floats rounded to their top 16 bits, both signs.
    f32 = (rng.standard_normal((vocab, 48)) * 0.05).astype(np.float32)
    rows = (f32.view(np.uint32) >> 16).astype(np.uint16)
    h = rng.standard_normal(48) * 7.0

    got = tied_logits(rows, h, chunk)
    want = _reference(rows, h, chunk)
    assert got.view(np.uint64).tolist() == want.view(np.uint64).tolist()


def test_tied_logits_decodes_the_high_bf16_bits():
    # 0xBF80 is -1.0 and 0x4000 is 2.0: a 16-bit shift loop would zero them.
    rows = np.array([[0xBF80, 0x4000]], dtype=np.uint16)
    assert tied_logits(rows, np.array([3.0, 5.0])).tolist() == [7.0]


def test_default_chunk_is_the_recorded_one():
    # Changing it changes low-order logit bits (BLAS blocking), see embedding.py.
    assert LOGITS_CHUNK_ROWS == 32768


def _native_or_skip():
    import railnet.embedding as E

    if E._native_lut_decoder() is None:
        pytest.skip("native library not buildable here")
    return E


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_native_decode_equals_numpy_on_every_pattern(fmt):
    """Every 16-bit pattern (NaNs, infinities, subnormals, signed zeros), shuffled and
    repeated past the native threshold, decodes to numpy's exact float64 bits."""
    E = _native_or_skip()
    rng = np.random.default_rng(0)
    bits = rng.permutation(np.tile(np.arange(1 << 16, dtype=np.uint32), 3)).astype(np.uint16)
    bits = np.concatenate([bits, bits[:5]])  # not a multiple of the native block
    out = np.full(bits.size, np.nan)
    E.decode_into(bits, out, fmt)
    want = E._bits_to_f64_numpy(bits, fmt)
    assert np.array_equal(out.view(np.uint64), want.view(np.uint64))
    m = bits.size // 7 * 7
    got = E._bits_to_f64(bits[:m].reshape(-1, 7), fmt)  # 2-D, through the public helper
    assert np.array_equal(got.view(np.uint64), want[:m].reshape(-1, 7).view(np.uint64))


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_lm_head_bits_do_not_depend_on_the_native_decode(fmt, monkeypatch):
    """Chunks above the native threshold (1024 x 96 values), a partial last chunk, and a
    non-contiguous table: the same logits with the native decode and with numpy."""
    E = _native_or_skip()
    rng = np.random.default_rng(5)
    vals = rng.standard_normal((2500, 96)) * 0.05
    if fmt == "bf16":
        rows = (vals.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    else:
        rows = vals.astype(np.float16).view(np.uint16)
    h = rng.standard_normal(96) * 3.0
    native = tied_logits(rows, h, 1024, fmt)
    strided = tied_logits(np.asfortranarray(rows), h, 1024, fmt)
    monkeypatch.setattr(E, "_native_fn", None)
    reference = tied_logits(rows, h, 1024, fmt)
    assert native.view(np.uint64).tolist() == reference.view(np.uint64).tolist()
    assert strided.view(np.uint64).tolist() == reference.view(np.uint64).tolist()
    assert reference.view(np.uint64).tolist() == _reference_fmt(rows, h, 1024, fmt).tolist()


def _reference_fmt(rows, h, chunk, fmt):
    import railnet.embedding as E

    out = np.empty(rows.shape[0], dtype=np.float64)
    for s in range(0, rows.shape[0], chunk):
        out[s : s + chunk] = E._bits_to_f64_numpy(rows[s : s + chunk], fmt) @ h
    return out.view(np.uint64)
