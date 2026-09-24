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
