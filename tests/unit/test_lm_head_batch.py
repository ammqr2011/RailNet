"""The LM head for several hidden vectors at once equals the single-vector LM head bit for bit."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.embedding import (
    _native_lm_head_batch,
    lm_head_reference,
    tied_logits,
    tied_logits_rows,
)


def _patterns(rng, shape, fmt):
    w = rng.integers(0, 1 << 16, shape).astype(np.uint16)
    if fmt == "bf16":
        return np.where(((w >> 7) & 0xFF) == 0xFF, w & 0x807F, w).astype(np.uint16)
    return np.where(((w >> 10) & 0x1F) == 0x1F, w & 0x83FF, w).astype(np.uint16)


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("vocab,hidden", [(37, 19), (1003, 1152), (5, 8), (4, 16)])
def test_rows_at_once_equal_one_at_a_time(fmt, vocab, hidden):
    rng = np.random.default_rng(vocab + hidden)
    rows = _patterns(rng, (vocab, hidden), fmt)
    hs = rng.standard_normal((5, hidden)) * 2.0 ** rng.integers(-20, 20, (5, 1))
    got = tied_logits_rows(rows, hs, fmt=fmt)
    assert got.shape == (5, vocab)
    for j in range(5):
        np.testing.assert_array_equal(got[j], tied_logits(rows, hs[j], fmt=fmt))
        np.testing.assert_array_equal(got[j], lm_head_reference(rows, hs[j], fmt))


def test_the_batch_kernel_is_built():
    """The native library exports the batched LM head (CI builds it)."""
    assert _native_lm_head_batch() is not None
