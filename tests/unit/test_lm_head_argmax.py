"""The LM head's token from its int8 copy (railnet/embedding.py: Q8ArgmaxHead) is the full
LM head's argmax -- the first index on a tie -- whatever the table, the vector or its scale.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.embedding import Q8ArgmaxHead, _native_q8, q8_argmax_rows, tied_logits
from railnet.runtime.bf16_tile_model import f32_to_bf16_bits

pytestmark = pytest.mark.skipif(_native_q8() is None, reason="needs the native library")


def _table(rng, vocab, hidden, sd=0.05):
    return f32_to_bf16_bits((rng.standard_normal((vocab, hidden)) * sd).astype(np.float32))


def _want(rows, hs, fmt="bf16"):
    return np.array([int(np.argmax(tied_logits(rows, h, fmt=fmt))) for h in hs])


@pytest.mark.parametrize("hidden", [16, 67, 1152])
def test_the_token_is_the_full_lm_heads(hidden):
    rng = np.random.default_rng(hidden)
    rows = _table(rng, 3000, hidden)
    head = Q8ArgmaxHead(rows)
    for scale in (1e-30, 1e-3, 1.0, 1e4):
        hs = rng.standard_normal((18, hidden)) * scale
        np.testing.assert_array_equal(head.argmax_rows(hs), _want(rows, hs))
    # the bound keeps a few rows, not the vocabulary
    assert head.stats["max_candidates"] < 300


def test_ties_go_to_the_first_index():
    rng = np.random.default_rng(1)
    rows = _table(rng, 2000, 64)
    rows[1500] = rows[700] = rows[40]  # identical rows: identical logits
    rows[3] = 0
    head = Q8ArgmaxHead(rows)
    h = (rows[40].astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    assert head.argmax_rows(h[None])[0] == 40 == _want(rows, h[None])[0]
    zero = np.zeros((1, 64))  # every logit 0: row 0
    assert head.argmax_rows(zero)[0] == 0 == _want(rows, zero)[0]


def test_logits_closer_than_the_int8_copy_can_tell():
    """Two rows whose logits differ in the last bits of a BF16 weight: the int8 copy rounds
    them alike, the bound keeps both, the exact pass picks the right one."""
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((500, 128)) * 0.01).astype(np.float32)
    w[100] = w[200] = 0.02
    rows = f32_to_bf16_bits(w)
    rows[200, 7] += 1  # one BF16 step above in one weight
    head = Q8ArgmaxHead(rows)
    h = np.ones((1, 128))
    assert head.argmax_rows(h)[0] == 200 == _want(rows, h)[0]
    assert head.argmax_rows(-h)[0] == _want(rows, -h)[0]


def test_fp16_tables_and_non_finite_vectors():
    rng = np.random.default_rng(3)
    rows = (rng.standard_normal((1000, 32)) * 0.05).astype(np.float16).view(np.uint16)
    head = Q8ArgmaxHead(rows, fmt="fp16")
    hs = rng.standard_normal((6, 32))
    hs[2, 5] = np.nan
    hs[4, 0] = np.inf
    np.testing.assert_array_equal(head.argmax_rows(hs), _want(rows, hs, "fp16"))


def test_a_lookup_builds_its_head_in_the_background_and_answers_meanwhile(monkeypatch):
    from railnet.artifacts.rnmodel import _ArrayRowLookup

    rng = np.random.default_rng(4)
    rows = _table(rng, 4000, 96)
    hs = rng.standard_normal((5, 96))
    lookup = _ArrayRowLookup("embed", rows)
    first = lookup.argmax_rows(hs)  # the full logits while the head builds
    np.testing.assert_array_equal(first, _want(rows, hs))
    np.testing.assert_array_equal(q8_argmax_rows(lookup, hs, wait=True), _want(rows, hs))
    assert lookup._q8_state["head"].stats["calls"] == 5
    lookup.close()

    monkeypatch.setenv("RAILNET_LM_HEAD_Q8", "0")  # off: the full logits only
    off = _ArrayRowLookup("embed", rows)
    np.testing.assert_array_equal(q8_argmax_rows(off, hs, wait=True), _want(rows, hs))
    assert off._q8_state is None if hasattr(off, "_q8_state") else True
