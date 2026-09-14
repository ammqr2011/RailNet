"""Codec unit testleri: deterministik girdiler, sabit seed, açik dtype."""

import numpy as np
import pytest

import ml_dtypes  # noqa: F401  registers bfloat16

from railnet_super_rail.codecs import (
    decode_candidate,
    encode_best,
    encode_bitplane_rle,
    encode_dictionary,
    encode_raw,
    encode_xor_rle,
    should_use_small_path,
)
from railnet_super_rail.bit_utils import as_contiguous_bytes


def _bf16(arr):
    return np.asarray(arr, dtype=ml_dtypes.bfloat16)


def test_raw_roundtrip_bfloat16():
    rng = np.random.default_rng(1234)
    blk = _bf16(rng.standard_normal(1024))
    enc = encode_raw(blk)
    dec = decode_candidate(enc, blk.dtype, blk.shape)
    assert as_contiguous_bytes(dec) == as_contiguous_bytes(blk)


@pytest.mark.parametrize("encoder", [encode_dictionary, encode_xor_rle, encode_bitplane_rle])
def test_codec_roundtrips_include_repeats_and_random(encoder):
    rng = np.random.default_rng(7)
    repeated = _bf16(np.tile([1.5, -0.0, 3.25], 500))  # dictionary/xor dostu
    noisy = _bf16(rng.standard_normal(1500))  # yuksek entropi
    for blk in (repeated, noisy):
        enc = encoder(np.ascontiguousarray(blk))
        dec = decode_candidate(enc, blk.dtype, blk.shape)
        assert as_contiguous_bytes(dec) == as_contiguous_bytes(blk)


def test_encode_best_picks_smallest_valid():
    rng = np.random.default_rng(99)
    blk = _bf16(rng.standard_normal(2048))
    best = encode_best(blk)
    assert best["encoded_bytes"] == len(best["payload"])
    assert best["encoded_bytes"] == min(best["candidate_sizes"].values())
    dec = decode_candidate(best, blk.dtype, blk.shape)
    assert as_contiguous_bytes(dec) == as_contiguous_bytes(blk)


def test_small_tensor_path():
    assert should_use_small_path(512) is True
    assert should_use_small_path(4096) is False
    blk = _bf16(np.ones(256))  # 512 byte
    best = encode_best(blk, small_raw_only=True)
    assert best["name"] == "raw"
    dec = decode_candidate(best, blk.dtype, blk.shape)
    assert as_contiguous_bytes(dec) == as_contiguous_bytes(blk)
