"""Tests for railnet.artifacts.route_packing -- the bit-packed compact route
index prototype (see research/experiments/17_compact_route_indexing.py and
docs/research/route_table_compression.md for why this exists).

These prove the pack/unpack round-trip is exactly lossless -- the whole
point is that this is pure storage re-encoding with zero effect on routing
semantics, so any mismatch here would be a real correctness bug, not a
tolerable approximation.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.artifacts.route_packing import (
    bits_for,
    compact_remap,
    pack_route_ids,
    unpack_route_ids,
)


def test_bits_for():
    assert bits_for(1) == 1
    assert bits_for(2) == 1
    assert bits_for(3) == 2
    assert bits_for(256) == 8
    assert bits_for(257) == 9
    assert bits_for(4756) == 13  # matches the measured Gemma3 1B down_proj tensor


def test_compact_remap_round_trip():
    rng = np.random.default_rng(0)
    raw = rng.choice([5, 300, 65000, 42, 7], size=1000)
    compact, table = compact_remap(raw)
    assert compact.min() == 0
    assert compact.max() == len(table) - 1
    # table[compact] must reconstruct the original raw ids exactly
    np.testing.assert_array_equal(table[compact], raw)


@pytest.mark.parametrize("dtype", [np.uint16, np.uint8, np.int16])  # int16: the sort path
def test_compact_remap_lookup_path_equals_unique(dtype, monkeypatch):
    """The 8/16-bit lookup path (chunked; small chunks here) gives np.unique's result."""
    import railnet.artifacts.route_packing as rp

    monkeypatch.setattr(rp, "_REMAP_CHUNK", 7)
    rng = np.random.default_rng(1)
    info = np.iinfo(dtype)
    raw = rng.integers(info.min, info.max, size=1001, endpoint=True).astype(dtype)
    compact, table = compact_remap(raw)
    want_table, want_inverse = np.unique(raw, return_inverse=True)
    assert table.dtype == want_table.dtype and compact.dtype == np.int64
    np.testing.assert_array_equal(table, want_table)
    np.testing.assert_array_equal(compact, want_inverse.reshape(-1))


@pytest.mark.parametrize("bit_width", [1, 3, 8, 13])
def test_pack_in_chunks_equals_one_pass(bit_width, monkeypatch):
    """Chunked packing is byte for byte the whole array's packbits."""
    import railnet.artifacts.route_packing as rp

    rng = np.random.default_rng(bit_width)
    compact = rng.integers(0, 1 << bit_width, size=1003)
    shifts = np.arange(bit_width - 1, -1, -1, dtype=np.uint32)
    whole = np.packbits(
        ((compact.astype(np.uint32)[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    )
    monkeypatch.setattr(rp, "_PACK_CHUNK", 16)
    packed, bw, count = pack_route_ids(compact, bit_width=bit_width)
    assert (bw, count) == (bit_width, compact.size)
    assert packed == whole.tobytes()
    np.testing.assert_array_equal(unpack_route_ids(packed, bw, count), compact)


@pytest.mark.parametrize("bit_width", [1, 2, 3, 7, 8, 9, 13, 16])
def test_pack_unpack_round_trip_exact(bit_width):
    rng = np.random.default_rng(bit_width)
    n = 5000
    compact = rng.integers(0, 1 << bit_width, size=n)
    packed, bw, count = pack_route_ids(compact, bit_width=bit_width)
    assert bw == bit_width
    assert count == n
    recovered = unpack_route_ids(packed, bw, count)
    np.testing.assert_array_equal(recovered, compact)


def test_pack_unpack_round_trip_inferred_bit_width():
    rng = np.random.default_rng(42)
    compact = rng.integers(0, 4756, size=294912)  # real k_proj-sized tensor
    packed, bw, count = pack_route_ids(compact)
    assert bw == 13
    recovered = unpack_route_ids(packed, bw, count)
    np.testing.assert_array_equal(recovered, compact)


def test_pack_rejects_values_exceeding_bit_width():
    with pytest.raises(ValueError):
        pack_route_ids(np.array([0, 1, 2, 300]), bit_width=8)


def test_empty_array():
    packed, bw, count = pack_route_ids(np.array([], dtype=np.uint32), bit_width=4)
    assert count == 0
    recovered = unpack_route_ids(packed, bw, count)
    assert recovered.size == 0


def test_packed_size_matches_theoretical_bit_count():
    # 5000 elements at 13 bits = 65000 bits = 8125 bytes exactly
    rng = np.random.default_rng(1)
    compact = rng.integers(0, 1 << 13, size=5000)
    packed, bw, count = pack_route_ids(compact, bit_width=13)
    assert len(packed) == (5000 * 13 + 7) // 8


def test_full_pipeline_matches_measured_compression_direction():
    """End-to-end sanity: remap + pack should be smaller than a plain
    uint16-per-element encoding once there are meaningfully fewer unique
    values than 65536, matching the real ~19-25% savings measured on
    Gemma3 1B tensors."""
    rng = np.random.default_rng(7)
    raw = rng.integers(0, 65536, size=294912)
    # Force a realistic unique-value count like a real BF16 tensor (~2700-4800)
    raw = raw % 2774
    compact, table = compact_remap(raw)
    packed, bw, count = pack_route_ids(compact)

    dense_uint16_bytes = raw.size * 2
    packed_bytes = len(packed) + table.size * 2  # + table to recover raw ids
    assert packed_bytes < dense_uint16_bytes
    savings_pct = 100 * (1 - packed_bytes / dense_uint16_bytes)
    assert savings_pct > 15  # matches the ~18-25% measured range


@pytest.mark.parametrize("bit_width", list(range(1, 26)))
def test_fast_unpack_equals_the_bitwise_reference(bit_width, monkeypatch):
    """The gather-and-shift unpacker returns exactly what the bit-by-bit one does, for
    every width it handles, counts that end mid-byte, and across chunk boundaries."""
    import railnet.artifacts.route_packing as rp

    monkeypatch.setattr(rp, "_UNPACK_CHUNK", 3)  # many chunks of 3 rows (24 ids)
    rng = np.random.default_rng(bit_width)
    for count in (1, 7, 8, 9, 100, 1001):
        ids = rng.integers(0, 1 << bit_width, count, dtype=np.int64)
        ids[0] = (1 << bit_width) - 1  # all ones
        packed, width, n = rp.pack_route_ids(ids, bit_width)
        assert (width, n) == (bit_width, count)
        ref = rp._unpack_route_ids_bitwise(packed, bit_width, count)
        np.testing.assert_array_equal(ref, ids)
        engines = ["numpy"] + (["numba"] if rp._numba_unpacker() is not None else [])
        engines += ["native"] if rp._native_unpacker() is not None else []
        dtypes = (np.int64, np.int32) + ((np.uint16,) if bit_width <= 16 else ())
        for engine in engines:
            for dtype in dtypes:
                if dtype is np.uint16 and engine != "native":
                    continue
                got = rp.unpack_route_ids(packed, bit_width, count, dtype=dtype, engine=engine)
                assert got.dtype == dtype
                np.testing.assert_array_equal(got, ids, err_msg=engine)
            # exactly the bytes the ids need, no slack: the last ids end at the buffer's end
            exact = np.frombuffer(packed, dtype=np.uint8)[: (count * bit_width + 7) // 8]
            got = rp.unpack_route_ids(exact.copy(), bit_width, count, engine=engine)
            np.testing.assert_array_equal(got, ids, err_msg=engine)


def test_native_unpacker_threads_and_bad_arguments():
    import railnet.artifacts.route_packing as rp

    native = rp._native_unpacker()
    if native is None:
        pytest.skip("native library not buildable here")
    rng = np.random.default_rng(7)
    ids = rng.integers(0, 1 << 13, 300_001, dtype=np.int64)  # several parallel blocks
    packed, width, n = rp.pack_route_ids(ids, 13)
    buf = np.frombuffer(packed, dtype=np.uint8)
    for threads in (1, 2, 3, 8):
        out = np.empty(n, dtype=np.uint16)
        assert native(buf.ctypes.data, buf.size, 13, n, 2, out.ctypes.data, threads) == 0
        np.testing.assert_array_equal(out, ids)
    out = np.empty(n, dtype=np.int64)
    assert native(buf.ctypes.data, buf.size, 26, n, 8, out.ctypes.data, 0) == -2  # width
    assert native(buf.ctypes.data, buf.size, 17, n, 2, out.ctypes.data, 0) == -2  # uint16
    assert native(buf.ctypes.data, buf.size - 1, 13, n, 8, out.ctypes.data, 0) == -2  # short
    assert native(buf.ctypes.data, buf.size, 13, n, 3, out.ctypes.data, 0) == -2
    with pytest.raises(ValueError):
        rp.unpack_route_ids(packed, 13, n, dtype=np.int16, engine="native")
