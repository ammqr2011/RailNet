"""The resident load's memory-lean paths give the old results exactly: the weight stream coded
a chunk of beats at a time (railnet/runtime/route_code.py) and the codebook index found by
counting and a table lookup instead of a sort (railnet/runtime/pcie.py: _codebook_index) --
what lets Gemma3 1B's 302 M-weight LM head load into card memory at 2.8 GB of host memory."""

from __future__ import annotations

import numpy as np
import pytest

from railnet.runtime import pcie, route_code


def _cases(rng, n=40):
    for _ in range(n):
        tiles = int(rng.choice([1, 2, 4, 6, 12]))
        rw = int(rng.integers(4, 16))
        sw = int(rng.integers(1, rw + 1))
        a = rng.integers(0, 1 << rw, size=(int(rng.integers(1, 60)), tiles))
        a[rng.random(a.shape) < 0.6] %= 1 << sw  # mostly short codes, as the driver orders them
        yield a, tiles, rw, sw


@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_chunked_streams_are_the_one_pass_streams(monkeypatch, chunk):
    rng = np.random.default_rng(chunk)
    cases = list(_cases(rng))
    whole = []
    for a, tiles, rw, sw in cases:
        ww = rw * tiles
        groups = [g for g in (1, 2, 3, 4) if tiles % g == 0 and ww % g == 0]
        whole.append(
            (
                route_code.encode_stream(a, tiles, rw, sw, ww),
                route_code.pack_beats(a, tiles, rw),
                [route_code.encode_groups(a, tiles, g, rw, sw, ww) for g in groups],
            )
        )
    monkeypatch.setattr(route_code, "_CHUNK_BEATS", chunk)
    for (a, tiles, rw, sw), (stream, packed, grouped) in zip(cases, whole):
        ww = rw * tiles
        words = route_code.encode_stream_words(a, tiles, rw, sw, ww)
        assert words.dtype == np.uint32 and words.shape == (len(stream), -(-ww // 32))
        assert route_code.word_ints(words) == stream
        assert route_code.word_ints(route_code.pack_beats_words(a, tiles, rw)) == packed
        groups = [g for g in (1, 2, 3, 4) if tiles % g == 0 and ww % g == 0]
        for g, want in zip(groups, grouped):
            got = route_code.encode_groups_words(a, tiles, g, rw, sw, ww)
            assert [route_code.word_ints(w) for w in got] == want


def test_word_ints_takes_ints_or_word_arrays():
    assert route_code.word_ints([1, 2**40]) == [1, 2**40]
    arr = np.array([[1, 2], [0xFFFFFFFF, 0]], dtype=np.uint32)
    assert route_code.word_ints(arr) == [1 | 2 << 32, 0xFFFFFFFF]


def _unique(ids, frequent_first):
    """load_resident's old codebook index: np.unique, then a stable frequency order."""
    used, local = np.unique(ids, return_inverse=True)
    local = local.reshape(ids.shape)
    if frequent_first:
        order = np.argsort(-np.bincount(local.reshape(-1), minlength=used.size), kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        used, local = used[order], rank[local]
    return used, local


@pytest.mark.parametrize("chunk", [5, 1 << 22])
def test_codebook_index_is_np_unique(monkeypatch, chunk):
    monkeypatch.setattr(pcie, "_LOOKUP_CHUNK", chunk)
    rng = np.random.default_rng(chunk)
    for _ in range(40):
        shape = (int(rng.integers(1, 9)), int(rng.integers(1, 30)))
        dtype = rng.choice([np.uint8, np.uint16, np.int32, np.int64])
        hi = {np.uint8: 200, np.uint16: 65535}.get(dtype, int(rng.choice([3, 300, 70000])))
        ids = rng.integers(0, int(rng.integers(1, hi + 1)), size=shape).astype(dtype)
        for frequent_first in (False, True):
            used, local = pcie._codebook_index(ids, frequent_first)
            want_used, want_local = _unique(ids, frequent_first)
            np.testing.assert_array_equal(used, want_used)
            np.testing.assert_array_equal(local, want_local)
            # unsigned, and room for one entry more (a two-lane card's empty entry)
            assert local.dtype.kind == "u" and used.size <= np.iinfo(local.dtype).max


def test_codebook_index_falls_back_to_a_sort():
    ids = np.array([[5, -3, 5], [1 << 30, 5, -3]])  # negative and huge ids: no lookup table
    for frequent_first in (False, True):
        used, local = pcie._codebook_index(ids, frequent_first)
        want_used, want_local = _unique(ids, frequent_first)
        np.testing.assert_array_equal(used, want_used)
        np.testing.assert_array_equal(local, want_local)
