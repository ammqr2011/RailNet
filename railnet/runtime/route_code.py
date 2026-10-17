"""The two-level route-id code of the resident card's weight stream (the encoder).

Each route id -- a codebook address -- is short (``short_w`` bits) when it is below
2^short_w (the driver puts a layer's most frequent routes at the lowest addresses), else
long (``route_w`` bits). One beat -- for one input, every tile's id -- is the ``tiles`` flag
bits first (1: that tile's id is long), then the ids in tile order; LSB first, one
continuous stream per layer. With the flags first, where each id starts is a prefix count
of the flags, not a chain through the ids before it, so a card with many tiles decodes a
beat per cycle in a few logic levels (hardware/rtl/route_code.py: RouteCodeDecoder).
"""

from __future__ import annotations

import numpy as np


def _beat_items(addresses, tiles: int, route_w: int, short_w: int):
    """Per beat: ``tiles`` flag bits, then the ids -- as (values, lengths), stream order."""
    a = np.asarray(addresses, dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != tiles:
        raise ValueError(f"addresses must be (beats, {tiles}), got {a.shape}")
    if a.size and (a.min() < 0 or a.max() >= (1 << route_w)):
        raise ValueError(f"addresses must be in [0, 2^{route_w})")
    long = a >= (1 << short_w)
    values = np.concatenate([long.astype(np.int64), a], axis=1).reshape(-1)
    lengths = np.concatenate([np.ones_like(a), np.where(long, route_w, short_w)], axis=1).reshape(
        -1
    )
    return values, lengths


def _bits(values: np.ndarray, width: int) -> np.ndarray:
    """(n, >= width) uint8: each value's bits, LSB first."""
    nbytes = 2 if width <= 16 else 4 if width <= 32 else 8
    le = values.astype(f"<u{nbytes}")
    return np.unpackbits(le.view(np.uint8).reshape(values.size, -1), axis=1, bitorder="little")


_CHUNK_BEATS = 1 << 18  # beats coded at a time: a layer's stream never sits in memory as bits


def _rows_u32(bits: np.ndarray, width: int) -> np.ndarray:
    """(k, width) bit rows, LSB first, as (k, ceil(width / 32)) uint32 words."""
    nu = -(-width // 32)
    padded = np.zeros((bits.shape[0], nu * 32), dtype=np.uint8)
    padded[:, :width] = bits
    return np.packbits(padded, axis=1, bitorder="little").view("<u4").astype(np.uint32)


def word_ints(words) -> list[int]:
    """A stream's words as Python ints: a (k, n) uint32 array (word ``i`` = row ``i``, its
    least significant 32 bits first) or anything already iterable as ints."""
    if isinstance(words, np.ndarray) and words.ndim == 2:
        return [int.from_bytes(r.tobytes(), "little") for r in words.astype("<u4")]
    return [int(w) for w in words]


def _stream_rows(a: np.ndarray, tiles: int, route_w: int, short_w: int, word_w: int):
    """The coded stream of ``a`` as (k, word_w) bit rows, a chunk of beats at a time; the
    last row zero-padded."""
    carry = np.zeros(0, dtype=np.uint8)
    for s in range(0, a.shape[0], _CHUNK_BEATS):
        values, lengths = _beat_items(a[s : s + _CHUNK_BEATS], tiles, route_w, short_w)
        bits = _bits(values, route_w)
        bits = np.concatenate([carry, bits[np.arange(bits.shape[1]) < lengths[:, None]]])
        full = bits.size - bits.size % word_w
        if full:
            yield bits[:full].reshape(-1, word_w)
        carry = bits[full:]
    if carry.size:
        row = np.zeros((1, word_w), dtype=np.uint8)
        row[0, : carry.size] = carry
        yield row


def _check(a: np.ndarray, tiles: int) -> None:
    if a.ndim != 2 or a.shape[1] != tiles:
        raise ValueError(f"addresses must be (beats, {tiles}), got {a.shape}")


def encode_stream_words(
    addresses, tiles: int, route_w: int, short_w: int, word_w: int
) -> np.ndarray:
    """``encode_stream``'s words as a (k, ceil(word_w / 32)) uint32 array."""
    a = np.asarray(addresses)
    _check(a, tiles)
    rows = [_rows_u32(r, word_w) for r in _stream_rows(a, tiles, route_w, short_w, word_w)]
    return np.concatenate(rows) if rows else np.zeros((0, -(-word_w // 32)), dtype=np.uint32)


def encode_stream(addresses, tiles: int, route_w: int, short_w: int, word_w: int) -> list[int]:
    """Pack ``addresses`` (inputs x tiles, codebook addresses, in stream order) into
    ``word_w``-bit words, LSB first: the golden encoder the driver uses."""
    return word_ints(encode_stream_words(addresses, tiles, route_w, short_w, word_w))


def encode_groups_words(
    addresses, tiles: int, groups: int, route_w: int, short_w: int, word_w: int
) -> list[np.ndarray]:
    """``encode_groups``' streams, each as a (k, ceil(word_w / 32)) uint32 array."""
    a = np.asarray(addresses)
    if tiles % groups or word_w % groups:
        raise ValueError(f"{tiles} tiles / {word_w}-bit words do not split into {groups} groups")
    _check(a, tiles)
    gsize, lane_w = tiles // groups, word_w // groups
    out = []
    for g in range(groups):
        # ``groups`` lanes after one another are one card word's bits, lane 0 lowest
        carry = np.zeros((0, lane_w), dtype=np.uint8)
        words = []
        for rows in _stream_rows(a[:, g * gsize : (g + 1) * gsize], gsize, route_w, short_w,
                                 lane_w):  # fmt: skip
            rows = np.concatenate([carry, rows])
            full = rows.shape[0] - rows.shape[0] % groups
            words.append(_rows_u32(rows[:full].reshape(-1, word_w), word_w))
            carry = rows[full:]
        if carry.shape[0]:
            last = np.zeros((groups, lane_w), dtype=np.uint8)
            last[: carry.shape[0]] = carry
            words.append(_rows_u32(last.reshape(1, word_w), word_w))
        out.append(
            np.concatenate(words) if words else np.zeros((0, -(-word_w // 32)), dtype=np.uint32)
        )
    return out


def encode_groups(
    addresses, tiles: int, groups: int, route_w: int, short_w: int, word_w: int
) -> list[list[int]]:
    """The coded stream of a card with one decoder per group of ``tiles // groups`` tiles:
    per group, its tiles' ids (columns ``g * gsize ...``) coded on their own, in lanes of
    ``word_w // groups`` bits, ``groups`` lanes per card word (lane c at bits
    [c * lane_w, (c + 1) * lane_w)). Returns each group's card words; the card fetches the
    groups' streams independently, so each is only as long as its own ids need."""
    return [
        word_ints(w)
        for w in encode_groups_words(addresses, tiles, groups, route_w, short_w, word_w)
    ]


def pack_beats_words(addresses, tiles: int, route_w: int) -> np.ndarray:
    """``pack_beats``' words as a (beats, ceil(tiles * route_w / 32)) uint32 array."""
    a = np.asarray(addresses)
    _check(a, tiles)
    if a.size and (a.min() < 0 or a.max() >= (1 << route_w)):
        raise ValueError(f"addresses must be in [0, 2^{route_w})")
    width = tiles * route_w
    rows = [
        _rows_u32(_bits(c.reshape(-1), route_w)[:, :route_w].reshape(c.shape[0], width), width)
        for c in (a[s : s + _CHUNK_BEATS] for s in range(0, a.shape[0], _CHUNK_BEATS))
    ]
    return np.concatenate(rows) if rows else np.zeros((0, -(-width // 32)), dtype=np.uint32)


def pack_beats(addresses, tiles: int, route_w: int) -> list[int]:
    """The uncoded stream: one word per beat, tile t's address at bits [t*route_w, ...)."""
    return word_ints(pack_beats_words(addresses, tiles, route_w))


def stream_bits(addresses, short_w: int, route_w: int) -> int:
    """Bits of the encoded stream (before rounding up to whole words)."""
    a = np.asarray(addresses, dtype=np.int64)
    return int(a.size + np.where(a < (1 << short_w), short_w, route_w).sum())


__all__ = [
    "encode_groups",
    "encode_groups_words",
    "encode_stream",
    "encode_stream_words",
    "pack_beats",
    "pack_beats_words",
    "stream_bits",
    "word_ints",
]
