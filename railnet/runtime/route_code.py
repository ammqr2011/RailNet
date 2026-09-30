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


def _words(bits: np.ndarray, word_w: int) -> list[int]:
    """A flat bit array, LSB first, as ``word_w``-bit words (the last one zero-padded)."""
    words_n = -(-bits.size // word_w)
    padded = np.zeros(words_n * word_w, dtype=np.uint8)
    padded[: bits.size] = bits
    rows = np.packbits(padded.reshape(words_n, word_w), axis=1, bitorder="little")
    return [int.from_bytes(r.tobytes(), "little") for r in rows]


def encode_stream(addresses, tiles: int, route_w: int, short_w: int, word_w: int) -> list[int]:
    """Pack ``addresses`` (inputs x tiles, codebook addresses, in stream order) into
    ``word_w``-bit words, LSB first: the golden encoder the driver uses."""
    values, lengths = _beat_items(addresses, tiles, route_w, short_w)
    bits = _bits(values, route_w)
    return _words(bits[np.arange(bits.shape[1]) < lengths[:, None]], word_w)


def encode_groups(
    addresses, tiles: int, groups: int, route_w: int, short_w: int, word_w: int
) -> list[list[int]]:
    """The coded stream of a card with one decoder per group of ``tiles // groups`` tiles:
    per group, its tiles' ids (columns ``g * gsize ...``) coded on their own, in lanes of
    ``word_w // groups`` bits, ``groups`` lanes per card word (lane c at bits
    [c * lane_w, (c + 1) * lane_w)). Returns each group's card words; the card fetches the
    groups' streams independently, so each is only as long as its own ids need."""
    a = np.asarray(addresses, dtype=np.int64)
    if tiles % groups or word_w % groups:
        raise ValueError(f"{tiles} tiles / {word_w}-bit words do not split into {groups} groups")
    if a.ndim != 2 or a.shape[1] != tiles:
        raise ValueError(f"addresses must be (beats, {tiles}), got {a.shape}")
    gsize, lane_w = tiles // groups, word_w // groups
    out = []
    for g in range(groups):
        lanes = encode_stream(a[:, g * gsize : (g + 1) * gsize], gsize, route_w, short_w, lane_w)
        lanes += [0] * (-len(lanes) % groups)
        out.append(
            [
                sum(lanes[i + c] << (c * lane_w) for c in range(groups))
                for i in range(0, len(lanes), groups)
            ]
        )
    return out


def pack_beats(addresses, tiles: int, route_w: int) -> list[int]:
    """The uncoded stream: one word per beat, tile t's address at bits [t*route_w, ...)."""
    a = np.asarray(addresses, dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != tiles:
        raise ValueError(f"addresses must be (beats, {tiles}), got {a.shape}")
    if a.size and (a.min() < 0 or a.max() >= (1 << route_w)):
        raise ValueError(f"addresses must be in [0, 2^{route_w})")
    return _words(_bits(a.reshape(-1), route_w)[:, :route_w].reshape(-1), tiles * route_w)


def stream_bits(addresses, short_w: int, route_w: int) -> int:
    """Bits of the encoded stream (before rounding up to whole words)."""
    a = np.asarray(addresses, dtype=np.int64)
    return int(a.size + np.where(a < (1 << short_w), short_w, route_w).sum())


__all__ = ["encode_groups", "encode_stream", "pack_beats", "stream_bits"]
