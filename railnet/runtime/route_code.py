"""The two-level route-id code of the resident card's weight stream (the encoder).

Each route id -- a codebook address -- goes as ``0`` + ``short_w`` bits when it is below
2^short_w (the driver puts a layer's most frequent routes at the lowest addresses), else as
``1`` + ``route_w`` bits; LSB first, one continuous stream per layer, for every input the
codes of all tiles in tile order. hardware/rtl/route_code.py: RouteCodeDecoder turns it back
into one beat of route ids per cycle on the card.
"""

from __future__ import annotations

import numpy as np


def _codes(addresses, tiles: int, route_w: int, short_w: int):
    a = np.asarray(addresses, dtype=np.int64)
    if a.ndim != 2 or a.shape[1] != tiles:
        raise ValueError(f"addresses must be (beats, {tiles}), got {a.shape}")
    a = a.reshape(-1)  # stream order: beat by beat, tile by tile
    if a.size and (a.min() < 0 or a.max() >= (1 << route_w)):
        raise ValueError(f"addresses must be in [0, 2^{route_w})")
    long = a >= (1 << short_w)
    return (a << 1) | long, np.where(long, 1 + route_w, 1 + short_w)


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
    code, length = _codes(addresses, tiles, route_w, short_w)
    bits = _bits(code, 1 + route_w)
    return _words(bits[np.arange(bits.shape[1]) < length[:, None]], word_w)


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


__all__ = ["encode_stream", "pack_beats", "stream_bits"]
