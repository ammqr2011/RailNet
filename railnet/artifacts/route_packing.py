"""Bit-packed compact route indexing.

RailNet's route_ids currently store the raw 16-bit BF16 bit pattern of each
weight (railnet/compiler/compiler.py: `route_ids=bits_raw`), because the
routing table is keyed directly by that pattern. Since a tensor typically
uses only ~2,700-4,800 distinct values out of the 65,536 possible 16-bit
patterns (measured on the real Gemma3 1B checkpoint,
research/experiments/17_compact_route_indexing.py), every weight costs
16 bits regardless of how few distinct values the tensor actually needs --
this is why storage does not compress below dense today.

This module is the isolated, lossless building block for fixing that: given
a tensor's route_ids array (raw keys, in whatever range), it builds a
compact 0..K-1 relabeling (K = number of distinct values actually present)
and bit-packs the per-weight index array at ceil(log2(K)) bits/element
instead of a byte-aligned width. Unpacking recovers the exact original
compact-index array (not the original raw keys -- callers combine this with
a small key-order table to recover raw keys if needed, see `remap_table`).

Wired into compile_model()/CompiledTensor as of this change: BF16 tensors
now compile straight to this format (railnet/compiler/model.py). See
docs/research/ENGINEERING_RESEARCH_2026-09-15.md for the full experiment
and decision record. Compressing the artifact does not change
reconstruction: after `unpack_route_ids`, the returned array is bit-for-bit
identical to the array `pack_route_ids` was given, so no route/rail
semantics change --
this is pure storage encoding, verified by round-trip tests.
"""

from __future__ import annotations

import math

import numpy as np


def compact_remap(raw_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relabel `raw_ids` (any non-negative int array) to compact 0..K-1 indices.

    Returns (compact_ids, remap_table) where remap_table[compact_id] gives
    back the original raw id -- e.g. to look up a routing-table entry that
    is still keyed by the original raw pattern.
    """
    remap_table, compact_ids = np.unique(raw_ids, return_inverse=True)
    return compact_ids.astype(np.int64), remap_table


def bits_for(k: int) -> int:
    """Minimum bits to represent K distinct values (K=1 still costs 1 bit)."""
    return max(1, math.ceil(math.log2(max(int(k), 2))))


def pack_route_ids(compact_ids: np.ndarray, bit_width: int | None = None) -> tuple[bytes, int, int]:
    """Bit-pack a compact-index array (values in [0, 2**bit_width)).

    Returns (packed_bytes, bit_width, count). `bit_width` is inferred from
    the data's own max value if not given. Vectorized (no per-element
    Python loop): each value is expanded to its `bit_width` MSB-first bits
    via a shifted-and-masked broadcast, then packed with np.packbits.
    """
    compact_ids = np.asarray(compact_ids, dtype=np.uint32)
    n = int(compact_ids.size)
    if bit_width is None:
        bit_width = bits_for(int(compact_ids.max()) + 1 if n else 1)
    if n and int(compact_ids.max()) >= (1 << bit_width):
        raise ValueError(f"bit_width={bit_width} cannot hold max value {int(compact_ids.max())}")

    if n == 0:
        return b"", bit_width, 0

    shifts = np.arange(bit_width - 1, -1, -1, dtype=np.uint32)  # MSB first
    bits = ((compact_ids[:, None] >> shifts[None, :]) & 1).astype(np.uint8)  # (n, bit_width)
    flat_bits = bits.reshape(-1)
    packed = np.packbits(flat_bits)
    return packed.tobytes(), bit_width, n


def unpack_route_ids(packed: bytes, bit_width: int, count: int) -> np.ndarray:
    """Inverse of pack_route_ids -- returns the exact original compact-index array."""
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    buf = np.frombuffer(packed, dtype=np.uint8)
    total_bits = count * bit_width
    bits = np.unpackbits(buf, count=total_bits).reshape(count, bit_width).astype(np.int64)
    weights = (1 << np.arange(bit_width - 1, -1, -1, dtype=np.int64))
    return bits @ weights


def load_route_ids(compiled_dir, entry: dict) -> np.ndarray:
    """Load a tensor's route-id map from a compile_model() output directory,
    given its manifest entry, reshaped to `entry["shape"]`.

    Every consumer of a compiled directory's `.routeids.npy` files (the
    runtime, `railnet cost`, the route-compression study scripts, ...)
    should go through this instead of a bare `np.load(route_map)` -- a bare
    load only works for legacy (pre-compaction) artifacts. For BF16 tensors
    compiled by the current compile_model(), the on-disk array is bit-packed
    compact indices (`entry["route_bit_width"]` is set), which this
    function detects and unpacks; for artifacts predating this encoding
    (route_bit_width absent/None, e.g. int8 tensors), it returns the raw
    per-element array unchanged.
    """
    from pathlib import Path

    shape = tuple(entry["shape"])
    packed = np.load(Path(compiled_dir) / entry["route_map"])
    bit_width = entry.get("route_bit_width")
    if bit_width is None:
        return packed.reshape(shape)
    n = 1
    for d in shape:
        n *= int(d)
    return unpack_route_ids(packed.tobytes(), bit_width, n).reshape(shape)


def load_tensor_route_ids(compiled_dir, name: str) -> np.ndarray:
    """``load_route_ids`` by tensor name, reading the directory's manifest.json."""
    import json
    from pathlib import Path

    manifest = json.loads((Path(compiled_dir) / "manifest.json").read_text(encoding="utf-8"))
    return load_route_ids(compiled_dir, manifest["tensors"][name])
