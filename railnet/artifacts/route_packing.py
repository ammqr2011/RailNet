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

_REMAP_CHUNK = 1 << 22  # ids per step of compact_remap's lookup
_PACK_CHUNK = 1 << 20  # ids per step of pack_route_ids (a multiple of 8)


def compact_remap(raw_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Relabel `raw_ids` (any non-negative int array) to compact 0..K-1 indices.

    Returns (compact_ids, remap_table) where remap_table[compact_id] gives
    back the original raw id -- e.g. to look up a routing-table entry that
    is still keyed by the original raw pattern.
    """
    raw = np.asarray(raw_ids)
    if raw.ndim == 1 and raw.size and raw.dtype.kind == "u" and raw.dtype.itemsize <= 2:
        # 8/16-bit patterns: a lookup table over every pattern instead of a sort, the
        # array visited in chunks -- the same result as np.unique (keys ascending), in
        # the output's memory only (np.unique's sort of the LM head's 302M ids took ~7 GB)
        span = 1 << (8 * raw.dtype.itemsize)
        present = np.zeros(span, dtype=bool)
        for start in range(0, raw.size, _REMAP_CHUNK):
            present[raw[start : start + _REMAP_CHUNK]] = True
        remap_table = np.flatnonzero(present).astype(raw.dtype)
        lut = np.zeros(span, dtype=np.int64)
        lut[remap_table] = np.arange(remap_table.size, dtype=np.int64)
        compact_ids = np.empty(raw.size, dtype=np.int64)
        for start in range(0, raw.size, _REMAP_CHUNK):
            compact_ids[start : start + _REMAP_CHUNK] = lut[raw[start : start + _REMAP_CHUNK]]
        return compact_ids, remap_table
    remap_table, compact_ids = np.unique(raw, return_inverse=True)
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
    ids = np.asarray(compact_ids).reshape(-1)
    n = int(ids.size)
    # the uint32 view a chunk at a time: the whole array's bit matrix (n x bit_width
    # bytes) was 3.9 GB for the LM head
    top = max(
        (int(ids[s : s + _PACK_CHUNK].astype(np.uint32).max()) for s in range(0, n, _PACK_CHUNK)),
        default=0,
    )
    if bit_width is None:
        bit_width = bits_for(top + 1 if n else 1)
    if n and top >= (1 << bit_width):
        raise ValueError(f"bit_width={bit_width} cannot hold max value {top}")

    if n == 0:
        return b"", bit_width, 0

    shifts = np.arange(bit_width - 1, -1, -1, dtype=np.uint32)  # MSB first
    parts = []
    for start in range(0, n, _PACK_CHUNK):  # each chunk (a multiple of 8 ids) ends on a byte
        chunk = ids[start : start + _PACK_CHUNK].astype(np.uint32)
        bits = ((chunk[:, None] >> shifts[None, :]) & 1).astype(np.uint8)  # (chunk, bit_width)
        parts.append(np.packbits(bits.reshape(-1)))
    packed = parts[0] if len(parts) == 1 else np.concatenate(parts)
    return packed.tobytes(), bit_width, n


_UNPACK_CHUNK = 1 << 20  # rows of 8 ids per step: bounds the numpy path's temporaries

_NATIVE_OUT_BYTES = {np.dtype(np.uint16): 2, np.dtype(np.int32): 4, np.dtype(np.int64): 8}


def _native_unpacker():
    """``railnet_unpack_route_ids`` from the native library, or None."""
    try:
        from railnet.runtime.linear import _load_cpp_module

        dll = _load_cpp_module()
    except Exception:  # pragma: no cover - no library
        return None
    return getattr(dll, "railnet_unpack_route_ids", None) if dll is not None else None


_NUMBA_UNPACK: list = []  # [kernel or None], filled on first use


def _numba_unpacker():
    """The compiled unpack loop, or None without numba. Imported on first use, not at
    module import: opening an .rnmodel stays ~0.04 s (numba's import is ~0.5 s)."""
    if not _NUMBA_UNPACK:
        try:  # numba is optional (the "numba" kernel backend uses it too)
            from numba import njit
        except ImportError:  # pragma: no cover - exercised on hosts without numba
            _NUMBA_UNPACK.append(None)
        else:

            @njit(cache=True, nogil=True)
            def unpack(padded, w, count, out):
                mask = (1 << w) - 1
                bit = 0
                for i in range(count):
                    b = bit >> 3
                    word = (
                        (padded[b] << 24)
                        | (padded[b + 1] << 16)
                        | (padded[b + 2] << 8)
                        | padded[b + 3]
                    )
                    out[i] = (word >> (32 - w - (bit & 7))) & mask
                    bit += w

            _NUMBA_UNPACK.append(unpack)
    return _NUMBA_UNPACK[0]


def unpack_route_ids(
    packed: bytes | np.ndarray, bit_width: int, count: int, dtype=np.int64, engine: str = "auto"
) -> np.ndarray:
    """Inverse of pack_route_ids -- returns the exact original compact-index array.

    Each id is read from the four bytes it starts in (MSB first) with one shift and one
    mask: in the native library on every core when it is built (``engine="native"``, the
    first choice of ``"auto"``; ~13 s -> well under a second for Gemma3 1B's 697,761,792
    ids on 4 vCPUs), a compiled loop when numba is present (``engine="numba"``), else numpy
    over rows of eight ids (eight ``bit_width``-bit ids fill exactly ``bit_width`` bytes, so id
    ``j`` of every row sits at the same byte and bit offset). The previous version expanded
    every id into ``bit_width`` separate bytes and then into int64 (~100 bytes of
    temporaries per id): ~27 s of Gemma3 1B's 39 s eager load
    (results/model_loading_benchmark.json). ``_unpack_route_ids_bitwise`` keeps it as the
    reference the tests compare against."""
    if count == 0:
        return np.zeros(0, dtype=dtype)
    if not 0 < bit_width <= 25:  # 25 bits + a 7-bit offset still fit the 32-bit window
        return _unpack_route_ids_bitwise(packed, bit_width, count).astype(dtype, copy=False)
    w = int(bit_width)
    need = (count * w + 7) // 8
    # `packed` is bytes from pack_route_ids, but RnModelFile.section() hands us
    # a memmap view instead of copying (no tobytes() per tensor on a 697M-id
    # model). Accept both without a copy when already uint8-contiguous.
    if isinstance(packed, np.ndarray):
        buf = np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1)
    else:
        buf = np.frombuffer(packed, dtype=np.uint8)
    if buf.size < need:
        raise ValueError(f"{buf.size} bytes cannot hold {count} ids of {w} bits")
    out_bytes = _NATIVE_OUT_BYTES.get(np.dtype(dtype))
    if engine in ("auto", "native") and out_bytes is not None and (out_bytes > 2 or w <= 16):
        native = _native_unpacker()
        if native is None and engine == "native":
            raise RuntimeError("the native library is not available")
        if native is not None:
            out = np.empty(count, dtype=dtype)
            status = native(buf.ctypes.data, buf.size, w, count, out_bytes, out.ctypes.data, 0)
            if status != 0:
                raise RuntimeError(f"railnet_unpack_route_ids returned error code {status}")
            return out
    elif engine == "native":
        raise ValueError(
            f"the native unpacker writes uint16 (<= 16 bits), int32 or int64, not {dtype}"
        )
    rows = -(-count // 8)
    padded = np.zeros(rows * w + 4, dtype=np.uint8)
    padded[:need] = buf[:need]
    if engine in ("auto", "numba"):
        kernel = _numba_unpacker()
        if kernel is None and engine == "numba":
            raise RuntimeError("numba is not installed")
        if kernel is not None:
            out = np.empty(count, dtype=dtype)
            kernel(padded, w, count, out)
            return out
    # numpy: row r = the w bytes of ids 8r..8r+7, plus 4 bytes of the next row (overlapping view)
    view = np.lib.stride_tricks.as_strided(
        padded, shape=(rows, w + 4), strides=(w, 1), writeable=False
    )
    out = np.empty((rows, 8), dtype=dtype)
    mask = np.uint32((1 << w) - 1)
    for lo in range(0, rows, _UNPACK_CHUNK):
        blk = view[lo : lo + _UNPACK_CHUNK]
        for j in range(8):
            k, bit = (j * w) >> 3, (j * w) & 7
            word = (
                (blk[:, k].astype(np.uint32) << 24)
                | (blk[:, k + 1].astype(np.uint32) << 16)
                | (blk[:, k + 2].astype(np.uint32) << 8)
                | blk[:, k + 3].astype(np.uint32)
            )
            out[lo : lo + _UNPACK_CHUNK, j] = (word >> np.uint32(32 - w - bit)) & mask
    return out.reshape(-1)[:count]


def _unpack_route_ids_bitwise(packed: bytes | np.ndarray, bit_width: int, count: int) -> np.ndarray:
    """The original bit-by-bit unpacker (np.unpackbits): slow, memory-hungry, obviously right."""
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    if isinstance(packed, np.ndarray):
        buf = np.ascontiguousarray(packed, dtype=np.uint8).reshape(-1)
    else:
        buf = np.frombuffer(packed, dtype=np.uint8)
    total_bits = count * bit_width
    bits = np.unpackbits(buf, count=total_bits).reshape(count, bit_width).astype(np.int64)
    weights = 1 << np.arange(bit_width - 1, -1, -1, dtype=np.int64)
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
    bit_width = entry.get("route_bit_width")
    path = Path(compiled_dir) / entry["route_map"]
    if bit_width is None:
        return np.load(path).reshape(shape)
    # the packed bytes are read once, by the unpacker: map the file instead of copying it
    # into memory first (1.1 GB for Gemma3 1B)
    packed = np.load(path, mmap_mode="r")
    n = 1
    for d in shape:
        n *= int(d)
    # uint16 when the ids fit (the dtype CompiledTensor keeps), so no conversion follows
    dtype = np.uint16 if int(bit_width) <= 16 else np.int64
    return unpack_route_ids(packed, bit_width, n, dtype=dtype).reshape(shape)


def load_tensor_route_ids(compiled_dir, name: str) -> np.ndarray:
    """``load_route_ids`` by tensor name, reading the directory's manifest.json."""
    import json
    from pathlib import Path

    manifest = json.loads((Path(compiled_dir) / "manifest.json").read_text(encoding="utf-8"))
    return load_route_ids(compiled_dir, manifest["tensors"][name])
