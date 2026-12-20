"""SafeTensors header + streaming block reader (mmap-free, seek-based).

SafeTensors layout:
  [0:8]   uint64 LE header_len
  [8:8+header_len] JSON header {tensor_name: {dtype, shape, data_offsets}, __metadata__}
  [8+header_len:]  raw tensor bytes, offsets relative to this data section.

Reader never loads full tensors; it seeks and reads only requested blocks.
BF16 is treated as opaque 2-byte pattern (ml_dtypes registers dtype).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np

SAFETENSORS_DTYPE_TO_NUMPY = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "I16": "int16",
    "U16": "uint16",
    "I32": "int32",
    "U32": "uint32",
    "I64": "int64",
    "U64": "uint64",
    "F16": "float16",
    "BF16": "bfloat16",
    "F32": "float32",
    "F64": "float64",
}

SAFETENSORS_DTYPE_ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def parse_safetensors_header(path: str | Path) -> dict:
    """Parse header only. Returns {header_len, data_start, tensors(order), metadata}."""
    path = Path(path)
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Invalid safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header: {path}")
        header = json.loads(header_bytes)
    data_start = 8 + header_len
    tensors = []
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = list(meta["shape"])
        offsets = list(meta["data_offsets"])
        itemsize = SAFETENSORS_DTYPE_ITEMSIZE.get(dtype_str)
        if itemsize is None:
            raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")
        numpy_name = SAFETENSORS_DTYPE_TO_NUMPY[dtype_str]
        try:
            np_dtype = np.dtype(numpy_name)
        except TypeError as e:
            raise ValueError(
                f"numpy cannot represent dtype {dtype_str} (install ml_dtypes for BF16): {e}"
            )
        numel = 1
        for d in shape:
            numel *= d
        expected = numel * itemsize
        actual = offsets[1] - offsets[0]
        if expected != actual:
            raise ValueError(
                f"Size mismatch for {name}: shape={shape} dtype={dtype_str} "
                f"expected {expected} bytes, offsets give {actual}"
            )
        tensors.append(
            {
                "name": name,
                "dtype_str": dtype_str,
                "numpy_dtype": np_dtype,
                "numpy_dtype_name": np_dtype.name,
                "numpy_dtype_str": np_dtype.str,
                "shape": shape,
                "data_offsets": offsets,
                "element_count": int(numel),
                "original_bytes": int(actual),
                "itemsize": int(itemsize),
            }
        )
    return {
        "path": str(Path(path).resolve()),
        "header_len": int(header_len),
        "data_start": int(data_start),
        "tensors": tensors,  # header order = storage order within shard
        "metadata": header.get("__metadata__", {}),
    }


class ShardBlockReader:
    """Seek-based block reader for a single .safetensors file."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.header = parse_safetensors_header(self.path)
        self.data_start = self.header["data_start"]
        self.meta_by_name = {t["name"]: t for t in self.header["tensors"]}
        self._fh = None

    def _ensure_open(self):
        if self._fh is None:
            self._fh = self.path.open("rb")
        return self._fh

    def close(self):
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def read_block(self, name: str, element_start: int, element_count: int) -> np.ndarray:
        meta = self.meta_by_name[name]
        if element_start < 0 or element_count < 0:
            raise ValueError("negative block range")
        if element_start + element_count > meta["element_count"]:
            raise ValueError(f"block out of range for {name}")
        dtype = meta["numpy_dtype"]
        itemsize = meta["itemsize"]
        byte_off = self.data_start + meta["data_offsets"][0] + element_start * itemsize
        byte_len = element_count * itemsize
        f = self._ensure_open()
        f.seek(byte_off)
        buf = f.read(byte_len)
        if len(buf) != byte_len:
            raise ValueError(
                f"short read for {name} [{element_start}:{element_start + element_count}]"
            )
        arr = np.frombuffer(buf, dtype=dtype).copy()
        return arr

    def read_block_raw_bytes(self, name: str, element_start: int, element_count: int) -> bytes:
        meta = self.meta_by_name[name]
        itemsize = meta["itemsize"]
        byte_off = self.data_start + meta["data_offsets"][0] + element_start * itemsize
        byte_len = element_count * itemsize
        f = self._ensure_open()
        f.seek(byte_off)
        buf = f.read(byte_len)
        if len(buf) != byte_len:
            raise ValueError(f"short read for {name}")
        return buf

    def iter_blocks(self, name: str, block_elements: int):
        meta = self.meta_by_name[name]
        total = meta["element_count"]
        for start in range(0, total, block_elements):
            count = min(block_elements, total - start)
            yield start, self.read_block(name, start, count)
