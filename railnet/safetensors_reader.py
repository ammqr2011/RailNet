"""Streaming safetensors access: header metadata + mmap slice reads.

Never materializes the whole model (spec 14).
"""

import json
import mmap
import struct
from pathlib import Path

import numpy as np

MODEL_FILE = Path(__file__).resolve().parent.parent / ("model_data/model.safetensors")

_HEADER_CACHE = None


def read_header(model_file=MODEL_FILE):
    global _HEADER_CACHE
    if _HEADER_CACHE is None or _HEADER_CACHE[2] != str(model_file):
        with open(model_file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n).decode("utf-8"))
        _HEADER_CACHE = (header, 8 + n, str(model_file))
    return _HEADER_CACHE[0], _HEADER_CACHE[1]


def tensor_metadata(name, model_file=MODEL_FILE):
    header, base = read_header(model_file)
    if name not in header:
        raise KeyError(name)
    meta = header[name]
    shape = tuple(int(x) for x in meta["shape"])
    start, end = meta["data_offsets"]
    return {
        "name": name,
        "dtype": meta["dtype"],
        "shape": shape,
        "nbytes": end - start,
        "offset": base + start,
    }


# 16-bit float formats a checkpoint may store weights in -> RailNet dtype names.
FLOAT16_FORMATS = {"BF16": "bf16", "F16": "fp16"}


def _read_u16(meta, model_file) -> np.ndarray:
    with open(model_file, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        return np.frombuffer(
            mm[meta["offset"] : meta["offset"] + meta["nbytes"]],
            dtype=np.uint16,
        ).copy()


def read_tensor_raw(name, model_file=MODEL_FILE):
    """Read one BF16 tensor's bit patterns as a uint16 array via mmap slice.

    BF16 only: every caller decodes the bits as BF16, so any other format is an
    error here rather than silently misread. Format-aware code uses
    ``read_tensor_bits``."""
    meta = tensor_metadata(name, model_file)
    if meta["dtype"] != "BF16":
        raise ValueError(
            f"{name} is {meta['dtype']} in {model_file}; read_tensor_raw reads BF16 only "
            "(read_tensor_bits returns the format with the bits)"
        )
    return _read_u16(meta, model_file), meta["shape"]


def read_tensor_bits(name, model_file=MODEL_FILE):
    """One 16-bit float tensor's bit patterns, shape and format ("bf16" or "fp16")."""
    meta = tensor_metadata(name, model_file)
    fmt = FLOAT16_FORMATS.get(meta["dtype"])
    if fmt is None:
        raise ValueError(
            f"{name} is {meta['dtype']} in {model_file}; 16-bit float formats are "
            f"{sorted(FLOAT16_FORMATS)}"
        )
    return _read_u16(meta, model_file), meta["shape"], fmt


def list_tensors(model_file=MODEL_FILE):
    header, _ = read_header(model_file)
    return [k for k in header if k != "__metadata__"]
