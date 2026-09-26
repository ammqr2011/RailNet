import hashlib

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np


def as_contiguous_bytes(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array).tobytes(order="C")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dtype_descriptor(dtype: np.dtype) -> dict:
    dtype = np.dtype(dtype)
    return {
        "numpy_dtype": dtype.str,
        "name": dtype.name,
        "itemsize": int(dtype.itemsize),
        "bit_width": int(dtype.itemsize * 8),
        "byteorder": dtype.byteorder,
    }


def raw_uint_view(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    if array.dtype.itemsize == 1:
        return array.view(np.uint8)
    if array.dtype.itemsize == 2:
        return array.view(np.uint16)
    if array.dtype.itemsize == 4:
        return array.view(np.uint32)
    if array.dtype.itemsize == 8:
        return array.view(np.uint64)
    return array.view(np.uint8)


def pack_bits(bits: np.ndarray) -> bytes:
    bits = np.asarray(bits, dtype=np.uint8)
    return np.packbits(bits, bitorder="little").tobytes()


def unpack_bits(data: bytes, count: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:count]
