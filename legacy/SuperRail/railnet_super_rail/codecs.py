import struct
import zlib

try:
    import ml_dtypes  # noqa: F401  registers bfloat16 with numpy
except ImportError:
    pass

import numpy as np
from .bit_utils import raw_uint_view, pack_bits, unpack_bits

MODE_RAW = 0
MODE_DICTIONARY = 1
MODE_XOR_RLE = 2
MODE_BITPLANE_RLE = 3

CODEC_NAMES = {
    MODE_RAW: "raw",
    MODE_DICTIONARY: "dictionary",
    MODE_XOR_RLE: "xor_rle",
    MODE_BITPLANE_RLE: "bitplane_rle",
}


def _compress(data: bytes) -> bytes:
    return zlib.compress(data, level=6)


def _decompress(data: bytes) -> bytes:
    return zlib.decompress(data)


def encode_raw(array: np.ndarray) -> dict:
    raw = np.ascontiguousarray(array).tobytes()
    payload = _compress(raw)
    return {
        "mode": MODE_RAW,
        "name": CODEC_NAMES[MODE_RAW],
        "payload": payload,
        "metadata": {"raw_bytes": len(raw)},
    }


def encode_dictionary(array: np.ndarray) -> dict:
    arr = np.ascontiguousarray(array)
    flat = arr.reshape(-1)
    if arr.dtype.itemsize not in (1, 2, 4, 8):
        raise ValueError("Dictionary codec only supports item sizes 1, 2, 4, 8.")

    values, inverse = np.unique(flat, return_inverse=True)
    # Dictionary overhead must not be ignored.
    value_bytes = values.tobytes()
    index_dtype = np.min_scalar_type(max(0, len(values) - 1))
    if np.dtype(index_dtype).kind not in "ui":
        index_dtype = np.dtype(np.uint32)
    indices = inverse.astype(index_dtype, copy=False)

    header = struct.pack(
        "<QBBQQ",
        int(flat.size),
        int(arr.dtype.itemsize),
        int(np.dtype(index_dtype).itemsize),
        int(len(values)),
        int(len(value_bytes)),
    )
    payload = _compress(header + value_bytes + indices.tobytes())

    return {
        "mode": MODE_DICTIONARY,
        "name": CODEC_NAMES[MODE_DICTIONARY],
        "payload": payload,
        "metadata": {
            "unique_values": int(len(values)),
            "index_itemsize": int(np.dtype(index_dtype).itemsize),
        },
    }


def decode_dictionary(payload: bytes, dtype: np.dtype, shape: tuple) -> np.ndarray:
    raw = _decompress(payload)
    header_size = struct.calcsize("<QBBQQ")
    count, itemsize, index_itemsize, unique_count, value_bytes_len = struct.unpack(
        "<QBBQQ", raw[:header_size]
    )
    if itemsize != np.dtype(dtype).itemsize:
        raise ValueError("Dictionary item size mismatch.")

    pos = header_size
    values_raw = raw[pos : pos + value_bytes_len]
    pos += value_bytes_len
    indices_raw = raw[pos:]

    values = np.frombuffer(values_raw, dtype=dtype, count=unique_count)
    index_dtype = np.dtype(f"u{index_itemsize}")
    indices = np.frombuffer(indices_raw, dtype=index_dtype, count=count)
    result = values[indices]
    return result.reshape(shape).copy()


def encode_xor_rle(array: np.ndarray) -> dict:
    arr = np.ascontiguousarray(array)
    if arr.dtype.itemsize not in (1, 2, 4, 8):
        raise ValueError("XOR codec only supports item sizes 1, 2, 4, 8.")

    values = raw_uint_view(arr).reshape(-1)
    if len(values) == 0:
        deltas = values
    else:
        deltas = np.empty_like(values)
        deltas[0] = values[0]
        deltas[1:] = values[1:] ^ values[:-1]

    # Encode zero runs as (run_length, literal_count, literals).
    # Vectorized run detection: Python-level per-element loop 65k*15k blokta
    # saatler sürer; bunun yerine numpy ile sıradaki sıfır/nonzero aranır.
    chunks = bytearray()
    i = 0
    n = len(deltas)
    itemsize = arr.dtype.itemsize
    # deltas numpy array; flatnonzero her chunk'ta O(block) ama chunk sayısı az.
    while i < n:
        if deltas[i] == 0:
            nz = np.flatnonzero(deltas[i:] != 0)
            if nz.size == 0:
                zero_run = n - i
                i = n
                chunks.extend(struct.pack("<IH", zero_run, 0))
                break
            zero_run = int(nz[0])
            i += zero_run
        else:
            zero_run = 0

        if i >= n:
            chunks.extend(struct.pack("<IH", zero_run, 0))
            break

        window = deltas[i : i + 65535]
        zpos = np.flatnonzero(window == 0)
        if zpos.size == 0:
            literal_count = int(window.size)
        else:
            literal_count = int(zpos[0])
        chunks.extend(struct.pack("<IH", zero_run, literal_count))
        if literal_count:
            chunks.extend(np.ascontiguousarray(deltas[i : i + literal_count]).tobytes())
            i += literal_count

    header = struct.pack("<QBB", int(n), int(itemsize), 0)
    payload = _compress(header + bytes(chunks))
    return {
        "mode": MODE_XOR_RLE,
        "name": CODEC_NAMES[MODE_XOR_RLE],
        "payload": payload,
        "metadata": {"elements": int(n), "itemsize": int(itemsize)},
    }


def decode_xor_rle(payload: bytes, dtype: np.dtype, shape: tuple) -> np.ndarray:
    raw = _decompress(payload)
    header_size = struct.calcsize("<QBB")
    n, itemsize, _ = struct.unpack("<QBB", raw[:header_size])
    if itemsize != np.dtype(dtype).itemsize:
        raise ValueError("XOR item size mismatch.")

    uint_dtype = np.dtype(f"u{itemsize}")
    deltas = np.empty(n, dtype=uint_dtype)
    pos = header_size
    i = 0
    while i < n:
        zero_run, literal_count = struct.unpack("<IH", raw[pos : pos + 6])
        pos += 6
        if zero_run:
            deltas[i : i + zero_run] = 0
            i += zero_run
        if literal_count:
            byte_count = literal_count * itemsize
            literals = np.frombuffer(raw[pos : pos + byte_count], dtype=uint_dtype)
            deltas[i : i + literal_count] = literals
            pos += byte_count
            i += literal_count

    if n:
        # prefix-XOR == xor-accumulate; Python döngüsü yerine vektörel.
        values = np.bitwise_xor.accumulate(deltas)
    else:
        values = np.empty(n, dtype=uint_dtype)

    return values.view(dtype).reshape(shape).copy()


def encode_bitplane_rle(array: np.ndarray) -> dict:
    arr = np.ascontiguousarray(array)
    bits_per_element = arr.dtype.itemsize * 8
    values = raw_uint_view(arr).reshape(-1)
    planes = []
    total_bits = 0

    for bit in range(bits_per_element):
        bit_values = ((values >> bit) & 1).astype(np.uint8)
        packed = pack_bits(bit_values)
        compressed = _compress(packed)
        planes.append(struct.pack("<QQ", len(bit_values), len(compressed)) + compressed)
        total_bits += len(bit_values)

    header = struct.pack("<QBB", int(values.size), int(bits_per_element), 0)
    payload = _compress(header + b"".join(planes))
    return {
        "mode": MODE_BITPLANE_RLE,
        "name": CODEC_NAMES[MODE_BITPLANE_RLE],
        "payload": payload,
        "metadata": {
            "elements": int(values.size),
            "bits_per_element": int(bits_per_element),
        },
    }


def decode_bitplane_rle(payload: bytes, dtype: np.dtype, shape: tuple) -> np.ndarray:
    raw = _decompress(payload)
    header_size = struct.calcsize("<QBB")
    n, bits_per_element, _ = struct.unpack("<QBB", raw[:header_size])
    expected_bits = np.dtype(dtype).itemsize * 8
    if bits_per_element != expected_bits:
        raise ValueError("Bit-plane width mismatch.")

    values = np.zeros(n, dtype=np.dtype(f"u{np.dtype(dtype).itemsize}"))
    pos = header_size
    for bit in range(bits_per_element):
        count, compressed_len = struct.unpack("<QQ", raw[pos : pos + 16])
        pos += 16
        packed = _decompress(raw[pos : pos + compressed_len])
        pos += compressed_len
        plane = unpack_bits(packed, count).astype(values.dtype)
        values |= plane << bit

    return values.view(dtype).reshape(shape).copy()


def decode_candidate(candidate: dict, dtype: np.dtype, shape: tuple) -> np.ndarray:
    mode = candidate["mode"]
    if mode == MODE_RAW:
        raw = _decompress(candidate["payload"])
        return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
    if mode == MODE_DICTIONARY:
        return decode_dictionary(candidate["payload"], dtype, shape)
    if mode == MODE_XOR_RLE:
        return decode_xor_rle(candidate["payload"], dtype, shape)
    if mode == MODE_BITPLANE_RLE:
        return decode_bitplane_rle(candidate["payload"], dtype, shape)
    raise ValueError(f"Unknown codec mode: {mode}")


SMALL_TENSOR_BYTES = 4096


def encode_best(array: np.ndarray, *, small_raw_only: bool = False) -> dict:
    # Küçük norm tensorleri (512B gibi): metadata maliyeti büyütür,
    # RAW (+opsiyonel dictionary) dışındakiler dosyayı şişirir.
    if small_raw_only:
        best = encode_raw(array)
        best["candidate_sizes"] = {best["name"]: len(best["payload"])}
        best["encoded_bytes"] = len(best["payload"])
        return best

    candidates = [encode_raw(array)]

    # Dictionary only makes sense for manageable unique cardinality.
    try:
        candidates.append(encode_dictionary(array))
    except Exception:
        pass

    try:
        candidates.append(encode_xor_rle(array))
    except Exception:
        pass

    try:
        candidates.append(encode_bitplane_rle(array))
    except Exception:
        pass

    # Payload size is the actual compressed payload size. Metadata is tiny
    # relative to a block but included for transparent reporting.
    best = min(candidates, key=lambda x: len(x["payload"]))
    best["candidate_sizes"] = {c["name"]: len(c["payload"]) for c in candidates}
    best["encoded_bytes"] = len(best["payload"])
    return best


def should_use_small_path(original_bytes: int) -> bool:
    return int(original_bytes) < SMALL_TENSOR_BYTES
