"""Embedding strategy for Stage 15: exact mmap row lookup.

The embedding matrix is NOT loaded densely and NOT compressed. It is mmap'd
from the safetensors file as a ``(vocab, hidden)`` uint16 view; rows are read
by fancy-indexing and the OS pages in only what is touched. The tied LM head
streams the same view in row chunks (never a full float materialization); the
lookup keeps one chunk's float64 buffer (~300 MB for Gemma3 1B) across tokens.
Compression: NOT CLAIMED (spec 50).
"""

import mmap

import numpy as np

from . import safetensors_reader as SR


def _bits_to_f64_numpy(bits: np.ndarray, fmt: str = "bf16") -> np.ndarray:
    """The reference decoder: 16-bit float patterns ("bf16" or "fp16") to float64."""
    if fmt == "fp16":
        return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)
    if fmt != "bf16":
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


# Below this many values a library call costs more than numpy's decode.
_NATIVE_MIN_VALUES = 1 << 16
_TABLES: dict[str, np.ndarray] = {}
_NATIVE_UNSET = object()
_native_fn = _NATIVE_UNSET


def _decode_table(fmt: str) -> np.ndarray:
    """All 65,536 patterns decoded by the reference decoder -- the native decode's table,
    so its output is the reference's bit for bit, NaN payloads included."""
    table = _TABLES.get(fmt)
    if table is None:
        with np.errstate(invalid="ignore"):  # the NaN patterns
            table = _bits_to_f64_numpy(np.arange(1 << 16, dtype=np.uint32).astype(np.uint16), fmt)
        table.setflags(write=False)
        _TABLES[fmt] = table
    return table


def _native_lut_decoder():
    """``railnet_u16_to_f64_lut`` from the native library, or None (looked up once)."""
    global _native_fn
    if _native_fn is _NATIVE_UNSET:
        fn = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            fn = getattr(dll, "railnet_u16_to_f64_lut", None) if dll is not None else None
        except Exception:
            fn = None
        _native_fn = fn
    return _native_fn


def decode_into(bits: np.ndarray, out: np.ndarray, fmt: str = "bf16") -> None:
    """``out[...] = _bits_to_f64(bits, fmt)`` without temporaries: on every core through
    the native table decode when the library has it, else numpy. Same bits either way."""
    if bits.shape != out.shape:
        raise ValueError(f"shape mismatch {bits.shape} vs {out.shape}")
    table = _decode_table(fmt)  # also validates fmt
    fn = _native_lut_decoder() if bits.size >= _NATIVE_MIN_VALUES else None
    if (
        fn is not None
        and bits.dtype == np.uint16
        and out.dtype == np.float64
        and bits.flags.c_contiguous
        and out.flags.c_contiguous
        and out.flags.writeable
    ):
        status = fn(bits.ctypes.data, bits.size, table.ctypes.data, out.ctypes.data, 0)
        if status != 0:
            raise RuntimeError(f"railnet_u16_to_f64_lut returned error code {status}")
        return
    np.copyto(out, _bits_to_f64_numpy(bits, fmt))


def _bits_to_f64(bits: np.ndarray, fmt: str = "bf16") -> np.ndarray:
    """Decode 16-bit float patterns ("bf16" or "fp16") to float64 (exact)."""
    bits = np.asarray(bits)
    if bits.size < _NATIVE_MIN_VALUES or bits.dtype != np.uint16:
        return _bits_to_f64_numpy(bits, fmt)
    out = np.empty(bits.shape, dtype=np.float64)
    decode_into(np.ascontiguousarray(bits), out, fmt)
    return out


# Rows per LM-head chunk. Part of the numeric definition, not just a memory knob:
# BLAS dgemv's per-row result depends on how many rows it is given (blocking and
# threading), so a different chunk size changes low-order logit bits. 32768 is
# the value every recorded result was produced with.
LOGITS_CHUNK_ROWS = 32768


def tied_logits(
    rows: np.ndarray,
    h_last,
    chunk_rows: int = LOGITS_CHUNK_ROWS,
    fmt: str = "bf16",
    buffer: np.ndarray | None = None,
) -> np.ndarray:
    """``logits = E @ h`` for a ``(vocab, hidden)`` uint16 view of BF16 (or, with
    ``fmt="fp16"``, FP16) patterns, in row chunks.

    Each chunk is decoded into one float64 buffer -- ``buffer`` when it is a
    ``(min(chunk_rows, vocab), hidden)`` float64 array, so a caller can keep it across
    tokens instead of faulting in ~300 MB each time -- then BLAS ``dgemv``. The decode
    is the native table decode on every core when the library has it (in numpy it was
    ~90% of the LM head), else numpy through a reused uint32 buffer. Bit-identical to
    ``_bits_to_f64(chunk, fmt) @ h`` at the same chunk size: dgemv gets the same doubles.
    """
    if fmt not in ("bf16", "fp16"):
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    h = np.asarray(h_last, dtype=np.float64)
    vocab, hidden = rows.shape
    out = np.empty(vocab, dtype=np.float64)
    n = min(chunk_rows, vocab)
    if (
        buffer is not None
        and buffer.shape == (n, hidden)
        and buffer.dtype == np.float64
        and buffer.flags.c_contiguous
        and buffer.flags.writeable
    ):
        f64 = buffer
    else:
        f64 = np.empty((n, hidden), dtype=np.float64)
    native = n * hidden >= _NATIVE_MIN_VALUES and _native_lut_decoder() is not None
    bits32 = np.empty((n, hidden), dtype=np.uint32) if not native and fmt == "bf16" else None
    for start in range(0, vocab, chunk_rows):
        stop = min(start + chunk_rows, vocab)
        k = stop - start
        if native:
            decode_into(np.ascontiguousarray(rows[start:stop]), f64[:k], fmt)
        elif bits32 is not None:
            # dtype= forces the 32-bit shift loop; a uint16 loop would shift the bits out.
            np.left_shift(rows[start:stop], 16, out=bits32[:k], dtype=np.uint32)
            np.copyto(f64[:k], bits32[:k].view(np.float32))
        else:
            np.copyto(f64[:k], rows[start:stop].view(np.float16))  # exact widening
        np.dot(f64[:k], h, out=out[start:stop])
    return out


class MmapRowLookup:
    def __init__(self, tensor_name="model.embed_tokens.weight", model_file=None):
        model_file = model_file or SR.MODEL_FILE
        meta = SR.tensor_metadata(tensor_name, model_file=model_file)
        fmt = SR.FLOAT16_FORMATS.get(meta["dtype"])
        if fmt is None:
            raise ValueError(
                f"{tensor_name} is {meta['dtype']}; row lookup reads BF16 or F16 tables"
            )

        self.name = tensor_name
        self.fmt = fmt
        self.vocab, self.hidden = meta["shape"]
        self.model_file = model_file

        self._f = open(model_file, "rb")  # noqa: SIM115 - held open for the mmap lifetime
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        # A view on the mapping, not a copy: slicing an mmap object returns bytes, which
        # used to read the whole table (604 MB for Gemma3 1B) into memory at load.
        self._rows = np.frombuffer(
            self._mm, dtype=np.uint16, count=self.vocab * self.hidden, offset=meta["offset"]
        ).reshape(self.vocab, self.hidden)

    def close(self):
        self._rows = None
        self._logits_buffer = None
        self._mm.close()
        self._f.close()

    def rows_f64(self, token_ids) -> np.ndarray:
        """Exact row lookup; returns ``(len(token_ids), hidden)`` float64."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab):
            raise IndexError(f"token id out of vocab [0, {self.vocab})")
        return _bits_to_f64(self._rows[ids], self.fmt)

    def logits_chunked(self, h_last, chunk_rows=LOGITS_CHUNK_ROWS) -> np.ndarray:
        """Tied LM head: ``logits = E @ h`` in row chunks so the embedding is
        never fully materialized as float. Returns ``(vocab,)`` float64."""
        n = min(chunk_rows, self.vocab)
        buf = getattr(self, "_logits_buffer", None)
        if buf is None or buf.shape[0] != n:
            buf = self._logits_buffer = np.empty((n, self.hidden), dtype=np.float64)
        return tied_logits(self._rows, h_last, chunk_rows, self.fmt, buffer=buf)
