"""Embedding strategy for Stage 15: exact mmap row lookup.

The embedding matrix is NOT loaded densely and NOT compressed. It is mmap'd
from the safetensors file as a ``(vocab, hidden)`` uint16 view; rows are read
by fancy-indexing and the OS pages in only what is touched. The tied LM head
reads the same view as stored, summing each logit in a defined order
(``LM_HEAD_ORDER_VERSION``; never a float materialization of the table).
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


# LM head order version 1: the order in which every backend sums a logit.
#   p_k (k = 0..7) starts at +0.0 and adds fl(E[v, i] * h[i]) for i = k, k + 8, ...
#   in increasing i (the product rounded, then the sum; no FMA);
#   logit[v] = ((p_0 + p_1) + (p_2 + p_3)) + ((p_4 + p_5) + (p_6 + p_7)).
# Rows are independent, so the logits depend on nothing else: not the chunking, the
# thread count, the BLAS build or the machine. (Before 2026-09-26 they were BLAS
# dgemv's over 32,768-row chunks, whose low-order bits depended on all of those.)
LM_HEAD_ORDER_VERSION = 1
_LMH_LANES = 8

# Rows per chunk of the numpy reference: a memory knob only (~20 MB of float64 per
# chunk at Gemma3 1B's width); it does not change the logits.
LOGITS_CHUNK_ROWS = 1024


def lm_head_reference(
    rows: np.ndarray, h_last, fmt: str = "bf16", chunk_rows: int = LOGITS_CHUNK_ROWS
) -> np.ndarray:
    """The LM head's definition in numpy (see ``LM_HEAD_ORDER_VERSION``): every
    operation is an elementwise IEEE multiply or add, so this is the order, exactly.
    The native kernel (``railnet_lm_head_fp64``) must equal it bit for bit (a NaN
    result may carry another sign or payload: IEEE 754 leaves those to the hardware).
    It is also the LM head when the native library is missing (~2.4 s for Gemma3 1B's
    262,144 rows, against ~30 ms native)."""
    if fmt not in ("bf16", "fp16"):
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    h = np.asarray(h_last, dtype=np.float64)
    vocab, hidden = rows.shape
    groups = -(-hidden // _LMH_LANES)
    # +0.0 pads the last group of h and E: a padded product is +0.0, and a lane is never
    # -0.0 (it starts at +0.0, and a round-to-nearest sum is -0.0 only when both addends
    # are), so adding it leaves the lane unchanged, Inf and NaN included.
    h_pad = np.zeros(groups * _LMH_LANES)
    h_pad[:hidden] = h
    h_groups = h_pad.reshape(groups, 1, _LMH_LANES)
    chunk = max(1, min(chunk_rows, vocab))
    e = np.zeros((chunk, groups * _LMH_LANES))
    out = np.empty(vocab, dtype=np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        for start in range(0, vocab, chunk):
            k = min(chunk, vocab - start)
            e[:k, :hidden] = _bits_to_f64_numpy(rows[start : start + k], fmt)
            # (groups, k, 8): group g of every row, contiguous
            prod = np.ascontiguousarray(e[:k].reshape(k, groups, _LMH_LANES).transpose(1, 0, 2))
            np.multiply(prod, h_groups, out=prod)
            p = np.zeros((k, _LMH_LANES))
            for g in range(groups):  # each lane: its products in increasing i
                p += prod[g]
            out[start : start + k] = ((p[:, 0] + p[:, 1]) + (p[:, 2] + p[:, 3])) + (
                (p[:, 4] + p[:, 5]) + (p[:, 6] + p[:, 7])
            )
    return out


_lmh_fn = _NATIVE_UNSET


def _native_lm_head():
    """``railnet_lm_head_fp64`` from the native library, if it implements this order."""
    global _lmh_fn
    if _lmh_fn is _NATIVE_UNSET:
        fn = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            if (
                dll is not None
                and hasattr(dll, "railnet_lm_head_fp64")
                and dll.railnet_lm_head_order_version() == LM_HEAD_ORDER_VERSION
            ):
                fn = dll.railnet_lm_head_fp64
        except Exception:
            fn = None
        _lmh_fn = fn
    return _lmh_fn


def tied_logits(
    rows: np.ndarray, h_last, chunk_rows: int = LOGITS_CHUNK_ROWS, fmt: str = "bf16"
) -> np.ndarray:
    """``logits = E @ h`` for a ``(vocab, hidden)`` uint16 view of BF16 (or, with
    ``fmt="fp16"``, FP16) patterns, summed in the LM head order (version 1).

    The native kernel reads the 16-bit table as stored, on every core; without the
    library, ``lm_head_reference`` computes the same bits in numpy (``chunk_rows`` is
    its memory knob). Either way the result depends on nothing but E and h.
    """
    if fmt not in ("bf16", "fp16"):
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    h = np.ascontiguousarray(h_last, dtype=np.float64)
    vocab, hidden = rows.shape
    if h.shape != (hidden,):
        raise ValueError(f"h has shape {h.shape}, the table's rows have {hidden} values")
    fn = _native_lm_head()
    if fn is None or rows.dtype != np.uint16:
        return lm_head_reference(rows, h, fmt, chunk_rows)
    out = np.empty(vocab, dtype=np.float64)
    table = _decode_table(fmt)
    code = 0 if fmt == "bf16" else 1
    step = vocab if rows.flags.c_contiguous else max(1, chunk_rows)
    for start in range(0, vocab, step):
        chunk = np.ascontiguousarray(rows[start : start + step])
        status = fn(
            chunk.ctypes.data,
            chunk.shape[0],
            hidden,
            code,
            table.ctypes.data,
            h.ctypes.data,
            out[start:].ctypes.data,
            0,
        )
        if status != 0:
            raise RuntimeError(f"railnet_lm_head_fp64 returned error code {status}")
    return out


_lmh_batch_fn = _NATIVE_UNSET


def _native_lm_head_batch():
    """``railnet_lm_head_fp64_batch`` from the native library, if it implements this order."""
    global _lmh_batch_fn
    if _lmh_batch_fn is _NATIVE_UNSET:
        fn = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            if (
                dll is not None
                and hasattr(dll, "railnet_lm_head_fp64_batch")
                and dll.railnet_lm_head_order_version() == LM_HEAD_ORDER_VERSION
            ):
                fn = dll.railnet_lm_head_fp64_batch
        except Exception:
            fn = None
        _lmh_batch_fn = fn
    return _lmh_batch_fn


def tied_logits_rows(
    rows: np.ndarray, hs, chunk_rows: int = LOGITS_CHUNK_ROWS, fmt: str = "bf16"
) -> np.ndarray:
    """``tied_logits`` for several hidden vectors ``hs`` (n, hidden) -> (n, vocab), every
    row exactly ``tied_logits(rows, hs[j])``: the native kernel reads the table once for
    all of them (the LM head is bound by reading its table), else one row at a time."""
    if fmt not in ("bf16", "fp16"):
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    hs = np.ascontiguousarray(np.atleast_2d(hs), dtype=np.float64)
    vocab, hidden = rows.shape
    if hs.shape[1] != hidden:
        raise ValueError(f"h has {hs.shape[1]} values per row, the table's rows have {hidden}")
    fn = _native_lm_head_batch()
    if fn is None or rows.dtype != np.uint16 or not rows.flags.c_contiguous:
        return np.stack([tied_logits(rows, h, chunk_rows, fmt) for h in hs])
    out = np.empty((hs.shape[0], vocab), dtype=np.float64)
    table = _decode_table(fmt)
    status = fn(
        rows.ctypes.data,
        vocab,
        hidden,
        0 if fmt == "bf16" else 1,
        table.ctypes.data,
        hs.ctypes.data,
        hs.shape[0],
        out.ctypes.data,
        0,
    )
    if status != 0:
        raise RuntimeError(f"railnet_lm_head_fp64_batch returned error code {status}")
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
        self._mm.close()
        self._f.close()

    def rows_f64(self, token_ids) -> np.ndarray:
        """Exact row lookup; returns ``(len(token_ids), hidden)`` float64."""
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= self.vocab):
            raise IndexError(f"token id out of vocab [0, {self.vocab})")
        return _bits_to_f64(self._rows[ids], self.fmt)

    def logits_chunked(self, h_last, chunk_rows=LOGITS_CHUNK_ROWS) -> np.ndarray:
        """Tied LM head: ``logits = E @ h`` in the LM head order, the embedding read as
        stored (never materialized as float). Returns ``(vocab,)`` float64."""
        return tied_logits(self._rows, h_last, chunk_rows, self.fmt)

    def logits_rows(self, hs) -> np.ndarray:
        """``logits_chunked`` for several hidden vectors (n, hidden) -> (n, vocab), the table
        read once."""
        return tied_logits_rows(self._rows, hs, fmt=self.fmt)
