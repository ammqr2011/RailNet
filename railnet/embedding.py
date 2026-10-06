"""Embedding strategy for Stage 15: exact mmap row lookup.

The embedding matrix is NOT loaded densely and NOT compressed. It is mmap'd
from the safetensors file as a ``(vocab, hidden)`` uint16 view; rows are read
by fancy-indexing and the OS pages in only what is touched. The tied LM head
reads the same view as stored, summing each logit in a defined order
(``LM_HEAD_ORDER_VERSION``; never a float materialization of the table).
Compression: NOT CLAIMED (spec 50).
"""

import mmap
import threading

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


_q8_fns = _NATIVE_UNSET


def _native_q8():
    """``railnet_lm_head_q8_build`` / ``_approx`` from the native library, or None."""
    global _q8_fns
    if _q8_fns is _NATIVE_UNSET:
        fns = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            if dll is not None and hasattr(dll, "railnet_lm_head_q8_approx"):
                fns = (dll.railnet_lm_head_q8_build, dll.railnet_lm_head_q8_approx)
        except Exception:
            fns = None
        _q8_fns = fns
    return _q8_fns


class Q8ArgmaxHead:
    """``argmax(tied_logits(rows, h))`` exactly -- the full LM head's token, first index on
    a tie -- reading an int8 copy of the table: half the bytes of BF16 (302 MB for Gemma3
    1B instead of 604).

    Per row v: s_v = max |E[v]| / 127, q[v] = round(E[v] / s_v). With h quantized to int16
    (g = round(h / s_h), s_h = max |h| / 32767) the approximation a_v = s_v s_h (q[v] . g)
    is an exact integer sum (railnet_lm_head_q8_approx), within

        B_v = ||E[v] - s_v q[v]|| ||h|| + (s_h / 2) s_v ||q[v]||_1 + slack

    of the exact logit t_v: the row's residual by Cauchy-Schwarz, h's rounding to int16, and
    ``slack`` for the float64 rounding of the LM head order and of this arithmetic, with a
    wide margin. Every row holding the computed maximum then satisfies a_v + B_v >=
    max_u (a_u - B_u) - 2 slack (its computed logit is within slack of its exact one, which
    is at least every other's minus 2 slack); those candidates -- 1 to a few dozen on
    Gemma3 1B -- are computed exactly in the LM head order (``tied_logits``: a row's bits do
    not depend on which other rows it is computed with) and the first largest is the token.

    ``stats``: calls, candidates computed exactly, the most in one call.
    """

    MAX_N = 16  # vectors per approx call

    def __init__(self, rows: np.ndarray, fmt: str = "bf16"):
        fns = _native_q8()
        if fns is None or rows.dtype != np.uint16:
            raise RuntimeError("the int8 LM head argmax needs the native library")
        build, self._approx = fns
        self.rows, self.fmt = rows, fmt
        self.vocab, self.hidden = rows.shape
        src = rows if rows.flags.c_contiguous else np.ascontiguousarray(rows)
        self.q = np.empty(rows.shape, dtype=np.int8)
        self.scale = np.empty(self.vocab)
        resid, norm, self.l1 = np.empty(self.vocab), np.empty(self.vocab), np.empty(self.vocab)
        table = _decode_table(fmt)
        status = build(
            src.ctypes.data,
            self.vocab,
            self.hidden,
            0 if fmt == "bf16" else 1,
            table.ctypes.data,
            self.q.ctypes.data,
            self.scale.ctypes.data,
            resid.ctypes.data,
            norm.ctypes.data,
            self.l1.ctypes.data,
            0,
        )
        if status != 0:
            raise RuntimeError(f"railnet_lm_head_q8_build returned error code {status}")
        self.resid = resid * (1 + 1e-9)
        self.l1 *= 1 + 1e-9
        self.slack = 1e-9 * float(norm.max() + 1.0)  # times ||h||
        self.stats = {"calls": 0, "candidates": 0, "max_candidates": 0}

    def argmax_rows(self, hs) -> np.ndarray:
        """The token of every row of ``hs`` (n, hidden): ``argmax(tied_logits(rows, h))``."""
        return self.topk_rows(hs, 1)[0][:, 0]

    def topk_rows(self, hs, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``k`` largest logits of every row of ``hs`` (n, hidden), exactly: ``(ids,
        logits)``, each (n, k), by logit descending and token id ascending on a tie --
        what sorting the full ``tied_logits(rows, h)`` gives. The candidates are the rows
        whose upper bound reaches the k-th largest lower bound (less 2 slack): a row of the
        top k has its exact logit at least the k-th largest exact one, which is at least
        that lower bound; they are computed exactly and sorted. ``k = 1`` is the argmax."""
        hs = np.ascontiguousarray(np.atleast_2d(hs), dtype=np.float64)
        if hs.shape[1] != self.hidden:
            raise ValueError(
                f"h has {hs.shape[1]} values per row, the table's rows have {self.hidden}"
            )
        k = int(k)
        if not 0 < k <= self.vocab:
            raise ValueError(f"k = {k} is not in [1, {self.vocab}]")
        ids = np.empty((len(hs), k), dtype=np.int64)
        vals = np.empty((len(hs), k))
        if not np.isfinite(hs).all():  # NaN / inf: the full LM head's own order
            for j, h in enumerate(hs):
                ids[j], vals[j] = topk_exact(tied_logits(self.rows, h, fmt=self.fmt), k)
            return ids, vals
        for c0 in range(0, len(hs), self.MAX_N):
            chunk = hs[c0 : c0 + self.MAX_N]
            amax = np.abs(chunk).max(axis=1)
            g_scale = np.where(amax > 0, amax / 32767.0, 1.0)
            g = np.clip(np.rint(chunk / g_scale[:, None]), -32767, 32767).astype(np.int16)
            approx = np.empty((len(chunk), self.vocab))
            status = self._approx(
                self.q.ctypes.data,
                self.scale.ctypes.data,
                self.vocab,
                self.hidden,
                g.ctypes.data,
                g_scale.ctypes.data,
                len(chunk),
                approx.ctypes.data,
                0,
            )
            if status != 0:
                raise RuntimeError(f"railnet_lm_head_q8_approx returned error code {status}")
            hn = np.sqrt(np.einsum("ij,ij->i", chunk, chunk)) * (1 + 1e-12)
            for j, h in enumerate(chunk):
                slack = self.slack * hn[j]
                bound = self.resid * hn[j] + (self.l1 * (0.5 * g_scale[j]) + slack)
                lower = approx[j] - bound
                if k == 1:
                    kth = float(np.max(lower))
                else:
                    kth = float(np.partition(lower, self.vocab - k)[self.vocab - k])
                cand = np.flatnonzero(approx[j] + bound >= kth - 2 * slack)
                exact = tied_logits(self.rows[cand], h, fmt=self.fmt)
                local, vals[c0 + j] = topk_exact(exact, k)
                ids[c0 + j] = cand[local]  # cand ascending: a tie keeps the lower id first
                self.stats["calls"] += 1
                self.stats["candidates"] += int(cand.size)
                self.stats["max_candidates"] = max(self.stats["max_candidates"], int(cand.size))
        return ids, vals


def topk_exact(logits: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``k`` largest of ``logits`` and their indices, by value descending and index
    ascending on a tie, a NaN above everything (as ``np.argmax`` takes it): ``k = 1`` is
    ``np.argmax``."""
    logits = np.asarray(logits, dtype=np.float64)
    n = logits.size
    nan = np.isnan(logits)
    if k < n and not nan.any():
        # every index whose value reaches the k-th largest: ties at the edge included
        kth = np.partition(logits, n - k)[n - k]
        idx = np.flatnonzero(logits >= kth)
    else:
        idx = np.arange(n)
    order = np.lexsort((idx, -logits[idx], ~nan[idx]))[:k]
    return idx[order], logits[idx[order]]


_q8_lock = threading.Lock()


def start_q8_head(lookup):
    """Start building ``lookup``'s Q8ArgmaxHead in a background thread (it reads the whole
    table), once; returns its state, or None without one (``RAILNET_LM_HEAD_Q8=0``)."""
    import os

    with _q8_lock:
        state = getattr(lookup, "_q8_state", None)
        if state is None and os.environ.get("RAILNET_LM_HEAD_Q8", "1") != "0":
            rows = lookup._table() if hasattr(lookup, "_table") else lookup._rows
            state = lookup._q8_state = {"head": None, "thread": None}

            def build():
                try:
                    state["head"] = Q8ArgmaxHead(rows, lookup.fmt)
                except RuntimeError:
                    state["head"] = False

            state["thread"] = threading.Thread(target=build, name="q8-lm-head", daemon=True)
            state["thread"].start()
    return state


def q8_argmax_rows(lookup, hs, wait: bool = False) -> np.ndarray:
    """``argmax`` of ``lookup``'s LM head for each row of ``hs``: through its Q8ArgmaxHead
    once that is built -- in a background thread started on the first call or by
    ``start_q8_head`` (RailNetModel.preload), so the first tokens do not wait -- and from
    the full logits until then, or without the native library, or with
    ``RAILNET_LM_HEAD_Q8=0``. The tokens are the same either way. ``wait``: build it now
    instead."""
    state = start_q8_head(lookup)
    if state is not None and wait and state["thread"] is not None:
        state["thread"].join()
    head = state["head"] if state is not None else None
    if head:
        return head.argmax_rows(hs)
    return np.argmax(lookup.logits_rows(hs), axis=1)


def q8_topk_rows(lookup, hs, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``lookup``'s LM head's ``k`` largest logits for each row of ``hs``, exactly (ids and
    logits, (n, k) each, by logit descending, id ascending on a tie): through its
    Q8ArgmaxHead once built, from the full logits until then -- the same either way."""
    state = start_q8_head(lookup)
    head = state["head"] if state is not None else None
    if head:
        return head.topk_rows(hs, k)
    full = lookup.logits_rows(np.atleast_2d(hs))
    pairs = [topk_exact(row, k) for row in full]
    return np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])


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
        state = getattr(self, "_q8_state", None)
        if state is not None and state["thread"] is not None:
            state["thread"].join()  # the build reads the mapping
        self._q8_state = None  # its head holds a view on the mapping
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

    def argmax_rows(self, hs) -> np.ndarray:
        """``argmax(logits_rows(hs), axis=1)``, exactly, from an int8 copy of the table
        (Q8ArgmaxHead)."""
        return q8_argmax_rows(self, hs)

    def topk_rows(self, hs, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``k`` largest logits of each row of ``hs``, exactly (q8_topk_rows)."""
        return q8_topk_rows(self, hs, k)
