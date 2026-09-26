"""Embedding strategy for Stage 15: exact mmap row lookup.

The embedding matrix is NOT loaded densely and NOT compressed. It is mmap'd
from the safetensors file as a ``(vocab, hidden)`` uint16 view; rows are read
by fancy-indexing and the OS pages in only what is touched. The tied LM head
streams the same view in row chunks (never a full float materialization).
Compression: NOT CLAIMED (spec 50).
"""

import mmap

import numpy as np

from . import safetensors_reader as SR


def _bits_to_f64(bits: np.ndarray, fmt: str = "bf16") -> np.ndarray:
    """Decode 16-bit float patterns ("bf16" or "fp16") to float64 (exact)."""
    if fmt == "fp16":
        return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float64)
    if fmt != "bf16":
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    return (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


# Rows per LM-head chunk. Part of the numeric definition, not just a memory knob:
# BLAS dgemv's per-row result depends on how many rows it is given (blocking and
# threading), so a different chunk size changes low-order logit bits. 32768 is
# the value every recorded result was produced with.
LOGITS_CHUNK_ROWS = 32768


def tied_logits(
    rows: np.ndarray, h_last, chunk_rows: int = LOGITS_CHUNK_ROWS, fmt: str = "bf16"
) -> np.ndarray:
    """``logits = E @ h`` for a ``(vocab, hidden)`` uint16 view of BF16 (or, with
    ``fmt="fp16"``, FP16) patterns, in row chunks.

    Decodes each chunk into buffers reused across chunks instead of fresh
    temporaries per chunk (the page faults on those dominated the LM head).
    Bit-identical to ``_bits_to_f64(chunk, fmt) @ h`` at the same chunk size.
    """
    if fmt not in ("bf16", "fp16"):
        raise ValueError(f"unknown 16-bit float format {fmt!r}")
    h = np.asarray(h_last, dtype=np.float64)
    vocab, hidden = rows.shape
    out = np.empty(vocab, dtype=np.float64)
    n = min(chunk_rows, vocab)
    bits32 = np.empty((n, hidden), dtype=np.uint32) if fmt == "bf16" else None
    f64 = np.empty((n, hidden), dtype=np.float64)
    for start in range(0, vocab, chunk_rows):
        stop = min(start + chunk_rows, vocab)
        k = stop - start
        if bits32 is not None:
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
        return tied_logits(self._rows, h_last, chunk_rows, self.fmt)
