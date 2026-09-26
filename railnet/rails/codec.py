"""The 16-bit float format a rail basis is learned and routed in.

Rails and target weights share one bit format: a rail is a value of the tensor's
own dtype, and a route is exact when the float64 sum of its signed rails encodes
back to the target's bits. The learner, the route compiler and the repair passes
only ever meet that format through a ``RailCodec``: decode bits to values, encode
a value to bits, and decide exactness.

The codec is ambient rather than threaded through every helper: the pipeline is
some thirty functions deep and all of them work on one tensor in one format.
``use_codec(...)`` sets it for a block (a ``contextvars`` variable, so it is per
thread and per task); the default is BF16, and every BF16 result is bit-identical
to the code before codecs existed.

Formats:

* ``bf16`` -- encode is the float32 conversion followed by *truncation* to the top
  16 bits, and exactness is ``encode(value) == bits``: exactly what the BF16
  compiler has always done (SPEC section 2).
* ``fp16`` -- IEEE binary16. encode is numpy's round-to-nearest-even conversion
  straight from float64, and exactness is stricter: the reconstructed float64
  must *equal* the target's value (signed zeros told apart), so a rail sum never
  stands in for a weight it merely rounds to. Sums of up to four fp16 values are
  exact in float64 (11-bit significands, exponents within 2^-24 .. 2^15), so an
  exact route reproduces the weight itself.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from typing import Iterator

import numpy as np

from railnet.dtypes.bf16 import (
    bf16_array_to_float32,
    bf16_bits_to_float32,
    float32_to_bf16_bits,
    fp32_array_to_bf16_bits,
)


class RailCodec:
    """Bit format of rails and targets (16-bit patterns stored as uint16)."""

    name = ""

    def to_f32(self, bits: np.ndarray) -> np.ndarray:
        """Decode an array of bit patterns (exact: every supported format fits in float32)."""
        raise NotImplementedError

    def to_f64(self, bits: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):  # NaN patterns decode to NaN, quietly
            return self.to_f32(np.asarray(bits, dtype=np.uint16)).astype(np.float64)

    def bits_to_f64(self, bits: int) -> float:
        raise NotImplementedError

    def encode(self, value: float) -> int:
        """The format's own conversion of one value to bits."""
        raise NotImplementedError

    def encode_array(self, values: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def exact(self, bits: int, value: float) -> bool:
        """Whether ``value`` (a route's float64 reconstruction) is exact for ``bits``."""
        raise NotImplementedError

    def exact_array(self, bits: np.ndarray, values: np.ndarray) -> np.ndarray:
        """``exact`` elementwise: bit patterns against float64 reconstructions."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"RailCodec({self.name})"


class Bf16Codec(RailCodec):
    name = "bf16"

    def to_f32(self, bits: np.ndarray) -> np.ndarray:
        return bf16_array_to_float32(np.asarray(bits, dtype=np.uint16))

    def bits_to_f64(self, bits: int) -> float:
        return float(bf16_bits_to_float32(int(bits)))

    def encode(self, value: float) -> int:
        return float32_to_bf16_bits(value)

    def encode_array(self, values: np.ndarray) -> np.ndarray:
        return fp32_array_to_bf16_bits(np.asarray(values))

    def exact(self, bits: int, value: float) -> bool:
        return int(bits) == int(float32_to_bf16_bits(value))

    def exact_array(self, bits: np.ndarray, values: np.ndarray) -> np.ndarray:
        return fp32_array_to_bf16_bits(np.asarray(values, dtype=np.float32)) == bits


class Fp16Codec(RailCodec):
    name = "fp16"

    def to_f32(self, bits: np.ndarray) -> np.ndarray:
        return np.asarray(bits, dtype=np.uint16).view(np.float16).astype(np.float32)

    def bits_to_f64(self, bits: int) -> float:
        return float(np.uint16(int(bits)).view(np.float16))

    def encode(self, value: float) -> int:
        with np.errstate(over="ignore"):  # out of range -> inf bits, never exact
            return int(np.float16(float(value)).view(np.uint16))

    def encode_array(self, values: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.asarray(values, dtype=np.float64).astype(np.float16).view(np.uint16)

    def exact(self, bits: int, value: float) -> bool:
        return (
            int(bits) == self.encode(value)
            and float(value) == self.bits_to_f64(bits)
            and np.isfinite(value)
        )

    def exact_array(self, bits: np.ndarray, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        bits = np.asarray(bits, dtype=np.uint16)
        return (
            (self.encode_array(values) == bits)
            & (values == self.to_f64(bits))
            & np.isfinite(values)
        )


BF16_CODEC = Bf16Codec()
FP16_CODEC = Fp16Codec()
_CODECS = {c.name: c for c in (BF16_CODEC, FP16_CODEC)}

_current: contextvars.ContextVar[RailCodec] = contextvars.ContextVar(
    "railnet_rail_codec", default=BF16_CODEC
)


def codec_for(dtype: str) -> RailCodec:
    """The codec of a float dtype name; NotImplementedError for any other dtype."""
    try:
        return _CODECS[str(dtype).lower()]
    except KeyError:
        raise NotImplementedError(
            f"no rail codec for dtype={dtype!r}; float rails support {sorted(_CODECS)}"
        ) from None


def current_codec() -> RailCodec:
    return _current.get()


@contextmanager
def use_codec(codec: RailCodec | str) -> Iterator[RailCodec]:
    """Run the enclosed rail learning / routing in ``codec``'s format."""
    c = codec_for(codec) if isinstance(codec, str) else codec
    token = _current.set(c)
    try:
        yield c
    finally:
        _current.reset(token)
