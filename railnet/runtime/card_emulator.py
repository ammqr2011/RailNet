"""Bit-exact software model of the RailNet card's linear layers.

The card computes each linear as int8 weights x int16 activations with a
32-bit saturating result (StageBInt8 clamps its accumulator), and the host
dequantizes. ``CardEmulator`` reads the same card image the card is loaded
from (``railnet.artifacts.card_image``) and returns exactly the integers the
card returns -- tests/hardware/test_card_emulator.py checks that against the
RTL (RtlSimBridge) layer by layer -- so a whole model can be run through the
card's arithmetic on a CPU, with no card and no RTL simulation:

    model = RailNetModel.from_source("model.safetensors")
    model.attach_card("model.rncard")
    model.generate("The capital of France is", backend="card")

Norms, attention, embedding and the LM head stay in float64: on a real system
they run on the host too. This is the INT8 path; RailNet's lossless BF16 path is
the ``rail`` backend.
"""

from __future__ import annotations

import numpy as np

INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def quantize_activations(x: np.ndarray, act_max: int = 32767) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector int16 activations and their scales ([T, in] -> x16 [T, in], xs [T, 1])."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    xs = np.max(np.abs(x), axis=1, keepdims=True) / act_max
    xs[xs == 0] = 1.0
    return np.clip(np.round(x / xs), -32768, 32767), xs


def dequantize(acc: np.ndarray, xs: np.ndarray, row_scale: np.ndarray) -> np.ndarray:
    """The card's integers back to floats: one operation order, shared by every card backend."""
    return acc * xs * row_scale[None, :]


class CardEmulator:
    """Per-layer INT8 linears from a card image, computed as the card computes them."""

    def __init__(self, image, act_max: int = 32767):
        from railnet.artifacts.card_image import CardImage

        self.image = image if isinstance(image, CardImage) else CardImage(str(image))
        if not 0 < act_max <= 32767:
            raise ValueError("act_max must fit int16")
        self.act_max = int(act_max)
        self._layers: dict = {}
        self.saturated = 0
        self.outputs = 0

    def _layer(self, name: str):
        if name not in self._layers:
            layer = self.image.layer(name)
            self._layers[name] = (layer.int8_weights().astype(np.int8), layer.scale.copy())
        return self._layers[name]

    def integer_linear(self, name: str, x16: np.ndarray) -> np.ndarray:
        """The card's int32 results for int16 activations x16 ([T, in] or [in])."""
        w, _scale = self._layer(name)
        x = np.asarray(x16, dtype=np.float64)
        if np.any(np.abs(x) > 32767) or not np.array_equal(x, np.round(x)):
            raise ValueError("activations must be int16 integers")
        # |products| < 2^22 and |sums| < 2^53: float64 BLAS gives the exact integer dot product.
        acc = x @ w.T.astype(np.float64)
        sat = (acc > INT32_MAX) | (acc < INT32_MIN)
        self.saturated += int(sat.sum())
        self.outputs += int(acc.size)
        return np.clip(acc, INT32_MIN, INT32_MAX).astype(np.int64)

    def quantize(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-vector int16 activations and their scales, as the host driver does."""
        return quantize_activations(x, self.act_max)

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        """Float in, float out: quantize, run the card's integer linear, dequantize."""
        x16, xs = self.quantize(x)
        _w, scale = self._layer(name)
        return dequantize(self.integer_linear(name, x16), xs, scale)
