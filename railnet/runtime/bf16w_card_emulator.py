"""Bit-exact software model of the BF16-weight card's linear layers.

A BF16-weight card (``RailNetTop(datapath="bf16w")``, hardware/rtl/bf16w_tile.py)
holds a tensor's own BF16 rails and routes. For each output it computes the exact
integer sum ``sum_r G_r * sig_r << shift_r`` over the 32-bit block-fixed activations
and rounds it once to float32; the host applies two powers of two. Because every
rail sum equals its weight exactly (0 of Gemma3 1B's 697,761,792 weights differ,
research/route_value_exactness.py), that is the exact dot product of the BF16
weights with the fixed-point activations, rounded once:

    y = round_to_float32( sum_i W_i * q_i ) * scale_x

This computes that from the BF16 weight bits directly, and exactly: the activations
split into two 16-bit halves and the weights into bands of 16 binades, each
band x half product is an exact integer sum below 2^53 in float64 (so BLAS may add
in any order), and the partial sums are combined in Python integers before the one
rounding (``int_to_f32_bits``: no double rounding). tests/unit/test_bf16w_card_emulator.py
checks it against the tile's golden model built from rails and routes, which the RTL
matches bit for bit (tests/hardware/test_bf16w_card_cosim.py).

    model = RailNetModel.from_source("model.safetensors")
    model.attach_card(Bf16wCardEmulator("model.safetensors"))
    model.generate("The capital of France is", backend="card")
"""

from __future__ import annotations

import numpy as np

from railnet.runtime.bf16_tile_model import block_fixed, int_to_f32_bits

BAND = 16  # binades per weight band; 8-bit significand x 16-bit half x 2^15 < 2^40
_to_f32_bits = np.frompyfunc(int_to_f32_bits, 1, 1)

# Every BF16 bit pattern decoded once: signed significand, effective exponent.
_ALL = np.arange(1 << 16, dtype=np.int64)
_E = (_ALL >> 7) & 0xFF
_SIG = np.where(_ALL & 0x8000, -1, 1) * ((_ALL & 0x7F) | np.where(_E != 0, 0x80, 0))
_EEFF = np.maximum(_E, 1)
_LIVE = (_SIG != 0) & (_E != 0xFF)
_EMIN = np.where(_LIVE, _EEFF, 0xFF).astype(np.uint8)  # dead patterns never set the minimum
_EMAX = np.where(_LIVE, _EEFF, 0).astype(np.uint8)
_NONFINITE = _E == 0xFF


def exact_linear_f32(w_bits: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, int]:
    """float32 values of round(sum_i W_i q_i) for BF16 weight bits (out, in) and integer
    activations q (T, in), |q| < 2^31, in <= 8192. Returns (values scaled by 2^-e0, e0):
    the true result is values * 2^(e0 - 134)."""
    w = np.asarray(w_bits, dtype=np.uint16)
    if w.shape[1] > 8192:
        raise ValueError("exactness bound assumes at most 8192 inputs")
    if _NONFINITE.take(w).any():
        raise ValueError("weights contain Inf or NaN")
    e0, e1 = int(_EMIN.take(w).min()), int(_EMAX.take(w).max())
    if e1 == 0:  # all zero
        return np.zeros((q.shape[0], w.shape[0]), dtype=np.float32), 0
    q = np.asarray(q, dtype=np.int64)
    halves = [((q & 0xFFFF).astype(np.float64), 0), ((q >> 16).astype(np.float64), 16)]
    total = np.zeros((q.shape[0], w.shape[0]), dtype=object)
    for lo in range(e0, e1 + 1, BAND):
        in_band = _LIVE & (_EEFF >= lo) & (_EEFF < lo + BAND)
        lut = np.where(in_band, _SIG * np.exp2(np.where(in_band, _EEFF - lo, 0)), 0.0)  # |.| < 2^23
        wb = lut.take(w)  # one gather per band
        for xh, sh in halves:
            part = xh @ wb.T  # exact: |terms| < 2^39, at most 2^13 of them
            total = total + (part.astype(np.int64).astype(object) * (1 << (lo - e0 + sh)))
    bits = np.asarray(_to_f32_bits(total), dtype=np.uint32)
    return bits.view(np.float32), e0


class Bf16wCardEmulator:
    """Linears of a BF16-weight card, computed as the card computes them."""

    def __init__(self, model_file: str, act_w: int = 32, cache: bool = False):
        self.model_file = str(model_file)
        self.act_w = int(act_w)
        self.cache = cache
        self._bits: dict = {}

    def _weight_bits(self, name: str) -> np.ndarray:
        if name in self._bits:
            return self._bits[name]
        from railnet.safetensors_reader import read_tensor_raw

        raw, shape = read_tensor_raw(name, model_file=self.model_file)
        bits = np.asarray(raw, dtype=np.uint16).reshape(shape)
        if self.cache:
            self._bits[name] = bits
        return bits

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        """Float in, float out: per-vector 32-bit block fixed point, the card's exact
        sum rounded once to float32, then the two powers of two."""
        x = np.atleast_2d(np.asarray(x, dtype=np.float64))
        qs = [block_fixed(v, self.act_w) for v in x]
        q = np.stack([a for a, _ in qs])
        scales = np.array([s for _, s in qs])[:, None]
        f32, e0 = exact_linear_f32(self._weight_bits(name), q)
        return f32.astype(np.float64) * 2.0 ** (e0 - 134) * scales


__all__ = ["Bf16wCardEmulator", "exact_linear_f32"]
