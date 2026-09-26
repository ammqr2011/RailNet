"""Bit-exact software model of the exact-weight (BF16 or FP16) card's linear layers.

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

from railnet.runtime.bf16_tile_model import RAIL_FORMATS, block_fixed, int_to_f32_bits

# Binades per weight band. A band x 16-bit-half product must be an exact float64 sum of
# at most 2^13 terms: (significand bits) + 16 + (BAND - 1) + 13 <= 52. BF16 (8-bit
# significand): 16; FP16 (11-bit): 13.
BANDS = {"bf16": 16, "fp16": 13}
BAND = BANDS["bf16"]
_to_f32_bits = np.frompyfunc(int_to_f32_bits, 1, 1)


def _decode_tables(fmt: str) -> tuple:
    """Every 16-bit pattern of the format decoded once: signed significand, effective
    exponent, live (finite, non-zero), exponent min/max keys, non-finite."""
    mant_bits, exp_bits, _ = RAIL_FORMATS[fmt]
    top = (1 << exp_bits) - 1
    all_ = np.arange(1 << 16, dtype=np.int64)
    e = (all_ >> mant_bits) & top
    sig = np.where(all_ & 0x8000, -1, 1) * (
        (all_ & ((1 << mant_bits) - 1)) | np.where(e != 0, 1 << mant_bits, 0)
    )
    eeff = np.maximum(e, 1)
    live = (sig != 0) & (e != top)
    emin = np.where(live, eeff, top).astype(np.uint8)  # dead patterns never set the minimum
    emax = np.where(live, eeff, 0).astype(np.uint8)
    return sig, eeff, live, emin, emax, e == top


_TABLES = {fmt: _decode_tables(fmt) for fmt in RAIL_FORMATS}
_SIG, _EEFF, _LIVE, _EMIN, _EMAX, _NONFINITE = _TABLES["bf16"]


def exact_linear_f32(
    w_bits: np.ndarray, q: np.ndarray, fmt: str = "bf16"
) -> tuple[np.ndarray, int]:
    """float32 values of round(sum_i W_i q_i) for BF16 (or FP16) weight bits (out, in) and
    integer activations q (T, in), |q| < 2^31, in <= 8192. Returns (values scaled by
    2^-e0, e0): the true result is values * 2^(e0 - rail_scale_exp(fmt))."""
    sig_t, eeff_t, live_t, emin_t, emax_t, nonfinite_t = _TABLES[fmt]
    band = BANDS[fmt]
    w = np.asarray(w_bits, dtype=np.uint16)
    if w.shape[1] > 8192:
        raise ValueError("exactness bound assumes at most 8192 inputs")
    if nonfinite_t.take(w).any():
        raise ValueError("weights contain Inf or NaN")
    e0, e1 = int(emin_t.take(w).min()), int(emax_t.take(w).max())
    if e1 == 0:  # all zero
        return np.zeros((q.shape[0], w.shape[0]), dtype=np.float32), 0
    q = np.asarray(q, dtype=np.int64)
    halves = [((q & 0xFFFF).astype(np.float64), 0), ((q >> 16).astype(np.float64), 16)]
    total = np.zeros((q.shape[0], w.shape[0]), dtype=object)
    for lo in range(e0, e1 + 1, band):
        in_band = live_t & (eeff_t >= lo) & (eeff_t < lo + band)
        lut = np.where(in_band, sig_t * np.exp2(np.where(in_band, eeff_t - lo, 0)), 0.0)
        wb = lut.take(w)  # one gather per band
        for xh, sh in halves:
            part = xh @ wb.T  # exact: every term and the sum stay below 2^53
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
        """The weight's 16-bit patterns: uint16 for BF16, viewed as float16 for FP16
        (the dtype carries the format)."""
        if name in self._bits:
            return self._bits[name]
        from railnet.safetensors_reader import read_tensor_bits

        raw, shape, fmt = read_tensor_bits(name, model_file=self.model_file)
        bits = np.asarray(raw, dtype=np.uint16).reshape(shape)
        if fmt == "fp16":
            bits = bits.view(np.float16)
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
        from railnet.runtime.bf16_tile_model import rail_scale_exp

        w = self._weight_bits(name)
        fmt = "fp16" if w.dtype == np.float16 else "bf16"
        f32, e0 = exact_linear_f32(w.view(np.uint16), q, fmt)
        return f32.astype(np.float64) * 2.0 ** (e0 - rail_scale_exp(fmt)) * scales


__all__ = ["Bf16wCardEmulator", "exact_linear_f32"]
