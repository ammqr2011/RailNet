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


_NATIVE_UNSET = object()
_native_fn = _NATIVE_UNSET
# per format: (significand, 0 for a dead pattern; effective exponent) as int32 for the
# native kernel
_NATIVE_TABLES = {
    fmt: (
        np.ascontiguousarray(np.where(t[2], t[0], 0).astype(np.int32)),
        np.ascontiguousarray(t[1].astype(np.int32)),
    )
    for fmt, t in _TABLES.items()
}


def _native_exact():
    """``railnet_exact_linear_f32`` from the native library, or None (looked up once)."""
    global _native_fn
    if _native_fn is _NATIVE_UNSET:
        fn = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            fn = getattr(dll, "railnet_exact_linear_f32", None) if dll is not None else None
            if fn is not None:
                import ctypes

                fn.restype = ctypes.c_int
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int64,
                    ctypes.c_int64,
                    ctypes.c_void_p,
                    ctypes.c_int64,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
        except Exception:
            fn = None
        _native_fn = fn
    return _native_fn


def exponent_range(w_bits: np.ndarray, fmt: str = "bf16") -> tuple[int, int]:
    """(e0, e1): the smallest and largest effective exponent of the live weights (e1 = 0:
    every weight is zero); raises for Inf or NaN."""
    _sig, _eeff, _live, emin_t, emax_t, nonfinite_t = _TABLES[fmt]
    w = np.asarray(w_bits, dtype=np.uint16)
    if nonfinite_t.take(w).any():
        raise ValueError("weights contain Inf or NaN")
    return int(emin_t.take(w).min()), int(emax_t.take(w).max())


def exact_linear_f32(
    w_bits: np.ndarray,
    q: np.ndarray,
    fmt: str = "bf16",
    native: bool | None = None,
    e_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, int]:
    """float32 values of round(sum_i W_i q_i) for BF16 (or FP16) weight bits (out, in) and
    integer activations q (T, in), |q| < 2^31, in <= 8192. Returns (values scaled by
    2^-e0, e0): the true result is values * 2^(e0 - rail_scale_exp(fmt)).

    ``native``: the C kernel (``railnet_exact_linear_f32``: per output an integer bucket
    per exponent, one rounding), when the library has it (None: if available); False:
    the numpy reference below. The two give the same bits (tests). ``e_range``: the
    weights' ``exponent_range`` when the caller already has it."""
    w = np.asarray(w_bits, dtype=np.uint16)
    if w.shape[1] > 8192:
        raise ValueError("exactness bound assumes at most 8192 inputs")
    e0, e1 = e_range if e_range is not None else exponent_range(w, fmt)
    if e1 == 0:  # all zero
        return np.zeros((q.shape[0], w.shape[0]), dtype=np.float32), 0
    q = np.asarray(q, dtype=np.int64)
    if np.abs(q).max(initial=0) >= 1 << 31:
        raise ValueError("activations must be below 2^31 in magnitude")
    fn = _native_exact() if native is not False else None
    if native and fn is None:
        raise RuntimeError("the native exact kernel is not available")
    if fn is not None:
        sig_n, eeff_n = _NATIVE_TABLES[fmt]
        wc = np.ascontiguousarray(w)
        qt = np.ascontiguousarray(q.T)  # (in, T): a weight's tokens side by side
        out = np.empty((q.shape[0], w.shape[0]), dtype=np.uint32)
        status = fn(
            wc.ctypes.data,
            w.shape[0],
            w.shape[1],
            qt.ctypes.data,
            q.shape[0],
            sig_n.ctypes.data,
            eeff_n.ctypes.data,
            e0,
            e1 - e0 + 1,
            out.ctypes.data,
            0,
        )
        if status != 0:
            raise RuntimeError(f"railnet_exact_linear_f32 returned error code {status}")
        return out.view(np.float32), e0
    total = _exact_total(w, q, fmt, e0, e1)
    bits = np.asarray(_to_f32_bits(total), dtype=np.uint32)
    return bits.view(np.float32), e0


def _exact_total(w: np.ndarray, q: np.ndarray, fmt: str, e0: int, e1: int) -> np.ndarray:
    """The exact sums sum_i sig_i 2^(eeff_i - e0) q_i as Python integers, (T, out): the
    activations in two 16-bit halves, the weights in bands of BANDS[fmt] binades, every band
    x half product an exact float64 sum below 2^53."""
    sig_t, eeff_t, live_t, _emin, _emax, _nonfinite = _TABLES[fmt]
    band = BANDS[fmt]
    halves = [((q & 0xFFFF).astype(np.float64), 0), ((q >> 16).astype(np.float64), 16)]
    total = np.zeros((q.shape[0], w.shape[0]), dtype=object)
    for lo in range(e0, e1 + 1, band):
        in_band = live_t & (eeff_t >= lo) & (eeff_t < lo + band)
        lut = np.where(in_band, sig_t * np.exp2(np.where(in_band, eeff_t - lo, 0)), 0.0)
        wb = lut.take(w)  # one gather per band
        for xh, sh in halves:
            part = xh @ wb.T  # exact: every term and the sum stay below 2^53
            total = total + (part.astype(np.int64).astype(object) * (1 << (lo - e0 + sh)))
    return total


def _native_symbol(name: str, argtypes: list):
    """A function of the native library with its argument types, or None."""
    try:
        import ctypes

        from railnet.runtime.linear import _load_cpp_module

        dll = _load_cpp_module()
        fn = getattr(dll, name, None) if dll is not None else None
        if fn is not None:
            fn.restype = ctypes.c_int
            fn.argtypes = argtypes
        return fn
    except Exception:
        return None


def _native_s128():
    import ctypes

    p, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32
    return _native_symbol(
        "railnet_exact_linear_s128", [p, i64, i64, p, i64, p, p, i32, i32, p, p, p, i32]
    )


_S128_MASK = (1 << 64) - 1


def split_s128(total) -> tuple[np.ndarray, np.ndarray]:
    """Python integers (any shape) -> (lo uint64, hi int64): n = lo + hi * 2^64. Raises if
    one does not fit in 128 bits (two's complement)."""
    t = np.asarray(total, dtype=object)
    lo = np.frompyfunc(lambda n: int(n) & _S128_MASK, 1, 1)(t)
    hi = np.frompyfunc(lambda n: int(n) >> 64, 1, 1)(t)
    if t.size and (max(hi.flat) >= 1 << 63 or min(hi.flat) < -(1 << 63)):
        raise OverflowError("an exact sum does not fit in 128 bits")
    return np.asarray(lo, dtype=np.uint64).reshape(t.shape), np.asarray(hi, dtype=np.int64).reshape(
        t.shape
    )


def join_s128(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """(lo uint64, hi int64) -> Python integers lo + hi * 2^64 (object array)."""
    lo_o = np.asarray(lo, dtype=np.uint64).astype(object)
    hi_o = np.asarray(hi, dtype=np.int64).astype(object)
    return lo_o + hi_o * (1 << 64)


def s128_to_f32_bits(lo: np.ndarray, hi: np.ndarray, native: bool | None = None) -> np.ndarray:
    """128-bit integers lo + hi * 2^64 rounded once to float32 bits (nearest even), as
    ``int_to_f32_bits`` rounds them."""
    lo = np.ascontiguousarray(lo, dtype=np.uint64)
    hi = np.ascontiguousarray(hi, dtype=np.int64)
    if lo.shape != hi.shape:
        raise ValueError("lo and hi must have one shape")
    fn = None
    if native is not False:
        import ctypes

        fn = _native_symbol(
            "railnet_s128_to_f32_bits", [ctypes.c_void_p] * 2 + [ctypes.c_int64, ctypes.c_void_p]
        )
    if native and fn is None:
        raise RuntimeError("the native library has no railnet_s128_to_f32_bits")
    if fn is None:
        return np.asarray(_to_f32_bits(join_s128(lo, hi)), dtype=np.uint32).reshape(lo.shape)
    out = np.empty(lo.shape, dtype=np.uint32)
    status = fn(lo.ctypes.data, hi.ctypes.data, lo.size, out.ctypes.data)
    if status != 0:
        raise RuntimeError(f"railnet_s128_to_f32_bits returned error code {status}")
    return out


def exact_linear_s128(
    w_bits: np.ndarray,
    q: np.ndarray,
    fmt: str = "bf16",
    native: bool | None = None,
    e_range: tuple[int, int] | None = None,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """``exact_linear_f32`` and the exact sums it rounded: ``(values scaled by 2^-e0, e0,
    s_lo, s_hi)``, the sum S[t, o] = s_lo + s_hi * 2^64 (uint64 and int64, (T, out) each;
    a receipt records them: railnet/verification/receipts.py). The values are
    ``s128_to_f32_bits(s_lo, s_hi)``."""
    w = np.asarray(w_bits, dtype=np.uint16)
    if w.shape[1] > 8192:
        raise ValueError("exactness bound assumes at most 8192 inputs")
    e0, e1 = e_range if e_range is not None else exponent_range(w, fmt)
    T, n_out = q.shape[0], w.shape[0]
    if e1 == 0:
        z = np.zeros((T, n_out), dtype=np.uint64)
        return np.zeros((T, n_out), dtype=np.float32), 0, z, z.astype(np.int64)
    q = np.asarray(q, dtype=np.int64)
    if np.abs(q).max(initial=0) >= 1 << 31:
        raise ValueError("activations must be below 2^31 in magnitude")
    fn = _native_s128() if native is not False else None
    if native and fn is None:
        raise RuntimeError("the native library has no railnet_exact_linear_s128")
    if fn is None:
        lo, hi = split_s128(_exact_total(w, q, fmt, e0, e1))
        return s128_to_f32_bits(lo, hi, native=False).view(np.float32), e0, lo, hi
    sig_n, eeff_n = _NATIVE_TABLES[fmt]
    wc = np.ascontiguousarray(w)
    qt = np.ascontiguousarray(q.T)
    out = np.empty((T, n_out), dtype=np.uint32)
    lo = np.empty((T, n_out), dtype=np.uint64)
    hi = np.empty((T, n_out), dtype=np.int64)
    status = fn(
        wc.ctypes.data,
        n_out,
        w.shape[1],
        qt.ctypes.data,
        T,
        sig_n.ctypes.data,
        eeff_n.ctypes.data,
        e0,
        e1 - e0 + 1,
        out.ctypes.data,
        lo.ctypes.data,
        hi.ctypes.data,
        0,
    )
    if status == -3:
        raise OverflowError("an exact sum does not fit in 128 bits")
    if status != 0:
        raise RuntimeError(f"railnet_exact_linear_s128 returned error code {status}")
    return out.view(np.float32), e0, lo, hi


class Bf16wCardEmulator:
    """Linears of a BF16-weight card, computed as the card computes them."""

    def __init__(self, model_file: str, act_w: int = 32, cache: bool = False):
        self.model_file = str(model_file)
        self.act_w = int(act_w)
        self.cache = cache
        self._bits: dict = {}
        self._e_range: dict = {}  # per weight: its exponent_range, found once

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
        bits = w.view(np.uint16)
        if name not in self._e_range:
            self._e_range[name] = exponent_range(bits, fmt)
        f32, e0 = exact_linear_f32(bits, q, fmt, e_range=self._e_range[name])
        return f32.astype(np.float64) * 2.0 ** (e0 - rail_scale_exp(fmt)) * scales

    def lm_head_topk(self, name: str, x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """The LM head on the card with its top-k unit: each row of ``x``'s logits
        (``linear``) reduced to the k largest as the unit keeps them (``card_topk``) --
        ``(ids, values)``, (n, k) each; the card returns these instead of the vocabulary's
        logits."""
        from railnet.runtime.card_lm_head import card_topk

        z = self.linear(name, x)
        pairs = [card_topk(row, k) for row in z]
        return np.stack([a for a, _ in pairs]), np.stack([b for _, b in pairs])


__all__ = [
    "Bf16wCardEmulator",
    "exact_linear_f32",
    "exact_linear_s128",
    "exponent_range",
    "join_s128",
    "s128_to_f32_bits",
    "split_s128",
]
