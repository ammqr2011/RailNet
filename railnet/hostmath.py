"""The host's float64 math, the same bits on every machine.

The linears are exact and the LM head sums in a defined order (``LM_HEAD_ORDER_VERSION``),
but the rest of the host's work went through numpy's own math, which is not the same
everywhere: its exp, tanh and power run SIMD code picked for the CPU (AVX-512, AVX2 or SSE
give different last bits -- exp differs in 4.7 % of values between an AVX-512 machine and
one without, tanh in 27 % between AVX2 and SSE), sin and cos come from the platform's C
library (glibc, the Windows CRT), and the attention's matrix products run OpenBLAS's kernel
for the CPU (a Haswell or Zen kernel against a Skylake-X one: 90 % of the scores differ).
On this machine and two emulated others, 98 % of Gemma3 1B's hidden states differed in
their last bits (research/host_cross_machine.py, results/host_cross_machine.json).

Each function here is defined by elementwise IEEE-754 operations -- add, subtract,
multiply, divide, compare, round-to-integer, scale by a power of two -- each of which
every machine rounds alike, in a fixed order. ``HOST_MATH_VERSION`` names this order; the
native library (railnet/csrc/rail_kernel.cpp, ``railnet_host_*``) implements the same
operations in the same order, compiled without contraction into fused multiply-adds, so
it gives these bits too (tests/unit/test_hostmath.py), and is used when it is built.

* ``exp``, ``tanh``: range reduction by ln 2 (Cody-Waite) and a degree-13 Taylor
  polynomial, within ~2 ulp of the true value; ``gelu_tanh`` (the MLP's GELU, times the
  up projection) in one native pass.
* ``sincos``, ``log``, ``power``: for the rotary tables (computed once per position).
* ``attn_scores``: the scores q . k, each dot in eight lanes (lane j takes the terms
  whose index is j mod 8, in increasing index) combined as ((l0 + l1) + (l2 + l3)) +
  ((l4 + l5) + (l6 + l7)) -- the LM head's order.
* ``attn_mix``: the probabilities' weighted sum of the values, each column summed from
  +0.0 in increasing key order.

* ``softmax``: exp, then the sum in the same eight-lane order -- so keys masked at the end
  of a row add nothing, and a prompt run whole, in chunks or row by row gives the same bits.

The reduction left to numpy (RMSNorm's sum of squares) is its own pairwise loop, the same
code on every instruction set (checked: identical bits with AVX-512, AVX2 and SSE targets).
"""

from __future__ import annotations

import numpy as np

HOST_MATH_VERSION = 2  # 2: softmax's sum in the eight-lane order (1: numpy's pairwise sum)
LANES = 8

_h = float.fromhex
_LN2_HI = _h("0x1.62e42fee00000p-1")  # ln 2's leading 21 bits: k * _LN2_HI is exact
_LN2_LO = _h("0x1.a39ef35793c76p-33")
_INV_LN2 = _h("0x1.71547652b82fep+0")
_EXP_HI = _h("0x1.62e42fefa39efp+9")  # exp(x) overflows above this
_EXP_LO = _h("-0x1.74910d52d3051p+9")  # and is +0 below this
_TANH_ONE = 22.0  # tanh(x) rounds to 1 from here
# 1/n!, n = 0..13
_INV_FACT = tuple(
    _h(c)
    for c in (
        "0x1.0000000000000p+0",
        "0x1.0000000000000p+0",
        "0x1.0000000000000p-1",
        "0x1.5555555555555p-3",
        "0x1.5555555555555p-5",
        "0x1.1111111111111p-7",
        "0x1.6c16c16c16c17p-10",
        "0x1.a01a01a01a01ap-13",
        "0x1.a01a01a01a01ap-16",
        "0x1.71de3a556c734p-19",
        "0x1.27e4fb7789f5cp-22",
        "0x1.ae64567f544e4p-26",
        "0x1.1eed8eff8d898p-29",
        "0x1.6124613a86d09p-33",
    )
)
# pi/2 in three 33-bit parts: k * part is exact for |k| < 2**20
_PIO2 = (_h("0x1.921fb54400000p+0"), _h("0x1.0b4611a600000p-34"), _h("0x1.3198a2e000000p-69"))
_INV_PIO2 = _h("0x1.45f306dc9c883p-1")
_SINCOS_MAX = 1.0e6
_SIN_C = tuple(_h(c) for c in (  # (-1)^n / (2n+1)!, n = 0..8
    "0x1.0000000000000p+0", "-0x1.5555555555555p-3", "0x1.1111111111111p-7",
    "-0x1.a01a01a01a01ap-13", "0x1.71de3a556c734p-19", "-0x1.ae64567f544e4p-26",
    "0x1.6124613a86d09p-33", "-0x1.ae7f3e733b81fp-41", "0x1.952c77030ad4ap-49",
))  # fmt: skip
_COS_C = tuple(_h(c) for c in (  # (-1)^n / (2n)!, n = 0..9
    "0x1.0000000000000p+0", "-0x1.0000000000000p-1", "0x1.5555555555555p-5",
    "-0x1.6c16c16c16c17p-10", "0x1.a01a01a01a01ap-16", "-0x1.27e4fb7789f5cp-22",
    "0x1.1eed8eff8d898p-29", "-0x1.93974a8c07c9dp-37", "0x1.ae7f3e733b81fp-45",
    "-0x1.6827863b97d97p-53",
))  # fmt: skip
_LOG_C = tuple(_h(c) for c in (  # 2 / (2n+1), n = 1..12
    "0x1.5555555555555p-1", "0x1.999999999999ap-2", "0x1.2492492492492p-2",
    "0x1.c71c71c71c71cp-3", "0x1.745d1745d1746p-3", "0x1.3b13b13b13b14p-3",
    "0x1.1111111111111p-3", "0x1.e1e1e1e1e1e1ep-4", "0x1.af286bca1af28p-4",
    "0x1.8618618618618p-4", "0x1.642c8590b2164p-4", "0x1.47ae147ae147bp-4",
))  # fmt: skip
_SQRT_HALF = _h("0x1.6a09e667f3bcdp-1")


def _horner(r: np.ndarray, coeffs) -> np.ndarray:
    """sum_n coeffs[n] r^n, as h = (h * r) + c from the highest coefficient down."""
    h = np.full_like(r, coeffs[-1])
    for c in coeffs[-2::-1]:
        h *= r
        h += c
    return h


def _pow2(k: np.ndarray) -> np.ndarray:
    """2**k exactly, for integer-valued k in [-1022, 1023]."""
    return np.ldexp(1.0, k.astype(np.int32))


def _scale2(p: np.ndarray, k: np.ndarray) -> np.ndarray:
    """p * 2**k rounded once, for p in [0.5, 2) and integer-valued k in [-1100, 1100]: one
    exact multiply into the normal range, then (outside it) one that rounds."""
    hi, lo = k > 1023, k < -1022
    out = p * _pow2(np.where(hi, k - 1023, np.where(lo, k + 1022, k)))
    with np.errstate(over="ignore", under="ignore"):
        out = np.where(hi, out * _h("0x1p+1023"), out)
        return np.where(lo, out * _h("0x1p-1022"), out)


def _reduce_ln2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k = np.rint(x * _INV_LN2)
    return k, (x - k * _LN2_HI) - k * _LN2_LO


def _exp_core(x: np.ndarray) -> np.ndarray:
    """exp(x) for x in [_EXP_LO, _EXP_HI]."""
    k, r = _reduce_ln2(x)
    return _scale2(_horner(r, _INV_FACT), k)


def _expm1_core(y: np.ndarray) -> np.ndarray:
    """exp(y) - 1 for y in [0, 44]: 2**k * expm1(r) + (2**k - 1), both terms exact but the sum."""
    k, r = _reduce_ln2(y)
    q = _horner(r, _INV_FACT[1:])
    q *= r
    s = _pow2(k)
    return s * q + (s - 1.0)


def _f64(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def exp_reference(x) -> np.ndarray:
    """exp(x), elementwise, in numpy (``exp`` uses the native library when it has it)."""
    x = _f64(x)
    with np.errstate(invalid="ignore"):
        xc = np.clip(x, _EXP_LO, _EXP_HI)
        y = _exp_core(np.where(np.isnan(xc), 0.0, xc))
    y = np.where(x > _EXP_HI, np.inf, y)
    y = np.where(x < _EXP_LO, 0.0, y)
    return np.where(np.isnan(x), x, y)


def tanh_reference(x) -> np.ndarray:
    """tanh(x) = e / (e + 2), e = expm1(2 |x|), with x's sign; 1 from |x| > 22."""
    x = _f64(x)
    a = np.abs(x)
    with np.errstate(invalid="ignore"):
        y = 2.0 * np.minimum(a, _TANH_ONE)
        em = _expm1_core(np.where(np.isnan(y), 0.0, y))
    t = em / (em + 2.0)
    t = np.where(a > _TANH_ONE, 1.0, t)
    t = np.copysign(t, x)
    return np.where(np.isnan(x), x, t)


def sincos(x) -> tuple[np.ndarray, np.ndarray]:
    """(sin x, cos x), elementwise, for |x| <= 1e6: x reduced by pi/2 (three-part
    Cody-Waite), Taylor polynomials to r^17 and r^18 on |r| <= pi/4, then the quadrant."""
    x = _f64(x)
    if not np.all(np.abs(x) <= _SINCOS_MAX):
        raise ValueError(f"sincos takes finite |x| <= {_SINCOS_MAX:g}")
    k = np.rint(x * _INV_PIO2)
    r = ((x - k * _PIO2[0]) - k * _PIO2[1]) - k * _PIO2[2]
    z = r * r
    s = r * _horner(z, _SIN_C)
    c = _horner(z, _COS_C)
    q = np.mod(k, 4.0)
    sin = np.where(q == 0, s, np.where(q == 1, c, np.where(q == 2, -s, -c)))
    cos = np.where(q == 0, c, np.where(q == 1, -s, np.where(q == 2, -c, s)))
    return sin, cos


def log(x) -> np.ndarray:
    """Natural log of positive finite x: x = m 2^e, m in [sqrt(1/2), sqrt(2)), and
    log(m) = 2 atanh(s), s = (m - 1) / (m + 1), as a series in s^2."""
    x = _f64(x)
    if not np.all(np.isfinite(x) & (x > 0)):
        raise ValueError("log takes positive finite values")
    m, e = np.frexp(x)
    small = m < _SQRT_HALF
    m = np.where(small, 2.0 * m, m)
    e = np.where(small, e - 1, e).astype(np.float64)
    f = m - 1.0
    s = f / (2.0 + f)
    z = s * s
    lp = 2.0 * s + s * (z * _horner(z, _LOG_C))
    return (e * _LN2_LO + lp) + e * _LN2_HI


def power(base: float, y) -> np.ndarray:
    """base ** y = exp(y log base), for base > 0 (the rotary frequencies)."""
    return exp(_f64(y) * log(base))


# ── the attention's products ────────────────────────────────────────────────


def _combine(lanes: np.ndarray) -> np.ndarray:
    """((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7)) over the last axis."""
    p = lanes
    return ((p[..., 0] + p[..., 1]) + (p[..., 2] + p[..., 3])) + (
        (p[..., 4] + p[..., 5]) + (p[..., 6] + p[..., 7])
    )


def _pad_lanes(a: np.ndarray, axis: int) -> np.ndarray:
    """``a`` with +0.0 appended along ``axis`` to a multiple of LANES: a padded product
    is +0.0, and a lane is never -0.0 (it starts at +0.0, and a sum is -0.0 only when
    both addends are), so adding it leaves the lane as it was."""
    n = a.shape[axis]
    extra = -n % LANES
    if not extra:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (0, extra)
    return np.pad(a, pad)


def attn_scores_reference(q, k) -> np.ndarray:
    """out[g, r, t] = q[g, r] . k[g, t] for q (G, R, D) and k (G, T, D), each dot in the
    eight-lane order over D."""
    q, k = _f64(q), _f64(k)
    (g_, r_, _), t_ = q.shape, k.shape[1]
    qp = _pad_lanes(q, 2).reshape(g_, r_, 1, -1, LANES)
    kp = _pad_lanes(k, 2).reshape(g_, 1, t_, -1, LANES)
    lanes = np.zeros((g_, r_, t_, LANES))
    with np.errstate(invalid="ignore", over="ignore"):
        for i in range(qp.shape[3]):  # each lane: its products in increasing index
            lanes += qp[:, :, :, i] * kp[:, :, :, i]
    return _combine(lanes)


def attn_mix_reference(p, v) -> np.ndarray:
    """out[g, r, :] = sum_t p[g, r, t] v[g, t, :] for p (G, R, T) and v (G, T, D), each sum
    from +0.0 in increasing t (the native kernel vectorizes over the columns)."""
    p, v = _f64(p), _f64(v)
    g_, r_, t_ = p.shape
    out = np.zeros((g_, r_, v.shape[2]))
    with np.errstate(invalid="ignore", over="ignore"):
        for t in range(t_):
            out += p[:, :, t, None] * v[:, None, t]
    return out


def softmax_reference(x) -> np.ndarray:
    """softmax over the last axis: e = exp(x - max), divided by its sum in the eight-lane
    order (lane j: the entries whose index is j mod 8, in increasing index; then
    ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7))). A masked entry (-inf) adds +0.0 to
    its lane, so keys masked at the end of a row change nothing: a prompt's rows get the
    same bits whether it runs whole, in chunks, or one row at a time."""
    x = _f64(x)
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    with np.errstate(invalid="ignore", over="ignore"):
        e = exp_reference(rows - rows.max(axis=-1, keepdims=True))
        ep = _pad_lanes(e, 1).reshape(len(rows), -1, LANES)
        lanes = np.zeros((len(rows), LANES))
        for g in range(ep.shape[1]):
            lanes += ep[:, g]
        out = e / _combine(lanes)[:, None]
    return out.reshape(shape)


def softmax(x) -> np.ndarray:
    """``softmax_reference``'s bits (native when the library is built)."""
    x = _f64(x)
    lib = _lib() if x.size >= _NATIVE_MIN else None
    if lib is None or x.ndim == 0 or x.shape[-1] == 0:
        return softmax_reference(x)
    src = np.ascontiguousarray(x)
    out = np.empty_like(src)
    n = src.shape[-1]
    status = lib.railnet_host_softmax_rows(src.ctypes.data, src.size // n, n, out.ctypes.data)
    if status != 0:
        raise RuntimeError(f"railnet_host_softmax_rows returned {status}")
    return out


# ── the native library, when built ─────────────────────────────────────────

_UNSET = object()
_native = _UNSET
# Below this many values a library call costs more than it saves.
_NATIVE_MIN = 64


def _lib():
    global _native
    if _native is _UNSET:
        lib = None
        try:
            from railnet.runtime.linear import _load_cpp_module

            dll = _load_cpp_module()
            if (
                dll is not None
                and hasattr(dll, "railnet_host_math_version")
                and dll.railnet_host_math_version() == HOST_MATH_VERSION
            ):
                lib = dll
        except Exception:
            lib = None
        _native = lib
    return _native


def _elementwise(name: str, reference, x) -> np.ndarray:
    x = _f64(x)
    lib = _lib() if x.size >= _NATIVE_MIN else None
    if lib is None:
        return reference(x)
    src = np.ascontiguousarray(x)
    out = np.empty_like(src)
    if getattr(lib, name)(src.ctypes.data, src.size, out.ctypes.data) != 0:
        raise RuntimeError(f"{name} failed")
    return out


def exp(x) -> np.ndarray:
    """exp(x) in the host order (``exp_reference``'s bits)."""
    return _elementwise("railnet_host_exp", exp_reference, x)


def tanh(x) -> np.ndarray:
    """tanh(x) in the host order (``tanh_reference``'s bits)."""
    return _elementwise("railnet_host_tanh", tanh_reference, x)


_GELU_C = float(np.sqrt(2.0 / np.pi))  # a correctly rounded square root: the same everywhere


def gelu_tanh_reference(x, mul=None) -> np.ndarray:
    """0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), the cube as x * x * x, in this
    order of steps (PyTorch's tanh GELU's expression), times ``mul`` when given."""
    x = _f64(x)
    with np.errstate(over="ignore", invalid="ignore"):  # as the native pass: no warnings
        t = x * x
        t *= x
        t *= 0.044715
        t += x
        t *= _GELU_C
        t = tanh_reference(t)
        t += 1.0
        out = 0.5 * x
        out *= t
        if mul is not None:
            out *= mul
    return out


def gelu_tanh(x, mul=None) -> np.ndarray:
    """``gelu_tanh_reference``'s bits, in one native pass when the library is built."""
    x = _f64(x)
    lib = _lib() if x.size >= _NATIVE_MIN else None
    if lib is None:
        return gelu_tanh_reference(x, mul)
    src = np.ascontiguousarray(x)
    m = None if mul is None else np.ascontiguousarray(np.broadcast_to(_f64(mul), src.shape))
    out = np.empty_like(src)
    status = lib.railnet_host_gelu_tanh(
        src.ctypes.data, None if m is None else m.ctypes.data, src.size, _GELU_C, out.ctypes.data
    )
    if status != 0:
        raise RuntimeError(f"railnet_host_gelu_tanh returned {status}")
    return out


def _strides(a: np.ndarray) -> tuple[int, int]:
    """(outer, row) strides of a 3-D float64 array whose rows are contiguous, in values."""
    return a.strides[0] // 8, a.strides[1] // 8


def _rows_contiguous(a: np.ndarray) -> np.ndarray:
    if a.dtype != np.float64 or a.ndim != 3 or a.strides[2] != 8:
        a = np.ascontiguousarray(a, dtype=np.float64)
    if a.strides[0] % 8 or a.strides[1] % 8:
        a = np.ascontiguousarray(a)
    return a


def attn_scores(q, k) -> np.ndarray:
    """``attn_scores_reference``'s bits; k may be a view of a larger cache."""
    lib = _lib()
    if lib is None:
        return attn_scores_reference(q, k)
    q, k = _rows_contiguous(_f64(q)), _rows_contiguous(_f64(k))
    (g_, r_, d_), t_ = q.shape, k.shape[1]
    if k.shape[0] != g_ or k.shape[2] != d_:
        raise ValueError(f"q {q.shape} and k {k.shape} do not match")
    out = np.empty((g_, r_, t_))
    status = lib.railnet_host_attn_scores(
        q.ctypes.data, *_strides(q), k.ctypes.data, *_strides(k), g_, r_, t_, d_, out.ctypes.data
    )
    if status != 0:
        raise RuntimeError(f"railnet_host_attn_scores returned {status}")
    return out


def attn_mix(p, v) -> np.ndarray:
    """``attn_mix_reference``'s bits; v may be a view of a larger cache."""
    lib = _lib()
    if lib is None:
        return attn_mix_reference(p, v)
    p, v = _rows_contiguous(_f64(p)), _rows_contiguous(_f64(v))
    (g_, r_, t_), d_ = p.shape, v.shape[2]
    if v.shape[0] != g_ or v.shape[1] != t_:
        raise ValueError(f"p {p.shape} and v {v.shape} do not match")
    out = np.empty((g_, r_, d_))
    status = lib.railnet_host_attn_mix(
        p.ctypes.data, *_strides(p), v.ctypes.data, *_strides(v), g_, r_, t_, d_, out.ctypes.data
    )
    if status != 0:
        raise RuntimeError(f"railnet_host_attn_mix returned {status}")
    return out


def log_softmax(x) -> np.ndarray:
    """log softmax over the last axis of finite x: (x - max) - log(sum exp(x - max)), the
    sum in softmax's eight-lane order (each lane's terms in increasing index, then the lanes
    combined as ``_combine``), exp and log the host's -- the same bits on every machine.
    Taken from x - max rather than from the rounded probabilities, a token far below the
    largest keeps its log probability where its probability would round to zero."""
    x = _f64(x)
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    if not np.all(np.isfinite(rows)):
        raise ValueError("log_softmax takes finite values")
    out = np.empty_like(rows)
    for r0 in range(0, len(rows), 16):  # a few rows at a time: the lanes' running sums
        z = rows[r0 : r0 + 16] - rows[r0 : r0 + 16].max(axis=-1, keepdims=True)
        e = _pad_lanes(exp(z), 1).reshape(len(z), -1, LANES)
        lanes = np.add.accumulate(e, axis=1)[:, -1]  # each lane's terms in order
        out[r0 : r0 + 16] = z - log(_combine(lanes))[:, None]
    return out.reshape(shape)


__all__ = [
    "HOST_MATH_VERSION",
    "attn_mix",
    "attn_mix_reference",
    "attn_scores",
    "attn_scores_reference",
    "exp",
    "exp_reference",
    "gelu_tanh",
    "gelu_tanh_reference",
    "log",
    "log_softmax",
    "power",
    "sincos",
    "softmax",
    "softmax_reference",
    "tanh",
    "tanh_reference",
]
