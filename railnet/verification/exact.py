"""Exact verification primitives."""

from __future__ import annotations

import numpy as np

from railnet.dtypes.bf16 import bf16_array_to_float32, float32_to_bf16_bits


def exact_equal_bits(a: int, b: int) -> bool:
    return int(a) == int(b)


def reconstruct_value(route: tuple, rails_f64: np.ndarray) -> float:
    """Value a route reconstructs to.

    The first term initializes the accumulator rather than being added to a
    0.0 seed, so a route encoding -0.0 keeps its sign (IEEE-754:
    `0.0 + -0.0 == +0.0`). Identical arithmetic for every other route. Same
    convention as `railnet/rails/_compile.py: _route_value` -- see
    "Signed zero" in docs/EXACTNESS.md.
    """
    if not route:
        return 0.0
    terms = [int(sign) * float(rails_f64[rid]) for rid, sign in route]
    s = terms[0]
    for term in terms[1:]:
        s += term
    return s


def verify_tensor_exact(bits_unique: np.ndarray, table: dict, rails_bits: np.ndarray) -> dict:
    rails_f64 = bf16_array_to_float32(rails_bits).astype(np.float64)
    ok = 0
    fails = []
    for b in bits_unique:
        route = table.get(int(b))
        if route is None:
            fails.append(int(b))
            continue
        v = reconstruct_value(route, rails_f64)
        if int(float32_to_bf16_bits(v)) != int(b):
            fails.append(int(b))
        else:
            ok += 1
    return {
        "exact": ok,
        "total": len(bits_unique),
        "lossless": ok == len(bits_unique),
        "fails": fails,
    }
