"""The C++ greedy router (railnet_greedy_routes) is bit-identical to the numpy
reference (railnet/rails/_compile.py: _greedy_routes_numpy): same routes, signs,
active-term counts and residual doubles, including every tie rule -- first rail
among equal errors, + sign when |r - v| == |r + v|, the 1e-12 improvement
threshold -- so the rail-basis learner, which calls it ~15,000 times per tensor,
learns the same basis and routes either way.
"""

from __future__ import annotations

import numpy as np
import pytest

import railnet.rails._compile as comp
from railnet.compiler.compiler import RailNetCompiler
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.rails.codec import current_codec, use_codec

pytestmark = pytest.mark.skipif(comp._native_greedy() is None, reason="C++ kernel not buildable")


def _same(a, b):
    ra, sa, resa, acta = a
    rb, sb, resb, actb = b
    np.testing.assert_array_equal(ra, rb)
    np.testing.assert_array_equal(sa, sb)
    np.testing.assert_array_equal(acta, actb)
    np.testing.assert_array_equal(
        np.asarray(resa, np.float64).view(np.uint64), np.asarray(resb, np.float64).view(np.uint64)
    )
    assert ra.dtype == rb.dtype and sa.dtype == sb.dtype and acta.dtype == actb.dtype


def _both(targets, rails, max_terms):
    return (
        comp.greedy_routes(targets, rails, max_terms),
        comp._greedy_routes_numpy(targets, rails, max_terms),
    )


@pytest.mark.parametrize("seed", range(20))
def test_native_matches_numpy_on_tie_heavy_inputs(seed):
    rng = np.random.default_rng(seed)
    R = int(rng.integers(1, 130))
    T = int(rng.integers(1, 7))
    vals = rng.standard_normal(R) * 2.0 ** rng.integers(-12, 4, R)
    vals[rng.random(R) < 0.2] = vals[0]  # duplicate rails: ties on the error
    vals[rng.random(R) < 0.05] = 0.0  # zero rails: |r - 0| == |r + 0|, sign tie
    rails = fp32_array_to_bf16_bits(vals.astype(np.float32))
    rv = current_codec().to_f64(rails)
    n = int(rng.integers(1, 400))
    targets = rng.standard_normal(n) * 2.0 ** rng.integers(-14, 4, n)
    pick = rng.integers(0, R, n)
    targets[: n // 4] = rv[pick[: n // 4]]  # exactly a rail: residual 0 after one term
    a, b = rv[pick], rv[rng.integers(0, R, n)]
    targets[n // 4 : n // 2] = ((a + b) / 2)[n // 4 : n // 2]  # halfway: equal errors
    targets[n // 2 : n // 2 + 3] = [0.0, -0.0, 1e-13]  # no term improves these
    _same(*_both(targets, rails, T))


def test_native_matches_numpy_on_a_real_layer_in_both_formats():
    from railnet.rails._analysis import analyze_unique_values
    from railnet.rails._init import initialize_rails

    rng = np.random.default_rng(3)
    w = rng.standard_normal(20_000) * 0.04
    for fmt, bits in (
        ("bf16", fp32_array_to_bf16_bits(w.astype(np.float32))),
        ("fp16", w.astype(np.float16).view(np.uint16)),
    ):
        with use_codec(fmt):
            ubits, counts, vals = analyze_unique_values(bits)
            rails = initialize_rails(vals, ubits, counts, 96)
            for T in (1, 2, 4):
                _same(*_both(vals, rails, T))


def test_non_finite_targets_stay_on_numpy():
    rails = fp32_array_to_bf16_bits(np.array([0.5, -0.25, 2.0], np.float32))
    targets = np.array([0.75, np.nan, np.inf, -1.0])
    _same(*_both(targets, rails, 3))


def test_a_whole_compile_is_identical_with_either_router(monkeypatch):
    """The learner calls the router thousands of times; one differing tie would change
    the basis. Same float32 weights, native vs numpy router: same rails, same routes."""
    rng = np.random.default_rng(11)
    w = (np.round(rng.standard_normal((16, 24)) * 40.0) / 512.0).astype(np.float32)
    native = RailNetCompiler().compile_tensor(w, rails=32, max_terms=4, name="t", shape=w.shape)
    monkeypatch.setattr(comp, "_native_greedy", lambda: None)
    reference = RailNetCompiler().compile_tensor(w, rails=32, max_terms=4, name="t", shape=w.shape)
    np.testing.assert_array_equal(native.rails_bits, reference.rails_bits)
    assert native.routes == reference.routes
