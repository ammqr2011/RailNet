"""The learner's repair trials re-route only the targets a trial can change
(railnet/rails/_optimize.py: _GreedyTrace). That must be exactly a full re-route:
the same routes, signs and reconstructed doubles for every trial -- on tie-heavy
inputs (duplicate and zero rails, halfway targets, a candidate equal to a rail in
use), in both rail formats -- and whole compiles must come out identical with the
shortcut on or off.
"""

from __future__ import annotations

import numpy as np
import pytest

import railnet.rails._optimize as opt
from railnet.compiler.compiler import RailNetCompiler
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.rails._compile import greedy_routes, reconstruct_routes
from railnet.rails.codec import current_codec, use_codec


def _encode(fmt, vals):
    if fmt == "bf16":
        return fp32_array_to_bf16_bits(np.asarray(vals, np.float32))
    return np.asarray(vals, np.float64).astype(np.float16).view(np.uint16)


def _case(fmt, seed):
    rng = np.random.default_rng(seed)
    R = int(rng.integers(2, 64))
    rails = _encode(fmt, rng.standard_normal(R) * 2.0 ** rng.integers(-8, 2, R))
    rails[rng.random(R) < 0.15] = rails[0]  # duplicate rails: ties on the error
    if R > 4:
        rails[1] = 0  # a zero rail: |r - 0| == |r + 0|
    rv = current_codec().to_f64(rails)
    n = int(rng.integers(50, 600))
    targets = rng.standard_normal(n) * 2.0 ** rng.integers(-10, 2, n)
    pick = rng.integers(0, R, n)
    targets[: n // 4] = rv[pick[: n // 4]]  # exactly a rail
    a, b = rv[pick], rv[rng.integers(0, R, n)]
    targets[n // 4 : n // 2] = ((a + b) / 2)[n // 4 : n // 2]  # halfway between two rails
    targets[n // 2 : n // 2 + 2] = [0.0, 1e-13]  # nothing improves these
    targets = current_codec().to_f64(_encode(fmt, targets))  # representable values
    return targets, rails, rng


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("max_terms", [1, 2, 4])
def test_a_trial_equals_a_full_reroute(fmt, seed, max_terms):
    with use_codec(fmt):
        targets, rails, rng = _case(fmt, seed)
        base = greedy_routes(targets, rails, max_terms)
        recon = reconstruct_routes(base[0], base[1], rails)
        trace = opt._GreedyTrace(targets, rails, max_terms, base)
        rv = current_codec().to_f64(rails)
        candidates = list(_encode(fmt, targets[rng.integers(0, len(targets), 12)]))
        candidates += [int(rails[0]), int(rails[-1]), 0]  # a rail in use, and zero
        for j in rng.choice(len(rails), min(len(rails), 6), replace=False):
            for c in candidates:
                trial = rails.copy()
                trial[j] = np.uint16(c)
                value = float(current_codec().to_f64(trial)[j])
                routes, signs, rec = trace.trial(trial, int(j), value, recon)
                full = greedy_routes(targets, trial, max_terms)
                np.testing.assert_array_equal(routes, full[0])
                np.testing.assert_array_equal(signs, full[1])
                want = reconstruct_routes(full[0], full[1], trial)
                np.testing.assert_array_equal(rec.view(np.uint64), want.view(np.uint64))
        assert np.isfinite(rv).all()


def test_the_trace_reproduces_the_routers_residuals():
    targets, rails, _ = _case("bf16", 3)
    base = greedy_routes(targets, rails, 4)
    trace = opt._GreedyTrace(targets, rails, 4, base)
    assert trace.r.shape == (len(targets), 4)
    bad = (base[0], base[1], base[2] + 1e-9, base[3])
    with pytest.raises(AssertionError):
        opt._GreedyTrace(targets, rails, 4, bad)


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_whole_compiles_are_identical_with_and_without_the_shortcut(fmt, monkeypatch):
    rng = np.random.default_rng(12)
    if fmt == "bf16":
        w = (np.round(rng.standard_normal((24, 40)) * 60.0) / 512.0).astype(np.float32)
        kw = {"rails": 32}
    else:
        w = (rng.standard_normal((16, 24)) * 0.05).astype(np.float16)
        kw = {"dtype": "fp16", "rails": 64}
    fast = RailNetCompiler().compile_tensor(w, max_terms=4, name="t", shape=w.shape, **kw)
    monkeypatch.setattr(opt, "INCREMENTAL_REPAIRS", False)
    ref = RailNetCompiler().compile_tensor(w, max_terms=4, name="t", shape=w.shape, **kw)
    np.testing.assert_array_equal(fast.rails_bits, ref.rails_bits)
    assert list(fast.routes.items()) == list(ref.routes.items())


def test_a_trace_that_does_not_reproduce_falls_back_to_full_reroutes(monkeypatch):
    """If the trace ever disagreed with the router, the repair loop must still be right:
    it warns and re-routes every target, giving the reference's result."""
    targets, rails, _ = _case("bf16", 5)
    counts = np.ones(len(targets))
    bits = _encode("bf16", targets)
    monkeypatch.setattr(opt, "INCREMENTAL_REPAIRS", False)
    want = opt.try_residual_repairs(targets, bits, counts, rails.copy(), 4, (0, 0.0, -np.inf))

    def broken(*a, **k):
        raise AssertionError("simulated mismatch")

    monkeypatch.setattr(opt, "INCREMENTAL_REPAIRS", True)
    monkeypatch.setattr(opt, "_GreedyTrace", broken)
    with pytest.warns(RuntimeWarning, match="re-route all"):
        got = opt.try_residual_repairs(targets, bits, counts, rails.copy(), 4, (0, 0.0, -np.inf))
    np.testing.assert_array_equal(got[0], want[0])
    assert got[1] == want[1]
