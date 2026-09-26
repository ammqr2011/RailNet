"""The C++ exhaustive route search (railnet_exhaustive_routes) reproduces the Python
reference (railnet/rails/_compile.py: _compile_exact_routes_exhaustive_py) exactly:
the same route for every target and the same dict insertion order, in both rail
formats. The search is first-found over a table keyed by float64 equality (where
0.0 and -0.0 are one key and the empty route for 0.0 comes first), so a different
table order, hash semantics or exactness rule would show up here as a different
route or order.
"""

from __future__ import annotations

import numpy as np
import pytest

import railnet.rails._compile as comp
from railnet.compiler.compiler import RailNetCompiler
from railnet.dtypes.bf16 import fp32_array_to_bf16_bits
from railnet.rails.codec import current_codec, use_codec

pytestmark = pytest.mark.skipif(
    comp._native_exhaustive() is None, reason="C++ kernel not buildable here"
)


def _encode(fmt, vals):
    if fmt == "bf16":
        return fp32_array_to_bf16_bits(np.asarray(vals, np.float32))
    return np.asarray(vals, np.float64).astype(np.float16).view(np.uint16)


def _case(fmt, seed):
    rng = np.random.default_rng(seed)
    R = int(rng.integers(1, 48))
    rails = _encode(fmt, rng.standard_normal(R) * 2.0 ** rng.integers(-10, 2, R))
    rails[rng.random(R) < 0.15] = rails[0]  # repeated rail values
    if R > 3:
        rails[1], rails[2] = 0x0000, 0x8000  # +0.0 and -0.0 rails
    rv = current_codec().to_f64(rails)
    # targets: sums of 1-4 rails (findable), plus random values (mostly not)
    n = 300
    k = rng.integers(1, 5, n)
    sums = np.array(
        [sum(rng.choice([-1, 1]) * rv[rng.integers(0, R)] for _ in range(kk)) for kk in k]
    )
    targets = np.concatenate([_encode(fmt, sums), _encode(fmt, rng.standard_normal(60) * 0.3)])
    targets = np.concatenate([targets, np.array([0x0000, 0x8000], np.uint16)])
    return np.unique(targets), rails


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("max_terms", [1, 2, 3, 4, 6])
def test_native_search_equals_the_reference_including_order(fmt, seed, max_terms):
    with use_codec(fmt):
        targets, rails = _case(fmt, seed)
        native = comp.compile_exact_routes_exhaustive(targets, rails, max_terms)
        reference = comp._compile_exact_routes_exhaustive_py(targets, rails, max_terms)
    assert list(native.items()) == list(reference.items())


def test_a_whole_compile_is_identical_without_either_native_search(monkeypatch):
    rng = np.random.default_rng(12)
    w = (np.round(rng.standard_normal((16, 24)) * 40.0) / 512.0).astype(np.float32)
    w16 = (rng.standard_normal((12, 20)) * 0.05).astype(np.float16)
    native_bf = RailNetCompiler().compile_tensor(w, rails=32, max_terms=4, name="t", shape=w.shape)
    native_fp = RailNetCompiler().compile_tensor(
        w16, dtype="fp16", rails=64, max_terms=4, name="t", shape=w16.shape
    )
    monkeypatch.setattr(comp, "_native_exhaustive", lambda: None)
    monkeypatch.setattr(comp, "_native_greedy", lambda: None)
    ref_bf = RailNetCompiler().compile_tensor(w, rails=32, max_terms=4, name="t", shape=w.shape)
    ref_fp = RailNetCompiler().compile_tensor(
        w16, dtype="fp16", rails=64, max_terms=4, name="t", shape=w16.shape
    )
    for a, b in ((native_bf, ref_bf), (native_fp, ref_fp)):
        np.testing.assert_array_equal(a.rails_bits, b.rails_bits)
        assert list(a.routes.items()) == list(b.routes.items())


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("max_terms", [2, 3, 4])
def test_exact_route_count_is_the_tables_count(fmt, seed, max_terms, monkeypatch):
    """What the repair loop counts without building the table (native search) equals
    counting the targets in the table -- duplicate targets included -- and so does the
    reference path's count."""
    with use_codec(fmt):
        targets, rails = _case(fmt, seed)
        targets = np.concatenate([targets, targets[:5]])  # duplicates count per occurrence
        table = comp.compile_exact_routes_exhaustive(targets, rails, max_terms)
        want = sum(1 for b in targets if int(b) in table)
        assert comp.exact_route_count(targets, rails, max_terms) == want
        monkeypatch.setattr(comp, "_native_exhaustive", lambda: None)
        assert comp.exact_route_count(targets, rails, max_terms) == want
