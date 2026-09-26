"""Properties of the BF16 route compiler that the exactness claims rest on.

Two properties measured on the real Gemma3 1B checkpoint
(results/fresh_vs_migrated_comparison.json) and pinned here so a compiler
change cannot silently weaken them:

1. Every route reconstructs its target's *exact* float64 value -- strictly
   stronger than the documented requirement (that the sum merely round to the
   same BF16 pattern). It holds by construction: `_build_pair_sum_table` keys
   candidates by their exact float64 sum and the search looks up the target's
   exact float64 value. It is why two compiles with *different* rail bases
   still reconstruct bit-identical float64 weights.
2. Compilation is deterministic: the same input compiles to the same rails and
   routes on repeated runs.
"""

from __future__ import annotations

import numpy as np
import pytest

from railnet.compiler.compiler import RailNetCompiler
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits
from railnet.verification.exact import reconstruct_value

SHAPE = (16, 24)
# 186 distinct values against 24 rails: forces 2- and 3-term routes, so the exactness
# property below is exercised on real multi-term sums, not just rail == value.
RAILS = 24
MAX_ITERS = 60
# Refinement budget for the exact-stop tests: below MAX_ITERS so "best" actually
# stops at a checkpoint (the production default, 64, exceeds this fixture's cap).
REFINE = 8


@pytest.fixture(scope="module")
def source_bits():
    rng = np.random.default_rng(77)
    dense = (np.round(rng.standard_normal(SHAPE) * 60.0) / 512.0).astype(np.float32)
    return fp32_array_to_bf16_bits(dense).reshape(-1)


@pytest.fixture(scope="module")
def compiled(source_bits):
    return RailNetCompiler().compile_tensor(
        source_bits, dtype="bf16", rails=RAILS, max_terms=4, shape=SHAPE, max_iters=MAX_ITERS
    )


def test_every_used_route_reconstructs_the_exact_float64_target(compiled, source_bits):
    rails = bf16_array_to_float32(np.asarray(compiled.rails_bits, dtype=np.uint16)).astype(
        np.float64
    )
    for bits in np.unique(source_bits):
        route = compiled.routes[int(bits)]
        value = reconstruct_value(route, rails)
        target = bf16_array_to_float32(np.array([bits], dtype=np.uint16)).astype(np.float64)[0]
        assert np.float64(value).view(np.uint64) == np.float64(target).view(np.uint64), (
            f"route for BF16 {int(bits):#06x} reconstructs {value!r}, target {target!r}"
        )


def test_multi_term_routes_are_actually_exercised(compiled, source_bits):
    """Guard against the property above passing vacuously on single-term routes,
    where exactness is trivial (the rail IS the value)."""
    lengths = [len(compiled.routes[int(b)]) for b in np.unique(source_bits)]
    assert max(lengths) >= 3
    assert sum(1 for n in lengths if n >= 2) > len(lengths) // 2


def test_compilation_is_deterministic(compiled, source_bits):
    again = RailNetCompiler().compile_tensor(
        source_bits, dtype="bf16", rails=RAILS, max_terms=4, shape=SHAPE, max_iters=MAX_ITERS
    )
    assert np.array_equal(np.asarray(compiled.rails_bits), np.asarray(again.rails_bits))
    assert compiled.routes == again.routes


# ---------------------------------------------------------------------------
# learn_basis exact stop
#
# The loop's original "Full exact stop" tested GREEDY coverage, which never
# reaches 100% on real tensors, so every compile ran all max_iters. It now
# checks exhaustive exactness at power-of-two checkpoints ("best" by default,
# or "first"). These tests pin what makes that safe to be the default.
# ---------------------------------------------------------------------------


def _unique(source_bits):
    from railnet.rails._analysis import analyze_unique_values

    return analyze_unique_values(source_bits)


@pytest.mark.parametrize("mode", ["best", "first"])
def test_exact_stop_returns_what_max_iters_equal_to_the_stop_point_returns(source_bits, mode):
    """Stopping at checkpoint k must equal simply capping at k -- the
    checkpoint may not leave any trace in the result."""
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    early = learn_basis(
        vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop=mode, refine_iters=REFINE
    )
    k = early["stopped_at_iteration"]
    assert k is not None, "fixture is expected to become exact before the cap"
    capped = learn_basis(vals, bits, counts, RAILS, 4, max_iters=k, exact_stop=False)
    assert np.array_equal(early["rails"], capped["rails"])


def test_best_mode_never_has_longer_routes_than_first_mode(source_bits):
    """ "best" continues past the first exact checkpoint only to keep a
    cheaper one, so its frequency-weighted route length can only be lower."""
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    first = learn_basis(vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop="first")
    best = learn_basis(
        vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop="best", refine_iters=REFINE
    )
    assert best["terms_per_weight"] <= first["terms_per_weight"]
    assert best["stopped_at_iteration"] >= first["stopped_at_iteration"]


def test_best_mode_stops_at_the_refinement_budget_once_exact(source_bits):
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    out = learn_basis(
        vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop="best", refine_iters=REFINE
    )
    assert out["iterations_run"] == REFINE
    assert out["stopped_at_iteration"] <= REFINE


def test_a_budget_of_one_iteration_makes_best_behave_like_first(source_bits):
    """With no refinement budget "best" returns the first exact checkpoint --
    the budget bounds refinement, it does not change how exactness is found."""
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    first = learn_basis(vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop="first")
    best1 = learn_basis(
        vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS, exact_stop="best", refine_iters=1
    )
    assert best1["stopped_at_iteration"] == first["stopped_at_iteration"]
    assert np.array_equal(best1["rails"], first["rails"])


def test_invalid_refinement_budget_is_rejected(source_bits):
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    with pytest.raises(ValueError, match="refine_iters"):
        learn_basis(vals, bits, counts, RAILS, 4, max_iters=2, refine_iters=0)


def test_unknown_exact_stop_mode_is_rejected(source_bits):
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    with pytest.raises(ValueError, match="exact_stop"):
        learn_basis(vals, bits, counts, RAILS, 4, max_iters=2, exact_stop="fastest")


def test_exact_stop_only_returns_an_exhaustively_exact_basis(source_bits):
    from railnet.rails._compile import compile_exact_routes_exhaustive
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    out = learn_basis(vals, bits, counts, RAILS, 4, max_iters=MAX_ITERS)
    table = compile_exact_routes_exhaustive(bits, out["rails"], 4)
    assert all(int(b) in table for b in bits)


def test_a_basis_that_never_becomes_exact_is_learned_exactly_as_before(source_bits):
    """Too few rails to ever be exact: checkpoints fire but must not change
    the loop, so the result equals the exact_stop=False result bit for bit."""
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    few = 4
    a = learn_basis(vals, bits, counts, few, 2, max_iters=8, exact_stop="best")
    b = learn_basis(vals, bits, counts, few, 2, max_iters=8, exact_stop=False)
    assert a["stopped_at_iteration"] is None
    assert np.array_equal(a["rails"], b["rails"])
    assert len(a["history"]) == len(b["history"]) == 8


def test_trace_records_every_checkpoint_without_changing_the_result(source_bits):
    """Research hook: tracing an exact_stop=False run must return the identical
    basis and record every power-of-two checkpoint below the cap."""
    from railnet.rails._optimize import learn_basis

    bits, counts, vals = _unique(source_bits)
    trace: list[dict] = []
    traced = learn_basis(vals, bits, counts, RAILS, 4, max_iters=9, exact_stop=False, trace=trace)
    plain = learn_basis(vals, bits, counts, RAILS, 4, max_iters=9, exact_stop=False)

    assert np.array_equal(traced["rails"], plain["rails"])
    assert [r["iteration"] for r in trace] == [1, 2, 4, 8]
    for record in trace:
        assert record["exact"] == (record["exhaustive_exact"] == len(bits))
        assert (record["terms_per_weight"] is None) == (not record["exact"])
