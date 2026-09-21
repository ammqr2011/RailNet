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
