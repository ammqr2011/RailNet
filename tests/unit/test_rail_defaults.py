"""The default rail count and route length (docs/RAILS.md): 256 rails, at most 3 terms.

Chosen from research/rails_tradeoff.py on Gemma3 1B: at 256 rails every linear routes
losslessly in at most 3 terms (the whole model: 182 of 182, none escalated), with 22%
fewer terms per weight than the old 96 rails / 4 terms. These pin the default everywhere
a compile starts, and check that a compile at the defaults is exact and within 3 terms.
"""

from __future__ import annotations

import inspect

import numpy as np

from railnet.cli import build_parser
from railnet.compiler.compiler import DEFAULT_MAX_TERMS, DEFAULT_RAILS, RailNetCompiler
from railnet.compiler.linear import compile_linear
from railnet.compiler.model import RAIL_LADDER, compile_model
from railnet.dtypes.bf16 import bf16_array_to_float32, fp32_array_to_bf16_bits


def test_the_defaults():
    assert (DEFAULT_RAILS, DEFAULT_MAX_TERMS) == (256, 3)
    for fn in (
        compile_model,
        RailNetCompiler.compile_tensor,
        RailNetCompiler.compile,
        compile_linear,
    ):
        p = inspect.signature(fn).parameters
        assert p["rails"].default == DEFAULT_RAILS, fn
        assert p["max_terms"].default == DEFAULT_MAX_TERMS, fn
    args = build_parser().parse_args(["compile", "m.safetensors"])
    assert (args.rails, args.terms) == (DEFAULT_RAILS, DEFAULT_MAX_TERMS)
    # a tensor that is not lossless at the default still has somewhere to go
    assert [r for r in RAIL_LADDER if r > DEFAULT_RAILS] == [384, 512]


def test_a_compile_at_the_defaults_is_exact_in_at_most_three_terms():
    """Gemma-like weights (normal, a few binades of spread): ~1,700 distinct BF16 values."""
    rng = np.random.default_rng(0)
    w = (rng.standard_normal((48, 96)) * 0.03 * 2.0 ** rng.integers(-3, 2, (48, 96))).astype(
        np.float32
    )
    bits = fp32_array_to_bf16_bits(w)
    t = RailNetCompiler().compile_tensor(bits, dtype="bf16", name="t", shape=w.shape)
    assert int(t.rail_count) == DEFAULT_RAILS
    rails = bf16_array_to_float32(np.asarray(t.rails_bits, dtype=np.uint16)).astype(np.float64)
    lengths = []
    for key in np.unique(np.asarray(t.route_ids)):
        route = t.routes[int(key)]
        lengths.append(len(route))
        value = sum(sign * rails[r] for r, sign in route)
        assert fp32_array_to_bf16_bits(np.float32([value]))[0] == int(key), key
    assert max(lengths) <= 3
